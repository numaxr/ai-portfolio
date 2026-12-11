"""Validate classification runs and compute comparable held-out metrics."""
from __future__ import annotations

import io
import re
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

COLUMNS = ["model", "sample_id", "y_true", "y_pred", "latency_ms"]
MAX_BYTES = 5 * 1024 * 1024
MAX_MODELS = 20
MAX_CLASSES = 25


def read_predictions(payload: bytes) -> pd.DataFrame:
    """Load a tidy prediction export; perform no network calls or model loading."""
    if len(payload) > MAX_BYTES:
        raise ValueError("CSV exceeds the 5 MiB limit.")
    try:
        table = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Upload a valid UTF-8 CSV with a header and prediction rows.") from exc
    return validate(table)


def validate(table: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}.")
    if table.empty:
        raise ValueError("There must be at least one prediction row.")
    clean = table[COLUMNS].copy()
    for col in COLUMNS[:-1]:
        clean[col] = clean[col].fillna("").astype(str).str.strip()
        if clean[col].eq("").any():
            raise ValueError(f"Column {col} cannot contain blank values.")
    latency = pd.to_numeric(clean["latency_ms"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(latency).all() or (latency < 0).any():
        raise ValueError("Latency must be finite and non-negative in milliseconds.")
    clean["latency_ms"] = latency
    if clean.duplicated(["model", "sample_id"]).any():
        raise ValueError("Each model can have only one prediction for a sample ID.")
    if clean["model"].nunique() > MAX_MODELS:
        raise ValueError(f"Compare no more than {MAX_MODELS} models at a time.")
    if len(class_labels(clean)) > MAX_CLASSES:
        raise ValueError(f"Compare no more than {MAX_CLASSES} classes at a time.")
    if clean.groupby("sample_id")["y_true"].nunique().gt(1).any():
        raise ValueError("Ground truth must agree for each sample ID across models.")
    sizes = clean.groupby("model")["sample_id"].size()
    if not sizes.eq(clean["sample_id"].nunique()).all():
        raise ValueError("Every model must cover the same held-out sample IDs.")
    return clean


def class_labels(table: pd.DataFrame) -> list[str]:
    return sorted(set(table["y_true"]) | set(table["y_pred"]))


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Average over a shared label set, including labels appearing only in predictions."""
    labels = class_labels(table)
    rows = []
    for model, records in table.groupby("model", sort=True):
        p, r, f, _ = precision_recall_fscore_support(
            records["y_true"], records["y_pred"], labels=labels, average="macro", zero_division=0
        )
        times = records["latency_ms"]
        rows.append({
            "model": model, "samples": len(records),
            "accuracy": accuracy_score(records["y_true"], records["y_pred"]),
            "macro_precision": p, "macro_recall": r, "macro_f1": f,
            "p50_ms": times.median(), "p95_ms": times.quantile(0.95),
        })
    return pd.DataFrame(rows).sort_values(["macro_f1", "model"], ascending=[False, True])


def model_detail(table: pd.DataFrame, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = class_labels(table)
    rows = table[table["model"] == model]
    p, r, f, support = precision_recall_fscore_support(
        rows["y_true"], rows["y_pred"], labels=labels, zero_division=0
    )
    per_class = pd.DataFrame(
        {"class": labels, "precision": p, "recall": r, "f1": f, "support": support}
    )
    matrix = confusion_matrix(rows["y_true"], rows["y_pred"], labels=labels)
    return per_class, pd.DataFrame(matrix, index=pd.Index(labels, name="Actual"),
                                  columns=pd.Index(labels, name="Predicted"))


def spreadsheet_safe_csv(table: pd.DataFrame) -> bytes:
    """Write CSV without spreadsheet formula execution from user-provided cells."""
    safe = table.copy()
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(
            lambda v: "'" + v if isinstance(v, str) and re.match(r"^\s*[=+\-@]", v) else v
        )
    return safe.to_csv(index=False).encode("utf-8")


def demo_predictions() -> pd.DataFrame:
    features, labels = load_wine(return_X_y=True)
    train, test = train_test_split(
        np.arange(len(labels)), test_size=0.30, random_state=42, stratify=labels
    )
    models = {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Neural network (MLP)": MLPClassifier(
            hidden_layer_sizes=(32, 16), solver="lbfgs", max_iter=1000, random_state=42
        ),
    }
    rows = []
    for name, estimator in models.items():
        pipeline = make_pipeline(StandardScaler(), estimator)
        pipeline.fit(features[train], labels[train])
        pipeline.predict(features[test[:1]])  # Warm up both pipelines before timing.
        for idx in test:
            row = features[idx:idx + 1]
            start = perf_counter_ns()
            prediction = pipeline.predict(row)
            elapsed_ms = (perf_counter_ns() - start) / 1e6
            rows.append((name, str(idx), str(labels[idx]), str(prediction[0]), elapsed_ms))
    return validate(pd.DataFrame(rows, columns=COLUMNS))
