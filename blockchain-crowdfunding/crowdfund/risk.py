"""A deliberately synthetic example of off-chain model scoring."""
from functools import lru_cache

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["goal_test_eth", "duration_hours", "description_words", "update_count"]


@lru_cache(maxsize=1)
def model_and_report():
    rng = np.random.default_rng(42)
    goal = rng.uniform(0.01, 100, 2000)
    hours = rng.uniform(1 / 60, 720, 2000)
    words = rng.integers(0, 1001, 2000)
    updates = rng.integers(0, 31, 2000)
    features = np.column_stack([goal, hours, words, updates])
    # This intentionally invented nonlinear target is not a real-world fraud label.
    signal = (
        2.3 * ((goal > 15) & (words < 250))
        + 1.8 * ((hours < 96) & (updates < 5))
        + 1.4 * ((goal > 30) & (hours < 180))
        + rng.normal(0, 0.55, len(goal))
    )
    labels = (signal > 1.6).astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, stratify=labels, random_state=42
    )
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(24, 12), max_iter=500, tol=0.0007, random_state=42),
    )
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    return model, {
        "dataset": "synthetic-only",
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "test_positive_rate": float(np.mean(y_test)),
        "test_roc_auc": float(roc_auc_score(y_test, probability)),
        "test_average_precision": float(average_precision_score(y_test, probability)),
        "model": "MLPClassifier with two hidden layers (24, 12)",
        "feature_order": FEATURES,
    }


def demo_score(features: list[float]) -> float:
    model, _ = model_and_report()
    return float(model.predict_proba([features])[0, 1])
