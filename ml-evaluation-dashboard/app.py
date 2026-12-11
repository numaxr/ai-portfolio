"""Streamlit entry point: python -m streamlit run app.py."""
import streamlit as st

from evaluation import demo_predictions, model_detail, read_predictions, spreadsheet_safe_csv, summarize

st.set_page_config(page_title="Model evaluation dashboard", page_icon="📊", layout="wide")
st.title("Model evaluation dashboard")
st.caption("Compare classification quality and inference latency on the same held-out examples.")
source = st.sidebar.radio("Prediction source", ["Built-in demo", "Upload CSV"])


@st.cache_data(show_spinner=False)
def cached_demo():
    return demo_predictions()


if source == "Upload CSV":
    st.sidebar.caption("Required columns: model, sample_id, y_true, y_pred, latency_ms")
    uploaded = st.sidebar.file_uploader("Prediction CSV", type=["csv"])
    if not uploaded:
        st.info("Upload a prediction CSV to compare your models.")
        st.stop()
    try:
        predictions = read_predictions(uploaded.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
else:
    predictions = cached_demo()
    st.caption("Demo: scikit-learn Wine dataset; stratified holdout; latency measured on this host.")

results = summarize(predictions)
left, middle, right = st.columns(3)
left.metric("Models", len(results))
middle.metric("Shared test samples", predictions["sample_id"].nunique())
right.metric("Best macro F1", f"{results.iloc[0]['macro_f1']:.3f}")

overview, diagnostics = st.tabs(["Model comparison", "Class diagnostics"])
with overview:
    st.dataframe(results, hide_index=True)
    quality, latency = st.columns(2)
    with quality:
        st.subheader("Classification quality")
        st.bar_chart(results.set_index("model")[["accuracy", "macro_f1"]])
    with latency:
        st.subheader("Inference latency (ms)")
        st.bar_chart(results.set_index("model")[["p50_ms", "p95_ms"]])
    st.caption("Macro scores weight each class equally. Latency comparisons assume equivalent hardware and workload.")
    st.download_button("Download metric summary", spreadsheet_safe_csv(results),
                       file_name="model-metrics.csv", mime="text/csv")
with diagnostics:
    selected = st.selectbox("Inspect a model", results["model"].tolist())
    details, matrix = model_detail(predictions, selected)
    st.subheader("Confusion matrix")
    st.caption("Rows are actual classes. Columns are predictions.")
    st.dataframe(matrix)
    st.subheader("Per-class metrics")
    st.dataframe(details, hide_index=True)
