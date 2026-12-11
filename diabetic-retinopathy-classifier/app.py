"""Start with: python -m streamlit run app.py."""
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from model import load_checkpoint, predict
from preprocessing import LABELS, decode, mock_image, mock_scores

st.set_page_config(page_title="Retinal Image Classifier", page_icon="👁️")
st.title("Retinal Image Classifier")
st.warning("Educational portfolio recreation. Not clinically validated. Do not use for diagnosis, screening, or care decisions.")
checkpoint = os.environ.get("RETINA_MODEL_PATH", "")


@st.cache_resource
def get_model(path: str, modified_ns: int):
    return load_checkpoint(path)


mode = st.radio("Mode", ["Simulated demo", "Local model"], horizontal=True)
if mode == "Simulated demo":
    st.info("The image is synthetic and the scores are fixed UI examples, not model predictions.")
    selection = st.selectbox("Example class", range(len(LABELS)), format_func=LABELS.__getitem__)
    st.image(mock_image(selection), caption="Illustration only; not a retinal photograph", width=250)
    scores = mock_scores(selection)
    heading = "Simulated scores"
else:
    if not checkpoint:
        st.info("Train a model and set RETINA_MODEL_PATH before running the app.")
        st.stop()
    st.caption("Use only images you have permission to process. Do not upload patient or personal data.")
    image = st.file_uploader("Licensed, de-identified image", type=["jpeg", "jpg", "png"])
    if image is None:
        st.stop()
    try:
        pixels = decode(image.getvalue())
        model = get_model(checkpoint, Path(checkpoint).stat().st_mtime_ns)
        scores = predict(model, pixels)
    except (ValueError, OSError, ImportError) as exc:
        st.error(f"Cannot score this input: {exc}")
        st.stop()
    st.image(pixels.astype("uint8"), caption="Preprocessed input", width=250)
    heading = "Local model scores"

st.subheader(heading)
winning = int(scores.argmax())
st.metric(f"Top class: {LABELS[winning]}", f"{scores[winning]:.1%}")
st.bar_chart(pd.DataFrame({"Class": LABELS, "Score": scores}), x="Class", y="Score")
if mode == "Local model":
    st.caption("Softmax scores are uncalibrated model outputs, not probabilities of disease.")
