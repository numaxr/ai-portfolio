# Model Evaluation Dashboard

Compare classification quality and inference latency in a single Streamlit app. This portfolio implementation works with exports from deep learning or classical models; it does not need model weights, an account, or an API key.

## Run locally

Tested on Python 3.12.

```sh
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The built-in demo trains a logistic-regression baseline and a small multilayer perceptron on the scikit-learn Wine dataset. Both use the same seeded, stratified 30% holdout. Scaling is fitted only on training data. Demo timings cover warmed-up, one-row CPU predictions with preprocessing; they are illustrative, not a standardized benchmark.

## Compare your own runs

Choose **Upload CSV** in the sidebar. Export one row per model and sample. For example:

```csv
model,sample_id,y_true,y_pred,latency_ms
baseline,001,cat,cat,0.18
baseline,002,dog,cat,0.21
candidate,001,cat,cat,0.23
candidate,002,dog,dog,0.20
```

Each model must include identical sample IDs and ground truth for a fair comparison. Use the same hardware, batch size and timing boundaries for each latency measurement. The dashboard reports accuracy, macro precision/recall/F1, median and 95th-percentile latency, a confusion matrix and per-class metrics. Metrics use the same label set across models. A metric with an undefined denominator is reported as zero. Aggregate metrics can be downloaded as CSV.

Upload only data you are permitted to share with the Streamlit host; use non-identifying sample IDs. Inputs are limited to 5 MiB, 20 models and 25 classes. No uploaded predictions are written to project files or included in the repository.

## Tests

```sh
python -m unittest discover -s tests -v
```

The suite tests comparable-cohort validation, metric calculations, CSV export and both Streamlit input modes. GitHub Actions runs the same command.
