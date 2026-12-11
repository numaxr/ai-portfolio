# Diabetic Retinopathy Classifier

An independent portfolio recreation of a five-class image-classification workflow using MobileNetV2 transfer learning and Streamlit. **This is not a medical device. No clinical validation, diagnostic claims, patient images, or trained disease weights are supplied.** An app mode with synthetic illustrations and fixed sample scores runs without TensorFlow or a model download.

## Run the simulated demo

Tested with Python 3.12. Make and activate a virtual environment before installing dependencies.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The example selector changes the mock image and corresponding UI fixture. The app does not score the synthetic image in this mode.

## Train and use a local checkpoint

Supply your own authorized, appropriately licensed and de-identified JPEG/PNG data. Before copying images, split by **patient** (both eyes, repeat visits, duplicates and variants must stay together), not by file. The CLI cannot check patient identity from filenames. Reserve the test split until final evaluation and document the source and license. Each of `data/train`, `data/val`, and `data/test` must contain all five folders:

| Folder | Class |
| --- | --- |
| `0_no_dr` | No apparent DR |
| `1_mild` | Mild |
| `2_moderate` | Moderate |
| `3_severe` | Severe |
| `4_proliferative` | Proliferative DR |

```sh
python -m pip install -r requirements-train.txt
python train.py data --out artifacts/model.keras
RETINA_MODEL_PATH=artifacts/model.keras python -m streamlit run app.py
```

Choose **Local model** in the UI. Only use the checkpoint you trained and trust. Training and inference share RGB conversion, EXIF orientation, and aspect-preserving padding to 224 × 224; the exported Keras model handles scaling to MobileNetV2's expected range. Training-only augmentation includes horizontal flips, small rotations, and contrast changes. The default frozen backbone downloads generic ImageNet weights on first use; a newly initialized five-way head is trained on the supplied data. Early stopping uses validation loss, and held-out accuracy, macro-F1 and a confusion matrix are saved in the companion metrics JSON. Softmax scores are not calibrated and cannot establish disease likelihood or rule out disease.

### Offline training smoke test

```sh
python synthetic_dataset.py data/synthetic
python train.py data/synthetic --weights none --epochs 1 --out artifacts/smoke.keras
```

The unpretrained frozen backbone and synthetic fixtures exercise plumbing only. Scores and metrics from this run have no clinical or benchmark meaning.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests cover intake and padding, malformed images, bound model outputs, class order, metrics, and Streamlit's demo/configuration flows. GitHub Actions runs the lightweight suite.

References: [TensorFlow transfer learning](https://www.tensorflow.org/tutorials/images/transfer_learning), [MobileNetV2 preprocessing](https://www.tensorflow.org/api_docs/python/tf/keras/applications/mobilenet_v2/preprocess_input).
