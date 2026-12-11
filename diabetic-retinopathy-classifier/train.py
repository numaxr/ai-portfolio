"""Train a five-class MobileNetV2 classifier on independently prepared splits."""
import argparse
import json
from pathlib import Path

import numpy as np

from model import build
from preprocessing import CLASS_DIRS, SIZE, load_path


def scan_split(path: Path) -> list[tuple[Path, int]]:
    if not path.is_dir() or {d.name for d in path.iterdir() if d.is_dir()} != set(CLASS_DIRS):
        raise ValueError(f"{path} must contain exactly the five expected class directories.")
    samples = []
    for index, name in enumerate(CLASS_DIRS):
        images = sorted(p for p in (path / name).iterdir()
                        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not images:
            raise ValueError(f"No JPEG or PNG images in {path / name}.")
        samples.extend((image, index) for image in images)
    return samples


def dataset(samples, batch_size, *, shuffle=False, seed=42):
    import tensorflow as tf

    def rows():
        for path, label in samples:
            try:
                yield load_path(path), label
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc

    data = tf.data.Dataset.from_generator(
        rows, output_signature=(tf.TensorSpec((SIZE, SIZE, 3), tf.float32),
                                tf.TensorSpec((), tf.int32)),
    ).apply(tf.data.experimental.assert_cardinality(len(samples)))
    if shuffle:
        data = data.shuffle(min(len(samples), 512), seed=seed)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return data.with_options(options).batch(batch_size).prefetch(1)


def metrics(truth, predicted):
    confusion = np.zeros((len(CLASS_DIRS), len(CLASS_DIRS)), dtype=int)
    np.add.at(confusion, (truth, predicted), 1)
    hits = confusion.diagonal()
    supports = confusion.sum(axis=1)
    counts = confusion.sum(axis=0)
    denom = supports + counts
    scores = np.divide(2 * hits, denom, out=np.zeros(len(CLASS_DIRS)), where=denom != 0)
    return {"accuracy": float(hits.sum() / len(truth)), "macro_f1": float(scores.mean()),
            "class_order": list(CLASS_DIRS), "samples": len(truth),
            "confusion_matrix_actual_by_predicted": confusion.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Contains train/, val/ and test/ splits")
    parser.add_argument("--out", type=Path, required=True, help="New .keras checkpoint")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet",
                        help="Use none only for offline pipeline smoke tests.")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    report = args.out.with_suffix(".metrics.json")
    if args.out.suffix != ".keras" or args.out.exists() or report.exists():
        parser.error("Choose a new .keras path with no existing companion metrics JSON.")
    try:
        split = {name: scan_split(args.data / name) for name in ("train", "val", "test")}
    except ValueError as exc:
        parser.error(str(exc))

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = build(None if args.weights == "none" else args.weights)
    train = dataset(split["train"], args.batch_size, shuffle=True, seed=args.seed)
    val = dataset(split["val"], args.batch_size)
    test = dataset(split["test"], args.batch_size)
    model.fit(train, validation_data=val, epochs=args.epochs, callbacks=[
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                         restore_best_weights=True),
    ])
    predicted = model.predict(test, verbose=0).argmax(axis=1)
    summary = metrics([label for _, label in split["test"]], predicted)
    summary.update({"backbone_weights": args.weights, "seed": args.seed})
    model.save(args.out)
    report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out} and {report}")


if __name__ == "__main__":
    main()
