"""Generate disposable synthetic images solely to smoke-test training."""
import argparse
from pathlib import Path

from preprocessing import CLASS_DIRS, mock_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Path to a new directory")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for split_index, split in enumerate(("train", "val", "test")):
        for index, name in enumerate(CLASS_DIRS):
            dest = args.out / split / name
            dest.mkdir(parents=True)
            for i in range(2 if split == "train" else 1):
                mock_image(index, 1000 * split_index + 100 * index + i).save(dest / f"{i}.png")
    print(f"Wrote synthetic training smoke fixtures to {args.out}")


if __name__ == "__main__":
    main()
