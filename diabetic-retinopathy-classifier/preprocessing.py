"""Image intake and deterministic mock data. No images are bundled."""
import io
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

CLASS_DIRS = (
    "0_no_dr", "1_mild", "2_moderate", "3_severe", "4_proliferative",
)
LABELS = (
    "No apparent DR", "Mild", "Moderate", "Severe", "Proliferative DR",
)
SIZE = 224
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 20_000_000


def preprocess(image: Image.Image) -> np.ndarray:
    """Apply EXIF orientation, RGB conversion and aspect-preserving padding."""
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("Image exceeds the 20-megapixel limit.")
    fixed = ImageOps.exif_transpose(image).convert("RGB")
    fitted = ImageOps.pad(fixed, (SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.asarray(fitted, dtype=np.float32)


def decode(payload: bytes) -> np.ndarray:
    if len(payload) > MAX_BYTES:
        raise ValueError("Image exceeds the 8 MiB limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload), formats=["PNG", "JPEG"]) as image:
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Use a single-frame PNG or JPEG.")
                return preprocess(image)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ValueError("Upload a valid single-frame PNG or JPEG.") from exc


def load_path(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        return decode(stream.read(MAX_BYTES + 1))


def mock_image(level: int, seed: int = 0) -> Image.Image:
    """Generate an abstract disk with colored dots. It is not a fundus image."""
    if not 0 <= level < len(LABELS):
        raise ValueError("Example index must be between 0 and 4.")
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (192, 192), (9, 17, 26))
    draw = ImageDraw.Draw(image)
    cx, cy = rng.integers(88, 104, size=2)
    draw.ellipse((cx - 65, cy - 65, cx + 65, cy + 65), fill=(125, 62, 42))
    for angle in rng.uniform(0, 2 * np.pi, size=10):
        x, y = cx + 55 * np.cos(angle), cy + 55 * np.sin(angle)
        draw.line((int(cx), int(cy), int(x), int(y)), fill=(150, 73, 52), width=1)
    for _ in range((level + 1) * 4):
        x, y = rng.integers(52, 141, size=2)
        draw.ellipse((int(x - 2), int(y - 2), int(x + 2), int(y + 2)), fill=(255, 207, 142))
    return image


def mock_scores(selected: int) -> np.ndarray:
    """Fixed UI fixtures, unrelated to image pixels or model predictions."""
    if not 0 <= selected < len(LABELS):
        raise ValueError("Example index must be between 0 and 4.")
    scores = np.full(len(LABELS), 0.07)
    scores[selected] = 0.72
    return scores
