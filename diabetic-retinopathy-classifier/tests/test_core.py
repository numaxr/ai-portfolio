import io
import unittest

import numpy as np
from PIL import Image

from model import predict
from preprocessing import SIZE, decode, mock_image, mock_scores
from train import metrics


class CoreTest(unittest.TestCase):
    def test_padding_preserves_aspect_and_scales_to_model_size(self):
        image = Image.new("L", (60, 30), 220)
        with io.BytesIO() as raw:
            image.save(raw, "PNG")
            pixels = decode(raw.getvalue())
        self.assertEqual(pixels.shape, (SIZE, SIZE, 3))
        self.assertEqual(pixels.dtype, np.float32)
        self.assertTrue((pixels[0] == 0).all())
        self.assertTrue((pixels[SIZE // 2] == 220).all())

    def test_bad_image(self):
        with self.assertRaisesRegex(ValueError, "valid single-frame"):
            decode(b"not an image")

    def test_demo_scores_are_fixed_and_complete(self):
        self.assertEqual(mock_image(3, 21).tobytes(), mock_image(3, 21).tobytes())
        scores = mock_scores(3)
        self.assertEqual(len(scores), 5)
        self.assertEqual(int(scores.argmax()), 3)
        self.assertAlmostEqual(float(scores.sum()), 1)

    def test_predict_validates_scores(self):
        pixels = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
        output = predict(lambda x, training: np.array([[0.7, 0.1, 0.1, 0.05, 0.05]]), pixels)
        self.assertAlmostEqual(output[0], 0.7)
        with self.assertRaisesRegex(ValueError, "valid class scores"):
            predict(lambda x, training: np.ones((1, 5)), pixels)

    def test_metrics_and_confusion_orientation(self):
        result = metrics([0, 1, 2, 3, 4], [0, 0, 2, 3, 4])
        self.assertEqual(result["accuracy"], 0.8)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 3) / 5)
        self.assertEqual(result["confusion_matrix_actual_by_predicted"][1][0], 1)
