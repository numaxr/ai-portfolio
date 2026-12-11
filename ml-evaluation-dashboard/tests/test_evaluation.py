import unittest

import pandas as pd

from evaluation import demo_predictions, model_detail, read_predictions, spreadsheet_safe_csv, summarize

HEADER = b"model,sample_id,y_true,y_pred,latency_ms\n"
VALID = HEADER + b"m,1,a,a,1\nm,2,b,a,3\nn,1,a,a,5\nn,2,b,b,7\n"


class EvaluationTests(unittest.TestCase):
    def test_quality_and_latency(self):
        scores = summarize(read_predictions(VALID)).set_index("model")
        self.assertEqual(list(scores.index), ["n", "m"])
        self.assertEqual(scores.loc["n", "macro_f1"], 1)
        self.assertEqual(scores.loc["m", "accuracy"], 0.5)
        self.assertAlmostEqual(scores.loc["m", "macro_f1"], 1 / 3)
        self.assertAlmostEqual(scores.loc["m", "p95_ms"], 2.9)

    def test_confusion_orientation(self):
        metrics, matrix = model_detail(read_predictions(VALID), "m")
        self.assertEqual(matrix.loc["b", "a"], 1)
        self.assertEqual(metrics.set_index("class").loc["b", "recall"], 0)

    def test_rejects_noncomparable_or_malformed_runs(self):
        for data, error in [
            (VALID + b"n,1,a,a,9\n", "one prediction"),
            (VALID.replace(b"n,2,b,b,7", b"n,2,a,b,7"), "Ground truth"),
            (VALID.replace(b"n,2,b,b,7", b"n,3,b,b,7"), "same held-out"),
            (VALID.replace(b"n,2,b,b,7", b"n,2,b,b,inf"), "finite"),
            (VALID.replace(b"n,2,b,b,7", b"n,2,b,,7"), "blank"),
            (b"\x80", "valid UTF-8"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                read_predictions(data)

    def test_prediction_only_labels_share_metric_denominator(self):
        table = read_predictions(HEADER + b"m,1,a,a,1\nn,1,a,b,1\n")
        scores = summarize(table).set_index("model")
        self.assertEqual(scores.loc["m", "macro_f1"], 0.5)
        self.assertEqual(scores.loc["n", "macro_f1"], 0)

    def test_export_neutralizes_formulas(self):
        raw = spreadsheet_safe_csv(pd.DataFrame({"model": ["=1+1", "safe"], "p95_ms": [1.0, 2.0]}))
        self.assertIn(b"'=1+1,1.0", raw)
        self.assertIn(b"safe,2.0", raw)

    def test_demo_has_two_models_over_the_same_holdout(self):
        samples = demo_predictions()
        self.assertEqual(samples["model"].nunique(), 2)
        self.assertEqual(set(samples.groupby("model").size()), {54})


if __name__ == "__main__":
    unittest.main()
