from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class DashboardTests(unittest.TestCase):
    def test_demo_and_model_selector(self):
        app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "2")
        app.selectbox[0].set_value("Logistic regression").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value, "Logistic regression")

    def test_upload_flow(self):
        app = AppTest.from_file(str(APP)).run()
        app.sidebar.radio[0].set_value("Upload CSV").run()
        self.assertFalse(app.exception)
        self.assertIn("Upload a prediction CSV", app.info[0].value)
        fixture = ("model,sample_id,y_true,y_pred,latency_ms\n"
                   "first,001,cat,cat,0.18\nfirst,002,dog,cat,0.21\n"
                   "second,001,cat,cat,0.23\nsecond,002,dog,dog,0.20\n")
        app.sidebar.file_uploader[0].set_value(("sample.csv", fixture.encode(), "text/csv")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "2")
        self.assertEqual(app.metric[2].value, "1.000")
        app.sidebar.file_uploader[0].set_value(("bad.csv", b"invalid\n1", "text/csv")).run()
        self.assertFalse(app.exception)
        self.assertIn("Missing columns", app.error[0].value)
