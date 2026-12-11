from pathlib import Path
import unittest
from unittest.mock import patch
import os

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class AppTests(unittest.TestCase):
    def test_demo_fixture_changes(self):
        app = AppTest.from_file(str(APP)).run()
        self.assertFalse(app.exception)
        self.assertIn("fixed UI examples", app.info[0].value)
        app.selectbox[0].set_value(3).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].label, "Top class: Severe")
        self.assertEqual(app.metric[0].value, "72.0%")

    def test_missing_model_explained(self):
        with patch.dict(os.environ, {"RETINA_MODEL_PATH": ""}):
            app = AppTest.from_file(str(APP)).run()
            app.radio[0].set_value("Local model").run()
        self.assertFalse(app.exception)
        self.assertIn("RETINA_MODEL_PATH", app.info[0].value)
