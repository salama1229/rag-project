from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "src" / "app.py"), default_timeout=15).run()
        self.assertFalse(self.app.exception)

    def test_sample(self):
        a = self.app
        self.assertEqual([t.label for t in a.tabs], ["Search", "Results", "How it works", "Limits"])
        self.assertEqual(a.metric[0].value, "71.48%")
        self.assertIn("المتحف الحربي", a.text[0].value)
        a.selectbox[0].select(0).run()
        self.assertEqual(a.text[0].value, "لا توجد معلومة كافية")

    def test_live(self):
        a = self.app
        a.radio[0].set_value("Live search").run()
        a.button[0].click().run()
        self.assertTrue(a.warning)
        hit = dict(title="مصر", text="القاهرة", score=0.8, passage_id="p1")
        fake = SimpleNamespace(_load_resources=lambda: (), retrieve_passages=lambda q, top_k: [hit])
        with patch.dict("sys.modules", {"src.retrieval": fake, "torch": SimpleNamespace(set_num_threads=lambda n: None)}):
            a.text_input[0].input("العاصمة")
            a.button[0].click().run()
            self.assertFalse(a.exception)
            self.assertEqual(a.text[-1].value, "القاهرة")
            self.assertEqual(len(a.get("download_button")), 3)
