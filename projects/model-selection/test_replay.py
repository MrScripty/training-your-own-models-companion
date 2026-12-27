import json
import shutil
import tempfile
import unittest
from pathlib import Path

from replay import ARCHIVE, replay


class StoredStudy(unittest.TestCase):
    def test_frozen_selection(self):
        with tempfile.TemporaryDirectory() as base:
            result = replay(Path(base) / "data")
        self.assertEqual(result["test"]["selected"], "lfm")
        self.assertFalse(result["test"]["confirmed"])
        scores = result["test"]["metrics"]
        gain = scores["lfm"]["macro_f1"] - scores["tfidf"]["macro_f1"]
        self.assertGreater(gain, 0.048)
        self.assertLess(gain, 0.05)

    def test_changed_selection_is_rejected(self):
        with tempfile.TemporaryDirectory() as base:
            archive = shutil.copytree(ARCHIVE, Path(base) / "results")
            path = archive / "validation/report.json"
            saved = json.loads(path.read_bytes())
            saved["selected"] = "modernbert"
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "validation scores"):
                replay(Path(base) / "data", archive)
