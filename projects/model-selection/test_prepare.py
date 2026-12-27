import json
import tempfile
import unittest
from pathlib import Path

from prepare import LABELS, SPLITS, prepare, validate


class SplitTests(unittest.TestCase):
    def test_replay_and_balance(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            self.assertEqual(prepare(a), prepare(b))
            for path in a.iterdir():
                self.assertEqual(path.read_bytes(), (b / path.name).read_bytes())
            report = json.loads((a / "manifest.json").read_text())
            for name, count in zip(SPLITS, (9, 3, 4)):
                split = report["splits"][name]
                self.assertEqual(split["messages"], dict.fromkeys(LABELS, count * 2))
                self.assertEqual(split["customers"], count * 4)
            with self.assertRaises(FileExistsError):
                prepare(a)

    def test_reject_leaks(self):
        row = dict(id="one", customer="A", text="hello")
        for field, error in [("id", "duplicate case"), ("customer", "crosses"), ("text", "duplicated")]:
            other = dict(id="two", customer="B", text="world")
            other[field] = row[field]
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                validate(dict(train=[row], validation=[other], test=[]))
