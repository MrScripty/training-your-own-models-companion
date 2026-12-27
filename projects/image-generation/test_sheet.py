import csv
import unittest
from evaluate import ROOT, panel, replay, tally


class Review(unittest.TestCase):
    def test_both_axes(self):
        result = replay(ROOT / "receipts")
        self.assertTrue(result["z"]["passes"])
        self.assertFalse(result["sd"]["passes"])
        self.assertGreater(result["sd"]["content"], result["sd"]["both"])

    def test_blank_or_duplicated_mark(self):
        root = ROOT / "receipts"
        rows = panel(root)
        with (root / "scores.csv").open() as stream:
            marks = list(csv.DictReader(stream))
        marks[0]["content"] = ""
        with self.assertRaises(ValueError):
            tally(rows, marks, {})
        marks[0] = marks[1]
        with self.assertRaises(ValueError):
            tally(rows, marks, {})

    def test_coverage(self):
        rows = panel(ROOT / "receipts")
        for row in rows:
            row["distance"] = 0.3
        marks = [dict(id=str(i+1), content=str(int(not r["file"].startswith("boot"))),
                      presentation="1") for i, r in enumerate(rows)]
        result = tally(rows, marks, {"sd": [0], "z": [0]})
        self.assertEqual(result["sd"]["both"], 9)
        self.assertFalse(result["sd"]["passes"])
