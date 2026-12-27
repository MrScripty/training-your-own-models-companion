import unittest

from evaluate import score, select
from prepare import LABELS


class Scoring(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=i, label=l) for i, l in enumerate(LABELS)]
        self.cases = [dict(id=i, probabilities=[0.25] * 4, ms=1) for i in range(4)]

    def test_tied_prior(self):
        report = score(self.rows, self.cases[::-1])
        self.assertEqual(report["macro_f1"], 0.1)
        self.assertEqual(report["brier"], 0.75)
        self.assertEqual(report["confidence_gap"], 0)
        self.assertEqual(report["errors"], [1, 2, 3])

    def test_misaligned_and_invalid_predictions(self):
        for cases in [self.cases[:-1], self.cases + [self.cases[0]],
                      self.cases[1:] + [self.cases[0] | {"id": 5}], self.cases[:-1] + [dict(id=3, probabilities=[0] * 4)]]:
            with self.assertRaises(ValueError):
                score(self.rows, cases)

    def test_recall_floor_and_default(self):
        scores = {k: dict(macro_f1=0.6, recall={"access": 1}) for k in ["tfidf", "modernbert", "qwen", "lfm"]}
        scores["lfm"] = dict(macro_f1=0.8, recall={"access": 0.49})
        self.assertEqual(select(scores), "tfidf")
        scores["modernbert"]["macro_f1"] = scores["qwen"]["macro_f1"] = 0.7
        self.assertEqual(select(scores), "modernbert")
