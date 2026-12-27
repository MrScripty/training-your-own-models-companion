import json
import unittest
import torch
from serve_check import CASES, compare
from pathlib import Path


class Serving(unittest.TestCase):
    def test_replay_and_refusals(self):
        cases = json.loads((Path(__file__).parent / "receipts/served.json").read_bytes())["cases"]
        self.assertEqual([r["id"] for r in cases], list(CASES))
        expected = torch.tensor([r["direct"] for r in cases])
        rows = [dict(index=i, embedding=r["served"]) for i, r in enumerate(cases)]
        self.assertEqual(compare(expected, rows), [0.] * 3)
        with self.assertRaises(ValueError):
            compare(expected, rows[::-1])
        for error in [1., float("nan")]:
            rows[0]["embedding"][0] = error
            with self.assertRaises(ValueError):
                compare(expected, rows)
