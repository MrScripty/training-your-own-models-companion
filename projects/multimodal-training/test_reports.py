import json
import unittest

from prepare import ACTIONS, pair, target
from score import parse, score


class Reports(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=k, label=k, view=0) for k in ACTIONS]
        self.outputs = {k: dict(image=k, text=json.dumps(target(k))) for k in ACTIONS}

    def test_swap(self):
        swapped = pair(self.cases, "swapped")
        with self.assertRaises(ValueError):
            score(self.cases, "swapped", self.outputs)
        predictions = {a["id"]: self.outputs[b["id"]] for a, b in zip(self.cases, swapped)}
        counts = score(self.cases, "swapped", predictions)
        self.assertEqual(counts["exact"], 0)
        self.assertEqual(counts["follows_image"], 3)
        self.assertEqual(counts["false_alarms"], 1)
        self.assertEqual(counts["wrong_defect"], 1)

    def test_malformed(self):
        self.assertEqual(parse('{"condition":1,"condition":2}'), {})
        self.outputs["intact"]["text"] = '{"condition":"chipped","action":"bad"}'
        result = score(self.cases, "paired", self.outputs)
        self.assertEqual(result["false_alarms"], 1)
        self.assertEqual(result["valid"], 2)
        self.assertEqual(result["exact"], 2)

    def test_missing(self):
        self.outputs.pop("chipped")
        with self.assertRaises(ValueError):
            score(self.cases, "paired", self.outputs)
