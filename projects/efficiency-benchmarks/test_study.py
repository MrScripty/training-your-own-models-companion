import json
import unittest
from pathlib import Path

from measure import SOURCE, profiles, replay
from summarize import decision, score

ROOT = Path(__file__).resolve().parent / "receipts"


class Budget(unittest.TestCase):
    def test_comparisons(self):
        self.assertEqual(replay(SOURCE / "receipts/work-orders"),
                         json.loads((ROOT / "profiles.json").read_bytes()))
        result = decision(ROOT, True)
        self.assertEqual(result, json.loads((ROOT / "distillation.json").read_bytes()))
        self.assertEqual(result["chosen"], "hard")
        self.assertFalse(result["passes"])
        self.assertGreater(result["test"]["hard"]["cost_s"], result["test"]["teacher"]["cost_s"])

    def test_wrong_tokens(self):
        records = json.loads((SOURCE / "receipts/work-orders/test.json").read_bytes())
        records["qwen-7"]["tokens"] -= 1
        with self.assertRaises(ValueError):
            profiles(records)

    def test_missing_prediction(self):
        record = json.loads((ROOT / "test/receipt.json").read_bytes())
        record["records"][1]["predictions"].pop("test-005")
        with self.assertRaises(ValueError):
            score(record, "test")
