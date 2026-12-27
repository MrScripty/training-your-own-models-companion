import json
import os
import unittest

from render import ROOT, audit, mask


class Boundaries(unittest.TestCase):
    def test_ignore_prompt_keep_stop_and_skip_trailing_space(self):
        row = mask([1, 7], [1, 7, 9, 7, 10], 7, 4)
        self.assertEqual(row["labels"], [-100, -100, 9, 7])
        self.assertEqual(row["input_ids"], [1, 7, 9, 7])
        self.assertEqual(row["attention_mask"], [1] * 4)

    def test_reject_missing_extra_or_immediate_stop(self):
        for tail in ([], [4], [4, 7, 7], [7]):
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                mask([1], [1] + tail, 7, 10)

    def test_reject_different_prompt(self):
        with self.assertRaisesRegex(ValueError, "generation prompt"):
            mask([1, 2], [1, 3, 4, 7], 7, 4)

    def test_reject_truncated_stop(self):
        with self.assertRaisesRegex(ValueError, "context"):
            mask([1, 2], [1, 2, 4, 7], 7, 3)

    @unittest.skipUnless(os.getenv("CHECK_CACHED_TEMPLATES") == "1", "requires three cached tokenizers")
    def test_pinned_templates(self):
        self.assertEqual(audit(offline=True), json.loads((ROOT / "receipts/templates.json").read_bytes()))
        with self.assertRaisesRegex(ValueError, "context"):
            audit(offline=True, limit=64)
