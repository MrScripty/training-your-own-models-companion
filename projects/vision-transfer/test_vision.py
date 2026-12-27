import unittest
import numpy as np

from fit import batches, subset
from prepare import inventory, render


class Views(unittest.TestCase):
    def test_groups_and_replay(self):
        rows = inventory()
        groups = {}
        for r in rows:
            self.assertEqual(groups.setdefault(r["part"], r["split"]), r["split"])
        self.assertEqual(len(groups), 156)
        self.assertEqual(len({r["id"] for r in rows}), 312)
        a, b = rows[:2]
        pixels = lambda row: np.asarray(render(row["part"], row["view"], row["label"]))
        self.assertTrue(np.array_equal(pixels(a), pixels(a)))
        self.assertFalse(np.array_equal(pixels(a), pixels(b)))

    def test_budgets(self):
        rows = [r for r in inventory() if r["split"] == "train"]
        small, large = [subset(rows, n, 3) for n in (4, 32)]
        self.assertTrue(set(small) < set(large))
        for ids, passes in [(small, 16), (large, 2)]:
            order = [int(i) for batch in batches(ids, 3, 48) for i in batch]
            self.assertEqual(len(order), 384)
            self.assertEqual({order.count(i) for i in ids}, {passes})
