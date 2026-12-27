import unittest
from prepare import generate
from score import check, score


class Fidelity(unittest.TestCase):
    def test_full_credit_and_alignment(self):
        rows = generate()["validation"]
        outputs = {r["id"]: r["target"] for r in rows}
        self.assertEqual(score(rows, outputs)["exact"], 1)
        outputs.pop(rows[0]["id"])
        with self.assertRaises(ValueError):
            score(rows, outputs)

    def test_changed_fields(self):
        first, second = generate()["train"][:2]
        for row, old, new, field, extra in [
                (first, "49 units inspected, 8", "8 units inspected, 49", "result", False),
                (first, "not agreed", "Ben will check the lists on Monday", "plan", True),
                (second, "file the report", "collect signatures", "plan", False),
                (second, "Sign painting", "Book binding", "job", False)]:
            changed = row["target"].replace(old, new)
            marks = check(row, changed)
            self.assertFalse(marks["exact"])
            self.assertFalse(marks[field])
            self.assertEqual(marks["extra"], extra)
