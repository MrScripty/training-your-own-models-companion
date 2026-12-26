import unittest

from compare import TRAIN, VALID, compare


class Comparison(unittest.TestCase):
    def test_both_methods_use_the_same_cases(self):
        result = compare(TRAIN, VALID)
        self.assertEqual(result["accuracy"], {"majority": 0.5, "overlap": 0.75})
        self.assertEqual([case["customer"] for case in result["cases"]], list("efgh"))
        self.assertEqual(result["cases"][2]["overlap"], "refund")

    def test_rejects_shared_customer(self):
        with self.assertRaisesRegex(ValueError, "crosses"):
            compare(TRAIN, VALID + TRAIN[:1])

    def test_rejects_duplicate_validation_id(self):
        with self.assertRaisesRegex(ValueError, "one validation"):
            compare(TRAIN, VALID + VALID[:1])
