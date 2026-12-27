import json
import unittest

from export_router import ROOT, eligible, summarize
from router import predict


class Router(unittest.TestCase):
    def test_unknown(self):
        model = dict(terms=[("desk", 2)], weights=[[100], [0]], bias=[5, 0],
                     threshold=.6, labels=["access", "invoice"])
        self.assertEqual(predict("ZZZ", model)["desk"], "review")
        self.assertEqual(predict("DESK!", model)["desk"], "access")

    def test_decision(self):
        for filename, key in [("package", "validation"), ("new-desk", "holdout")]:
            report = json.loads((ROOT / f"receipts/desk/{filename}.json").read_bytes())
            self.assertEqual(report[key], summarize(report["cases"]))
            self.assertEqual(eligible(report[key]), key == "validation")
        self.assertFalse(eligible(dict(total=20, suggested=0, correct=0, unsafe=0)))
