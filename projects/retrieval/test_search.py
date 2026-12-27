import unittest
from copy import deepcopy

import numpy as np
from evaluate import audit, score
from index import ROOT, corpus, guard, lexical
from rank import fuse


class Retrieval(unittest.TestCase):
    def test_cases(self):
        rows, docs, queries = corpus()
        self.assertEqual((len(docs), len(queries)), (24, 72))
        lookup, _ = lexical(docs)
        for i, row in enumerate(rows):
            self.assertNotIn(row["question"], docs[i])
            self.assertEqual(lookup(row["code"]).argmax(), i)
            self.assertEqual(guard(rows, row["code"].lower()), row["id"])
        self.assertEqual(guard(rows, "P-170 or P-171"), "clarify")
        self.assertEqual(guard(rows, "Z-900"), "clarify")
        self.assertEqual(guard(rows, "printer"), "search")

    def test_ties(self):
        values = np.array([1., 1., 0., -1.])
        np.testing.assert_allclose(fuse(values, values), [2/61, 2/62, 0, 0])

    def test_replay(self):
        self.assertEqual(len(audit(ROOT / "receipts")["methods"]), 7)
        rows, _, questions = corpus()
        good = dict(queries=[dict(article=a, kind=k, order=[r["id"] for r in rows], ms=1)
                             for a, k, _ in questions], index_bytes=1)
        self.assertEqual(score(good, rows, questions)["hits"]["code"], 5)
        bad = deepcopy(good)
        bad["queries"][0]["order"].pop()
        with self.assertRaises(ValueError):
            score(bad, rows, questions)
        good["queries"].pop()
        with self.assertRaises(ValueError):
            score(good, rows, questions)
