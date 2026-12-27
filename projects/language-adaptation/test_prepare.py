import tempfile
import unittest
from pathlib import Path

from prepare import generate, prepare, validate


class JobSplits(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "a", Path(folder) / "b"
            self.assertEqual(prepare(first), prepare(second))
            for p in first.iterdir():
                self.assertEqual(p.read_bytes(), (second / p.name).read_bytes())
            with self.assertRaises(FileExistsError):
                prepare(first)

    def test_counts_and_targets(self):
        groups = generate()
        self.assertEqual([len(groups[n]) for n in ("train", "validation", "test")], [144, 48, 48])
        for rows in groups.values():
            for r in rows:
                f = r["fields"]
                self.assertEqual(f["plan"] == "not agreed", r["kind"] in {"open", "uncertain"})
                self.assertEqual(r["target"], "{job}: {status}. {result}. Next step: {plan}.".format(**f))
                if r["corrected"]:
                    self.assertEqual(r["message"].split("Correction, ")[1].split()[0], f["result"].split()[0])
        self.assertEqual(groups["train"][0]["target"],
                         "Sign painting: partly done. 49 units inspected, 8 damaged. Next step: not agreed.")

    def test_leak_checks(self):
        for field, error in [("fields", "crosses"), ("message", "duplicate"), ("id", "duplicate")]:
            groups = generate()
            groups["validation"][0][field] = groups["train"][0][field]
            with self.assertRaisesRegex(ValueError, error):
                validate(groups)
