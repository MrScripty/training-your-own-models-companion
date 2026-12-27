import unittest
from definitions import definitions
from audit import ROOT, load


class Definitions(unittest.TestCase):
    def test_all_steps_track_their_inputs(self):
        expected = dict(definitions())
        self.assertEqual(set(expected), set((ROOT / "project/steps").glob("*.json")))
        for path, step in expected.items():
            self.assertEqual(load(path), step)
            for name in step["run"]["sources"]:
                self.assertTrue((ROOT / name).is_file(), name)
