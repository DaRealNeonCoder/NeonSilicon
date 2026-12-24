import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO

from tools import neon_corner_diff as diff


class CornerDiffTest(unittest.TestCase):
    def setUp(self):
        self.data = dict.fromkeys(diff.PHYSICAL.values(), 0)
        for name, key in diff.CORNER.items():
            self.data[key + "__corner:ss"] = 0.2 if name in diff.TIMING else 0

    def run_cli(self, candidate, *args):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("before", "after")]
            for path, data in zip(paths, [self.data, candidate]):
                path.write_text(json.dumps(data), encoding="utf-8")
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                return diff.main([*map(str, paths), *args])

    def test_margin_loss_can_still_pass(self):
        candidate = dict(self.data, timing__setup__ws=100)
        candidate["timing__setup__ws__corner:ss"] = 0
        self.assertEqual(self.run_cli(candidate), 0)
        self.assertEqual(self.run_cli(candidate, "--fail-on-regression"), 1)

    def test_improvement_does_not_clear_failure(self):
        self.data["timing__setup__ws__corner:ss"] = -1
        candidate = self.data.copy()
        candidate["timing__setup__ws__corner:ss"] = -0.1
        candidate["design__max_fanout_violation__count__corner:ss"] = 132
        report = diff.compare(self.data, candidate)
        self.assertEqual((report["failures"], report["regressions"]), (2, 1))
        self.assertEqual(self.run_cli(candidate, "--json"), 1)

    def test_physical_gate(self):
        self.assertEqual(self.run_cli(dict(self.data, magic__drc_error__count=1)), 1)

    def test_missing_evidence(self):
        candidate = self.data.copy()
        del candidate["design__lvs_error__count"]
        self.assertEqual(self.run_cli(candidate), 2)
        self.assertEqual(self.run_cli(self.data, "--expect-corners", "9"), 2)
        candidate = {k: v for k, v in self.data.items() if "__corner:" not in k}
        self.assertEqual(self.run_cli(candidate), 2)

    def test_bad_counts(self):
        for bad in (-1, 0.1, True, None, float("nan"), "0"):
            with self.subTest(bad=bad):
                self.assertEqual(self.run_cli(dict(self.data, route__drc_errors=bad)), 2)

