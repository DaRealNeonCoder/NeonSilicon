from pathlib import Path
import tempfile
import unittest

from tools.neon_triage import analyze, trace_nets, KEYS


class TriageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.metrics = {}
        for corner, margin in (("ss", "-0.9"), ("tt", "-0.1")):
            d = self.root / corner
            d.mkdir()
            (d / "violator_list.rpt").write_text(
                f"Violator List\n[setup reg-reg] u/Q -> d/D : {margin}\n")
            (d / "checks.rpt").write_text(
                " -0.1 slack (VIOLATED)\nmax slew\nd/D 1 1.5 -5e-1 (VIOLATED)\n"
                "max fanout\nu/Q 8 9 (VIOLATED)\nmax capacitance\nu/Q 2 3 -1 (VIOLATED)\n"
                "max slew violation count 1\nmax cap violation count 1\n"
                "max fanout violation count 1\n")
            for kind, key in KEYS.items():
                self.metrics[f"{key}__corner:{corner}"] = int(kind != "hold")

    def test_group_and_trace(self):
        rows = analyze(self.root, self.metrics)["checks"]
        self.assertEqual(len(rows["setup"]), 1)
        self.assertEqual(rows["setup"][0]["slack"], -0.9)
        self.assertEqual(rows["setup"][0]["worst_corner"], "ss")
        self.assertEqual(len(rows["slew"][0]["evidence"]), 2)
        self.assertEqual(rows["fanout"][0]["slack"], -1)
        self.assertTrue(rows["cap"][0]["evidence"]["tt"]["source"].endswith("checks.rpt:7"))

    def test_missing_corner(self):
        self.metrics["timing__hold_vio__count__corner:ff"] = 0
        with self.assertRaisesRegex(ValueError, "corner set"):
            analyze(self.root, self.metrics)

    def test_count_mismatch(self):
        self.metrics["timing__setup_vio__count__corner:ss"] = 2
        with self.assertRaisesRegex(ValueError, "metrics"):
            analyze(self.root, self.metrics)

    def test_truncated(self):
        (self.root / "ss/checks.rpt").write_text("")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            analyze(self.root)

    def test_bad_pin(self):
        p = self.root / "tt/checks.rpt"
        p.write_text(p.read_text().replace("1.5", "oops"))
        with self.assertRaisesRegex(ValueError, "electrical row"):
            analyze(self.root)

    def test_trace_direction_not_connection_order(self):
        layout, lef = self.root / "a.def", self.root / "a.lef"
        layout.write_text("COMPONENTS 2 ;\n- d FF ;\n- u FF ;\nEND COMPONENTS\n"
                          "NETS 1 ;\n- wire ( d D )\n ( u Q ) + USE SIGNAL ;\nEND NETS\n")
        lef.write_text("MACRO FF\nPIN Q\n DIRECTION OUTPUT ;\nEND Q\n"
                       "PIN D\n DIRECTION INPUT ;\nEND D\nEND FF\n")
        report = analyze(self.root)
        trace_nets(report, layout, lef)
        self.assertEqual(report["checks"]["slew"][0]["outputs"], ["u/Q"])
        self.assertEqual(report["checks"]["setup"][0]["net"], "wire")

