import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import neon_postroute as post
from tools import neon_replay as replay
from tools.neon_route_watch import progress, snapshot


class RouteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_intermediate_counts_not_final(self):
        text = "".join(f"[INFO DRT-0195] Start {i}th optimization iteration.\n"
                       f"[INFO DRT-0199]   Number of violations = {v}.\n"
                       for i, v in enumerate([25, 20, 20, 21, 20]))
        row = progress(text + "[INFO DRT-0195] Start 5th stubborn tiles iteration.\n"
                       "    Completing 30% with 0 violations.\n")
        self.assertEqual((row["state"], row["iteration"], row["percent"]), ("plateau", 5, 30))
        self.assertEqual(row["last"], 20)
        self.assertEqual(row["iterations_without_improvement"], 3)

    def test_local_writer_check(self):
        log = self.dir / "openroad.log"
        log.write_text("starting")
        with patch("tools.neon_route_watch.local_writers", return_value=[]) as writers:
            self.assertEqual(snapshot(self.dir)["state"], "incomplete")
            writers.assert_not_called()
            self.assertEqual(snapshot(self.dir, True)["state"], "no local writer")
            writers.return_value = [123]
            self.assertEqual(snapshot(self.dir, True)["local_writer_pids"], [123])
            log.write_text("NEON_REPLAY_DONE\n")
            self.assertEqual(snapshot(self.dir, True)["state"], "routing finished")

    def test_states(self):
        (self.dir / "replay.tcl").touch()
        self.assertEqual(snapshot(self.dir)["state"], "not started")
        (self.dir / "openroad.log").write_text("NEON_GLOBAL_DONE\n")
        self.assertEqual(snapshot(self.dir)["state"], "global only")
        (self.dir / "process.json").write_text(json.dumps(dict(returncode=1, wall_s=5)))
        self.assertEqual(snapshot(self.dir)["state"], "error")
        self.assertEqual(progress("NEON_REPLAY_DONE\n[ERROR ODB-1] bad")["state"], "error")

    def test_memory_gate(self):
        mem = self.dir / "meminfo"
        mem.write_text("MemFree: 32 kB\nMemAvailable: 4096 kB\n")
        self.assertEqual(replay.available_mib(mem), 4)
        mem.write_text("MemFree: 2048 kB\n")
        with self.assertRaises(ValueError):
            replay.available_mib(mem)

    def test_serial_slot_waits_for_memory(self):
        from unittest.mock import Mock
        lock = Mock()
        with patch.dict("sys.modules", {"fcntl": lock}), patch.object(Path, "glob", return_value=[]), \
             patch.object(replay, "available_mib", side_effect=[128, 2048]), \
             patch.object(replay.time, "sleep") as sleep, patch("builtins.print"):
            with replay.replay_slot(self.dir, 1024, interval=5):
                lock.flock.assert_called_once()
                sleep.assert_called_once_with(5)

    def test_archived_metrics_require_exact_corners(self):
        ref = self.dir / "metrics.json"
        ref.write_text("{}")
        with patch.object(post, "spef_inventory", return_value={}):
            with self.assertRaisesRegex(ValueError, "corner set"):
                post.check_archive("top", self.dir, self.dir, ref)

    def test_spef_names_may_be_renumbered(self):
        paths = {}
        for i, rc in enumerate(post.RC):
            paths[rc] = self.dir / rc
            paths[rc].write_text(f'*DESIGN "top"\n*{i} n\n*D_NET *{i} 0.1\n*END\n')
        self.assertEqual(post.spef_inventory(paths, "top")["max"]["nets"], 1)
        with self.assertRaises(ValueError):
            post.spef_inventory(paths, "other")
        for bad in ("*D_NET different 0.1\n*END", "*D_NET n 0.1", "*D_NET *7 0.1\n*END"):
            paths["nom"].write_text('*DESIGN "top"\n' + bad)
            with self.assertRaises(ValueError):
                post.spef_inventory(paths, "top")

    def test_worst_corner(self):
        rows = {str(i): dict(setup_ns=i, hold_ns=7-i, slew=0, cap=0, fanout=0)
                for i in range(9)}
        rows["4"]["cap"] = 2
        worst = post.summarize(rows, set(rows))
        self.assertEqual(worst["setup_ns"]["corner"], "0")
        self.assertFalse(worst["hold_ns"]["passed"])
        self.assertEqual(worst["cap"]["corner"], "4")
        with self.assertRaises(ValueError):
            post.summarize(rows, {"0"})

    def test_failed_extraction_does_not_pass(self):
        with patch.object(post.subprocess, "run") as fake:
            fake.return_value.returncode = 0
            with self.assertRaisesRegex(ValueError, "extraction failed"):
                post.extract("openroad", self.dir / "a.odb", "top", self.dir, "nom",
                             self.dir / "rules")

    def test_full_flow_and_reuse_guard(self):
        path = self.dir / "source"
        path.write_text("source")
        rules = self.dir / "libs.tech/openlane"
        rules.mkdir(parents=True)
        for rc in post.RC:
            (rules / f"rules.openrcx.sky130A.{rc}.calibre").write_text(rc)
        views = dict(root=self.dir, problems=[], liberty={k: [path] for k in ("ss", "tt", "ff")})
        args = post.argparse.Namespace(top="top", odb=path, sdc=path, root=self.dir,
                                       out=self.dir / "out", openroad="openroad", sta="sta")

        def extract(exe, odb, top, out, rc, deck):
            spef = out / rc
            spef.write_text(f'*DESIGN "top"\n*D_NET a 0.1\n*END\n')
            return spef

        with patch.object(post, "resolve", return_value=views), patch.object(post, "extract", extract), \
             patch.object(post, "measure", return_value=dict(setup_ns=1, hold_ns=1, slew=1, cap=0, fanout=0)) as sta, \
             patch("builtins.print"):
            self.assertEqual(post.run(args), 1)
            self.assertEqual(sta.call_count, 9)
            self.assertFalse(json.loads((args.out / "electrical.json").read_text())["electrical_pass"])
            with self.assertRaises(FileExistsError):
                post.run(args)

