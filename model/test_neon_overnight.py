"""Unit tests for tools/neon_overnight.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_overnight as no


def test_run_bounded_search_archives_results_and_failures(tmp_path):
    def fake_eval(seed: int):
        if seed == 2:
            raise RuntimeError("synthetic OOM")
        return {"seed": seed}, float(seed * 10), {"tps": float(seed * 100)}

    manifest = no.run_bounded_search(
        run_name="unit_test",
        seeds=[1, 2, 3, 4],
        evaluator=fake_eval,
        archive_dir=tmp_path / "run1",
        budget_seconds=60.0,
        top_k=2,
    )
    assert manifest.completed_trials == 3
    assert manifest.failed_trials == 1
    assert manifest.stopped_reason == "completed"
    assert [f.seed for f in manifest.finalists] == [4, 3]
    assert (tmp_path / "run1" / "manifest.json").exists()
    assert len(list((tmp_path / "run1" / "results").glob("*.json"))) == 3
    assert len(list((tmp_path / "run1" / "failures").glob("*.json"))) == 1


def test_cli_overnight(tmp_path):
    arch = tmp_path / "cli_run"
    rc = no.main(["--name", "smoke", "--trials", "4", "--archive-dir", str(arch)])
    assert rc == 0
    data = json.loads((arch / "manifest.json").read_text())
    assert data["completed_trials"] == 4
    assert len(data["finalists"]) == 3
