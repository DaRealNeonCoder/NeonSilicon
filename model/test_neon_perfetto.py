"""Unit tests for tools/neon_perfetto.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_perfetto as npf


def test_build_decode_step_trace():
    trace = npf.build_decode_step_trace(layers=2, clusters=2, clock_ghz=1.5)
    events = trace["traceEvents"]
    assert trace["displayTimeUnit"] == "ns"
    assert any(e["ph"] == "M" and e["name"] == "process_name" for e in events)
    assert any(e["ph"] == "X" and e["cat"] == "compute" for e in events)
    assert any(e["ph"] == "C" and e["name"] == "Active_Utilization" for e in events)


def test_cli_perfetto_export(tmp_path):
    out = tmp_path / "trace.json"
    rc = npf.main(["--layers", "2", "--clusters", "2", "--clock-ghz", "1.5", "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert len(data["traceEvents"]) > 10
