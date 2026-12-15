"""Unit tests for tools/neon_circuit_graph.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_circuit_graph as ncg

SAMPLE_YOSYS_JSON = {
    "modules": {
        "toy_pipe": {
            "cells": {
                "u_and1": {
                    "type": "$_AND_",
                    "port_directions": {"A": "input", "B": "input", "Y": "output"},
                    "connections": {"A": [2], "B": [3], "Y": [4]},
                },
                "u_xor1": {
                    "type": "$_XOR_",
                    "port_directions": {"A": "input", "B": "input", "Y": "output"},
                    "connections": {"A": [4], "B": [5], "Y": [6]},
                },
                "u_dff1": {
                    "type": "$_DFF_P_",
                    "port_directions": {"D": "input", "C": "input", "Q": "output"},
                    "connections": {"D": [6], "C": [1], "Q": [7]},
                },
            }
        }
    }
}


def test_build_circuit_graph():
    rep = ncg.build_circuit_graph(SAMPLE_YOSYS_JSON)
    assert rep.module == "toy_pipe"
    assert rep.node_count == 3
    assert rep.edge_count == 2
    assert rep.sequential_count == 1
    assert rep.combinational_count == 2
    assert rep.max_logic_depth == 2
    assert rep.estimated_delay_ps > 0.0
    assert 0.0 <= rep.congestion_risk <= 1.0


def test_cli_circuit_graph(tmp_path):
    src = tmp_path / "netlist.json"
    out = tmp_path / "graph.json"
    src.write_text(json.dumps(SAMPLE_YOSYS_JSON))
    rc = ncg.main([str(src), "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["node_count"] == 3
    assert len(data["edges"]) == 2
