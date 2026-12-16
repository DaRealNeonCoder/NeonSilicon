"""Unit tests for tools/neon_circuit_graph.py (v2: Yosys-JSON + OpenDB extraction)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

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


# ---------------------------------------------------------------------------
# Backwards compatibility (v1 contract)
# ---------------------------------------------------------------------------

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


def test_build_circuit_graph_basics_intact():
    # v1 numeric answers must not drift: exact expected values on the toy design
    rep = ncg.build_circuit_graph(SAMPLE_YOSYS_JSON, stage_delay_ps=42.0)
    assert rep.max_fanout == 1
    assert rep.mean_fanout == 0.667
    assert rep.congestion_risk == 0.12
    assert rep.estimated_delay_ps == 90.99


def test_cli_circuit_graph(tmp_path):
    src = tmp_path / "netlist.json"
    out = tmp_path / "graph.json"
    src.write_text(json.dumps(SAMPLE_YOSYS_JSON))
    rc = ncg.main([str(src), "--output", str(out)])
    assert rc == 0
    data = json.loads(out.read_text())
    assert data["node_count"] == 3
    assert len(data["edges"]) == 2
    # v2: Yosys-JSON-only graphs declare they are estimates (Rule of Iron)
    assert data["measurement_kind"] == "pre_route_estimate"
    assert data["post_route_extracted"] is False


# ---------------------------------------------------------------------------
# v2 OpenDB extraction (stubbed driver — offline unit coverage)
# ---------------------------------------------------------------------------

_STUB_TABLES = {
    "nodes": [
        {"node_id": -1, "node_name": "u1", "node_type": "INST", "is_sequential": False,
         "is_port": False, "x_um": 1.0, "y_um": 2.0, "master": "inv_1", "area_um2": 0.5},
        {"node_id": -1, "node_name": "u2", "node_type": "INST", "is_sequential": False,
         "is_port": False, "x_um": 3.0, "y_um": 2.0, "master": "nand_1", "area_um2": 0.7},
        {"node_id": -1, "node_name": "dff0", "node_type": "INST", "is_sequential": True,
         "is_port": False, "x_um": 5.0, "y_um": 2.0, "master": "dff_1", "area_um2": 1.2},
        {"node_id": -1, "node_name": "IN", "node_type": "PI", "is_sequential": False,
         "is_port": True, "x_um": 0.0, "y_um": 2.0, "master": "PORT", "area_um2": 0.0},
        {"node_id": -1, "node_name": "OUT", "node_type": "PO", "is_sequential": False,
         "is_port": True, "x_um": 8.0, "y_um": 2.0, "master": "PORT", "area_um2": 0.0},
    ],
    "edges": [
        {"edge_id": 0, "src": "IN", "dst": "u1", "net_name": "n1", "net_id": 0,
         "edge_kind": "port_to_cell", "net_hpwl_um": 1.0, "net_fanout": 1, "net_pin_count": 2},
        {"edge_id": 1, "src": "u1", "dst": "u2", "net_name": "n2", "net_id": 1,
         "edge_kind": "cell_to_cell", "net_hpwl_um": 2.0, "net_fanout": 1, "net_pin_count": 2},
        {"edge_id": 2, "src": "u2", "dst": "dff0", "net_name": "n3", "net_id": 2,
         "edge_kind": "cell_to_cell", "net_hpwl_um": 2.0, "net_fanout": 1, "net_pin_count": 2},
        {"edge_id": 3, "src": "dff0", "dst": "OUT", "net_name": "n4", "net_id": 3,
         "edge_kind": "cell_to_port", "net_hpwl_um": 3.0, "net_fanout": 1, "net_pin_count": 2},
    ],
    "pins": [{"pin": "u1/A", "node": "u1", "pin_name": "A", "io_type": "INPUT"}],
    "graph_features": {
        "num_nodes": 5, "num_edges": 4, "num_nets": 4,
        "sta_wns_ns": 0.123, "rudy_density_max": 0.5,
    },
}


def _write_stub(tmp_path: Path) -> str:
    (tmp_path / "canned.json").write_text(json.dumps(_STUB_TABLES))
    stub = tmp_path / "stub_driver.py"
    stub.write_text(
        "import argparse, json\n"
        "ap = argparse.ArgumentParser()\n"
        "ap.add_argument('--odb'); ap.add_argument('--out'); ap.add_argument('--grid-n', type=int)\n"
        "ap.add_argument('--lib', action='append', default=[]); ap.add_argument('--sdc', default='')\n"
        "a = ap.parse_args()\n"
        "tables = json.load(open(r'%s'))\n"
        "json.dump(tables, open(a.out, 'w'))\n" % str(tmp_path / "canned.json"),
        encoding="utf-8",
    )
    return f"python3 {stub}"


@pytest.fixture()
def stub_env(tmp_path, monkeypatch):
    monkeypatch.setenv(ncg._ODB_DRIVER_ENV, _write_stub(tmp_path))
    return tmp_path


def test_export_odb_circuit_graph_stub(stub_env):
    artifact = ncg.export_odb_circuit_graph(
        "fake.odb", liberty="fake.lib", sdc_path="fake.sdc",
        out_dir=stub_env / "work", source_root=stub_env,
    )

    # Rule of Iron markers
    assert artifact["post_route_extracted"] is True
    assert artifact["pre_route_estimate"] is False
    assert artifact["measurement_kind"] == "post_route_extracted"

    # CircuitNet 3.0 tables present with stable column layout
    tabs = artifact["tables"]
    assert artifact["columns"]["nodes"] == ncg._CIRCUITNET_COLUMNS["nodes"]
    assert artifact["columns"]["edges"] == ncg._CIRCUITNET_COLUMNS["edges"]
    nodes = {n["node_name"]: n for n in tabs["nodes"]}
    assert len(nodes) == 5

    # topological recomputation: fanout/fanin/logic depth
    assert nodes["u1"]["fanout"] == 1
    assert nodes["u2"]["fanin"] == 1 and nodes["u2"]["fanout"] == 1
    assert nodes["IN"]["fanout"] == 1  # port-to-cell counts as driver fanout
    assert nodes["u1"]["logic_depth"] == 2
    assert nodes["u2"]["logic_depth"] == 3

    # sequential boundary: dff0 restarts depth at 1
    assert nodes["dff0"]["logic_depth"] == 1

    # L1-normalized CircuitNet features
    gf = tabs["graph_features"]
    assert gf["features_norm_nodes"] == 5
    assert gf["features_norm_edges"] == 4
    assert gf["features_norm_level"] == 3
    assert {k for k in gf if k.startswith("features_norm_")} == {
        "features_norm_nodes", "features_norm_edges", "features_norm_level",
    }

    # supplementary pin table propagated when driver supplies it
    assert "pins" in tabs
    assert artifact["source_odb"].endswith("fake.odb")


def test_export_odb_yosys_fanout_override(stub_env):
    artifact = ncg.export_odb_circuit_graph(
        "fake.odb", out_dir=stub_env / "work2", source_root=stub_env,
        yosys_json=SAMPLE_YOSYS_JSON,
    )
    # Yosys override only affects matching node names (toy_pipe cells don't match
    # the stub's node set) — topology stays as computed from the ODB walk.
    nodes = {n["node_name"]: n for n in artifact["tables"]["nodes"]}
    assert nodes["u1"]["fanout"] == 1
    assert nodes["dff0"]["fanout"] == 1


def test_export_odb_rejects_incomplete_tables(stub_env, tmp_path):
    (tmp_path / "canned.json").write_text(json.dumps({"nodes": []}))
    with pytest.raises(ValueError):
        ncg.export_odb_circuit_graph(
            "fake.odb", out_dir=stub_env / "work3", source_root=stub_env,
        )


def test_run_odb_extraction_failure_raises(stub_env, monkeypatch):
    monkeypatch.setenv(ncg._ODB_DRIVER_ENV, "python3 -c \"import sys; sys.exit(3)\"")
    with pytest.raises(RuntimeError):
        ncg.run_odb_extraction("fake.odb", out_dir=stub_env / "work4", source_root=stub_env)
