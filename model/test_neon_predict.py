"""Unit tests for tools/neon_predict.py (Phase D3 ML PPA surrogates + RTL slack annotation)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_predict as npred  # noqa: E402  (path hack above)


# ---------------------------------------------------------------------------
# Pure-Python model backends
# ---------------------------------------------------------------------------

def _lin_data(n=24, slope=2.5, intercept=-1.0, seed=7):
    import random
    rng = random.Random(seed)
    X = [[float(i), float(i) / 10.0] for i in range(n)]
    y = [slope * x[0] + intercept + rng.uniform(-0.2, 0.2) for x in X]
    return X, y


def test_pure_python_gbm_fits_monotone_data():
    X, y = _lin_data(n=24)
    m = npred.PurePythonGBMRegressor(n_estimators=300, learning_rate=0.1, max_depth=3)
    m.fit(X, y)
    preds = m.predict(X)
    mae = sum(abs(p - a) for p, a in zip(preds, y)) / len(y)
    assert mae < 1.5
    assert len(preds) == len(y)


def test_pure_python_gbm_generalizes_in_range():
    # Trees do not extrapolate; honest check is held-out in-range generalization.
    # Split spans the range on both sides so tree quantization errors average out.
    X, y = _lin_data(n=24)
    X_tr = [x for i, x in enumerate(X) if i % 2 == 0]   # even indexed (spans 0..22)
    y_tr = [v for i, v in enumerate(y) if i % 2 == 0]
    X_te = [x for i, x in enumerate(X) if i % 2 == 1]   # odd indexed (spans 1..23)
    y_te = [v for i, v in enumerate(y) if i % 2 == 1]
    m = npred.PurePythonGBMRegressor(n_estimators=300, learning_rate=0.1, max_depth=3)
    m.fit(X_tr, y_tr)
    te_mae = sum(abs(m.predict_one(x) - t) for x, t in zip(X_te, y_te)) / len(y_te)
    tr_mae = sum(abs(m.predict_one(x) - t) for x, t in zip(X_tr, y_tr)) / len(y_tr)
    # Leaf means interpolate between neighbors: expect ~half the train span step
    # everywhere, so test MAE should be inside a generous but meaningful bound.
    assert te_mae < 4.0   # not wildly wrong
    assert te_mae <= max(1.5, tr_mae * 3)  # not materially worse than fit


def test_ridge_regressor_closed_form():
    X, y = _lin_data(n=20, slope=3.0, intercept=0.5)
    m = npred.RidgeEnsembleRegressor(alpha=0.1)
    m.fit(X, y)
    preds = m.predict(X)
    mae = sum(abs(p - a) for p, a in zip(preds, y)) / len(y)
    assert mae < 0.5
    # effective slope on x[0] (feature 1 is x[0]/10, exactly collinear: combined)
    assert abs(m.weights[0] + m.weights[1] / 10.0 - 3.0) < 0.5


def test_ridge_extrapolates_line():
    X, y = _lin_data(n=20, slope=3.0, intercept=0.5)
    m = npred.RidgeEnsembleRegressor(alpha=1e-6)
    m.fit(X, y)
    for i in (25, 29):
        x = [float(i), float(i) / 10.0]
        assert abs(m.predict_one(x) - (3.0 * i + 0.5)) < 1.5


# ---------------------------------------------------------------------------
# Honest cross-validation
# ---------------------------------------------------------------------------

def test_leave_one_out_cv_is_honest():
    X, y = _lin_data(n=12)
    cv = npred.leave_one_out_cv(lambda: npred.RidgeEnsembleRegressor(alpha=0.1), X, y)
    assert cv["cv_scheme"] == "leave_one_out"
    assert cv["cv_mae"] >= 0.0
    assert cv["cv_r2"] <= 1.0
    assert len(cv["cv_predictions"]) == 12
    # LOO MAE must not be zero-precise on noisy data (would mean leakage)
    assert cv["cv_mae"] > 1e-9


def test_leave_one_out_r2_on_perfect_line():
    X = [[float(i)] for i in range(8)]
    y = [2.0 * x[0] for x in X]  # noiseless line
    cv = npred.leave_one_out_cv(lambda: npred.RidgeEnsembleRegressor(alpha=1e-6), X, y)
    assert cv["cv_r2"] > 0.9
    assert cv["cv_mae"] < 0.5


# ---------------------------------------------------------------------------
# METRICS2.1 harvesting (synthetic but realistic structure)
# ---------------------------------------------------------------------------

def _fake_metrics_design(tmp_path: Path, design: str, run: str, n_inst: int, wns: float):
    d = tmp_path / "asic" / design / "runs" / run / "final"
    d.mkdir(parents=True, exist_ok=True)
    metrics = {
        "design__instance__count": n_inst,
        "design__instance__area": float(n_inst) * 10.5,
        "design__die__area": float(n_inst) * 25.0,
        "design__core__area": float(n_inst) * 22.0,
        "design__instance__utilization": 0.42,
        "design__io": 32,
        "global_route__wirelength": float(n_inst) * 4.3,
        "global_route__vias": n_inst * 7,
        "route__wirelength": float(n_inst) * 4.8,
        "power__total": 0.006 * n_inst / 100.0,
        "timing__setup__ws__corner:nom_tt_025C_5v00": 3.66,
        "timing__setup__wns__corner:nom_tt_025C_5v00": wns,
        "timing__setup__wns__corner:nom_ss_125C_4v50": wns - 1.0,
        "design__max_slew_violation__count__corner:nom_ss_125C_4v50": 2,
        "ir__drop__worst": 0.032,
        "ir__voltage__worst": 1.8,
    }
    (d / "metrics.json").write_text(json.dumps(metrics))


def test_harvest_metrics_extracts_real_targets(tmp_path):
    _fake_metrics_design(tmp_path, "alpha", "run1", 100, -1.5)
    _fake_metrics_design(tmp_path, "beta", "run2", 250, 0.4)
    recs = npred.harvest_metrics(tmp_path)
    assert len(recs) == 2
    by = {(r["design"], r["run"]): r for r in recs}
    a = by[("alpha", "run1")]
    # worst corner across __corner: keys (min-across-corners semantics)
    assert a["targets"]["wns_ns"] == -2.5
    assert a["targets"]["area_um2"] == pytest.approx(1050.0)
    assert a["targets"]["congestion_risk"] is not None
    assert 0.0 <= a["targets"]["slew_risk"] <= 1.0
    assert 0.0 <= a["targets"]["ir_drop_risk"] <= 1.0
    assert a["targets"]["ir_drop_risk"] == pytest.approx(0.032 / 1.8, rel=1e-3)


def test_harvest_metrics_skips_records_without_wns(tmp_path):
    _fake_metrics_design(tmp_path, "gamma", "run1", 100, -1.0)
    bad = tmp_path / "asic" / "delta" / "runs" / "r" / "final"
    bad.mkdir(parents=True)
    (bad / "metrics.json").write_text(json.dumps({"design__instance__count": 5}))
    recs = npred.harvest_metrics(tmp_path)
    assert len(recs) == 1 and recs[0]["design"] == "gamma"


# ---------------------------------------------------------------------------
# End-to-end training on harvested metrics (Rule of Iron stamps)
# ---------------------------------------------------------------------------

def test_train_ppa_surrogates_rule_of_iron(tmp_path):
    for i in range(6):
        _fake_metrics_design(tmp_path, f"d{i}", "r", 80 + 40 * i, -2.0 + 0.7 * i)
    out_dir = tmp_path / "models"
    report = npred.train_ppa_surrogates(
        tmp_path,
        targets=("wns_ns", "congestion_risk", "area_um2", "slew_risk", "ir_drop_risk"),
        model_out_dir=out_dir,
    )
    assert report["measurement_kind"] == "ml_surrogate"
    assert report["dataset"]["n_records"] == 6
    for t in ("wns_ns", "area_um2", "slew_risk"):
        info = report["targets"][t]
        assert info["measurement_kind"] == "ml_surrogate"
        assert info["model_kind"] in ("pure_python_gbm", "sklearn_gbdt", "lightgbm_gbdt")
        assert info["training_samples"] == 6
        assert info["cv_mae"] >= 0.0
        assert info["cv_r2"] <= 1.0 + 1e-9  # float hygiene; honest # better-than-baseline
        ck = json.loads((out_dir / f"{t}_surrogate.json").read_text())
        assert ck["measurement_kind"] == "ml_surrogate"
        assert ck["cv_scheme"] == "leave_one_out"
        assert ck["training_samples"] == 6
    # congestion_risk is only defined when via stats exist (they do in the fixture)
    assert "congestion_risk" in report["targets"]


def test_train_rejects_empty_repo(tmp_path):
    with pytest.raises(RuntimeError):
        npred.train_ppa_surrogates(tmp_path / "nowhere", targets=("wns_ns",))


def test_predict_ppa_declares_surrogate(tmp_path):
    for i in range(6):
        _fake_metrics_design(tmp_path, f"p{i}", "r", 80 + 40 * i, -2.0 + 0.7 * i)
    out_dir = tmp_path / "models"
    npred.train_ppa_surrogates(tmp_path, targets=("wns_ns", "area_um2"), model_out_dir=out_dir)
    pred = npred.predict_ppa(out_dir, {"num_instances": 200, "die_area_um2": 5000.0})
    assert pred["measurement_kind"] == "ml_surrogate"
    assert set(pred["models_used"]) >= {"wns_ns", "area_um2"}
    for t, info in pred["models_used"].items():
        if "error" in info:
            continue
        assert info["measurement_kind"] == "ml_surrogate"
        assert info["training_samples"] == 6
        assert info["cv_mae"] is not None and info["cv_r2"] is not None
    assert pred["training_samples"] == 6


# ---------------------------------------------------------------------------
# MasterRTL-style RTL slack annotation
# ---------------------------------------------------------------------------

_YOSYS_JSON_SRC = {
    "modules": {
        "top": {
            "cells": {
                "g0": {"type": "$_AND_", "src": "rtl/top.sv:10",
                       "port_directions": {"A": "input", "B": "input", "Y": "output"},
                       "connections": {"A": [1], "B": [2], "Y": [3]}},
                "g1": {"type": "$_AND_", "src": "rtl/top.sv:10|rtl/top.sv:11",
                       "port_directions": {"A": "input", "B": "input", "Y": "output"},
                       "connections": {"A": [3], "B": [4], "Y": [5]}},
                "g2": {"type": "$_NAND_", "src": "rtl/top.sv:25",
                       "port_directions": {"A": "input", "B": "input", "Y": "output"},
                       "connections": {"A": [5], "B": [6], "Y": [7]}},
                "dff": {"type": "$_DFF_P_", "src": "rtl/top.sv:40",
                        "port_directions": {"D": "input", "C": "input", "Q": "output"},
                        "connections": {"D": [7], "C": [0], "Q": [8]}},
            }
        }
    }
}


def test_extract_src_locations():
    locs = npred._extract_src_locations(_YOSYS_JSON_SRC)
    files_lines = {(f, ln) for f, ln, _c in locs}
    assert ("rtl/top.sv", 10) in files_lines
    assert ("rtl/top.sv", 11) in files_lines
    assert ("rtl/top.sv", 40) in files_lines


def test_compute_path_criticality_depth_weighted():
    crit = npred.compute_path_criticality(_YOSYS_JSON_SRC, top_module="top")
    # g0 depth 1 (line 10), g1 depth 2 (lines 10 + 11), g2 depth 3 (line 25)
    assert ("rtl/top.sv", 25) in crit
    assert ("rtl/top.sv", 11) in crit
    # Depth-weighted: deeper-critical cell (g2, depth 3) dominates line 25
    assert crit[("rtl/top.sv", 25)] == pytest.approx(3.0)
    # line 10 accumulates g0 (depth1) + g1 (depth2) => 3.0; line 11 gets g1 => 2.0
    assert crit[("rtl/top.sv", 10)] == pytest.approx(3.0)
    assert crit[("rtl/top.sv", 11)] == pytest.approx(2.0)
    # sequential-attributed line (dff, depth 1)
    assert crit[("rtl/top.sv", 40)] == pytest.approx(1.0)


def test_compute_path_criticality_skips_logic_library_files():
    """Yosys chains `design.sv:line|techmap.v:line` (origin + library impl).

    Real Yosys 0.71 emits `src` under `attributes`, with location format
    `line.col-line.col`; the library chunk (techmap.v) must be ignored, and
    every design chunk credited — regression for two real parse bugs."""
    lib = "/opt/oss-cad-suite/share/yosys/techmap.v"
    j = {
        "modules": {
            "vec_add_fp32": {
                "cells": {
                    "bitop": {
                        "type": "$xor",
                        "attributes": {"src": f"rtl/norm/vec_add_fp32.sv:82.19-82.53|{lib}:296.13-296.25"},
                        "port_directions": {"A": "input", "B": "input", "Y": "output"},
                        "connections": {"A": [1], "B": [2], "Y": [3]},
                    },
                    "and1": {
                        "type": "$and",
                        "attributes": {"src": "rtl/norm/vec_add_fp32.sv:101.5-101.12|rtl/norm/vec_add_fp32.sv:101.14-101.20"},
                        "port_directions": {"A": "input", "B": "input", "Y": "output"},
                        "connections": {"A": [3], "B": [4], "Y": [5]},
                    },
                }
            }
        }
    }
    crit = npred.compute_path_criticality(j, top_module="vec_add_fp32")
    assert ("rtl/norm/vec_add_fp32.sv", 82) in crit
    assert ("rtl/norm/vec_add_fp32.sv", 101) in crit
    assert all("techmap" not in f for f, _l in crit), "logic-library line must not rank as RTL"
    # both design chunks of the compound src get credit (and1 depth=2, 2 chunks: 4.0)
    assert crit[("rtl/norm/vec_add_fp32.sv", 101)] == pytest.approx(4.0)
    locs = npred._extract_src_locations(j)
    assert ("rtl/norm/vec_add_fp32.sv", 82) in {(f, l) for f, l, _c in locs}
    assert ("rtl/norm/vec_add_fp32.sv", 101) in {(f, l) for f, l, _c in locs}


def test_annotate_rtl_slack_with_pickled_map(tmp_path):
    rtl = tmp_path / "top.sv"
    rtl.write_text("\n".join(f"line {i}" for i in range(1, 60)))
    src_map = [("top.sv", 10, "g0"), ("top.sv", 10, "g1"), ("top.sv", 25, "g2"),
               ("top.sv", 40, "dff")]
    out = npred.annotate_rtl_slack(
        rtl, top="top", pickled_src_map=src_map, max_hotspots=3)
    assert out["measurement_kind"] == "pre_route_estimate"
    assert out["post_route_extracted"] is False
    assert out["hotspots"], "must produce ranked hotspots"
    assert all("file" in h and "line" in h and "criticality" in h for h in out["hotspots"])
    # ranked: sorted criticality descending
    crits = [h["criticality"] for h in out["hotspots"]]
    assert crits == sorted(crits, reverse=True)
    assert len(out["hotspots"]) <= 3


def test_annotate_rtl_slack_with_yosys_json(tmp_path):
    rtl = tmp_path / "top.sv"
    rtl.write_text("module top; endmodule\n")
    out = npred.annotate_rtl_slack(rtl, top="top", yosys_json=_YOSYS_JSON_SRC)
    assert out["measurement_kind"] == "pre_route_estimate"
    assert out["source"] == "yosys_src_attributes"
    lines = {h["line"] for h in out["hotspots"]}
    assert 25 in lines and 40 in lines


def test_annotate_rtl_slack_empty_src(tmp_path):
    rtl = tmp_path / "bare.sv"
    rtl.write_text("module bare; endmodule\n")
    out = npred.annotate_rtl_slack(
        rtl, top="bare", yosys_json={"modules": {"bare": {"cells": {}}}})
    assert out["measurement_kind"] == "pre_route_estimate"
    assert out["hotspots"] == []
    assert out["cv_mae"] is None and out["training_samples"] == 0
