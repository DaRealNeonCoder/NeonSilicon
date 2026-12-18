"""Phase D2: closed-loop PPA optimizer (neon_autotune) + NSGA-II core tests.

Exercises the pure-Python NSGA-II operators, the deterministic rule-based
diagnosis over real METRICS2.1 telemetry, early-pruning rules, the bounded
budget + checkpoint/resume mechanics, and the neon_overnight v2 Phase D2
hooks. Live-run tests need WSL + real runs and are marked SKIPif on absence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import neon_abo as abo  # noqa: E402
import neon_autotune as na  # noqa: E402
import neon_overnight as no  # noqa: E402


# ---------------------------------------------------------------------------
# locators for real METRICS2.1 runs (skipped when absent)
# ---------------------------------------------------------------------------

def _find_run(rel: str) -> Path | None:
    p = ROOT / rel
    return p if (p / "final" / "metrics.json").exists() else None


VEC_RUN = _find_run("asic/vec_add_fp32/runs/dbg_cts")
RMS_RUN = _find_run("asic/rmsnorm_lut/runs/v1_sky130")
SDRAM_RUN = _find_run("asic/sdram_ctrl/runs/RUN_2026-12-10_17-07-29")
E2M1_RUN = _find_run("asic/e2m1_mul/runs/latest")

REAL_RUNS = [p for p in (VEC_RUN, RMS_RUN, SDRAM_RUN, E2M1_RUN) if p is not None]


# ---------------------------------------------------------------------------
# pure-Python NSGA-II core
# ---------------------------------------------------------------------------

def test_non_dominated_sort_and_pareto_front():
    objs = [[5, 5], [4, 6], [6, 4], [3, 3], [7, 2]]
    fronts = abo.non_dominated_sort(objs)
    # only (3,3) is dominated -- by (5,5), (4,6), (6,4) and (7,2)
    assert sorted(fronts[0]) == sorted([0, 1, 2, 4])
    assert fronts[1] == [3]
    front = abo.pareto_front(objs)
    assert set(front) == {0, 1, 2, 4}
    for i in front:
        for j, oj in enumerate(objs):
            if i != j:
                assert not abo.dominates(oj, objs[i])


def test_crowding_distance_boundaries_infinite():
    objs = [[0, 1], [1, 0.5], [2, 0]]
    d = abo.crowding_distance(objs, [0, 1, 2])
    assert d[0] == float("inf") and d[2] == float("inf")
    assert d[1] < float("inf")


def test_hypervolume_2d_exact_value():
    # front {(0.5,0.6),(0.4,0.8)} over ref (0,0) = 0.5*0.6 + 0.4*0.2 = 0.38
    assert abo.hypervolume_2d([[0.5, 0.6], [0.4, 0.8]], ref=[0.0, 0.0]) == pytest.approx(0.38)
    assert abo.hypervolume_indicator([[0.5, 0.6], [0.4, 0.8]], ref=[0.0, 0.0]) == pytest.approx(0.38)
    # dominated points don't inflate the volume
    assert abo.hypervolume_2d([[0.5, 0.6], [0.1, 0.1]], ref=[0.0, 0.0]) == pytest.approx(0.3)


def test_nsga2_searcher_converges_on_toy_problem():
    bounds = [(0.0, 1.0)]

    def evaluate(x):
        return [x[0], -((x[0] - 0.5) ** 2)], {"x": x}

    searcher = abo.NSGA2Searcher(1, bounds, seed=7, pop_size=8)
    pool = searcher.run(evaluate, budget=20)
    assert len(pool) == 20
    objs = [p[1] for p in pool]
    best = max(o[0] for o in objs)
    assert best > 0.6  # exploration found high-x region


# ---------------------------------------------------------------------------
# measurement provenance (RULE OF IRON)
# ---------------------------------------------------------------------------

def test_measurement_kind_tags_every_diagnose_output():
    for run_dir in REAL_RUNS:
        run = abo.load_run(run_dir)
        assert run is not None
        summary = abo.summarize_run(run)
        assert summary["measurement_kind"] == "post_route_extracted"
        diag = abo.diagnose(run)
        assert diag["measurement_kind"] == "post_route_extracted"
        out = na.analyze_runs([run_dir])
        assert out["measurement_kind"] == "post_route_extracted"
        for entry in out["runs"]:
            assert entry["measurement_kind"] == "post_route_extracted"


def test_lookahead_is_always_analytical_proxy():
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    run = abo.load_run(REAL_RUNS[0])
    summary = abo.summarize_run(run)
    lookahead = na.Lookahead(summary, run["config"])
    pred = lookahead({"FP_CORE_UTIL": 60.0})
    assert pred["measurement_kind"] == "analytical_proxy"
    assert {k for k in ("fmax_ghz", "die_area_um2", "power_mw")} <= set(pred)


# ---------------------------------------------------------------------------
# rule-based diagnosis maps real telemetry to concrete knobs
# ---------------------------------------------------------------------------

def test_diagnose_maps_real_evidence_to_librelane_knobs():
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    allowed = set(abo.KNOB_SPACE) | {"PL_ROUTABILITY_DRIVEN", "PL_TIMING_DRIVEN"}
    for run_dir in REAL_RUNS:
        run = abo.load_run(run_dir)
        diag = abo.diagnose(run)
        assert diag["require"] == ["0-DRC", "0-hold", "0-slew"]
        for p in diag["proposals"]:
            assert p["knob"] in allowed
            assert p["why"]  # rationale always present
            assert p["priority"] in (1, 2, 3)
        for p in diag["proposals"]:
            spec = abo.KNOB_SPACE.get(p["knob"])
            if isinstance(spec, tuple) and isinstance(p["new"], (int, float)):
                lo, hi, _ = spec
                assert lo <= p["new"] <= hi, f"{p['knob']} value {p['new']} out of range"


@pytest.mark.skipif(RMS_RUN is None, reason="rmsnorm_lut run missing")
def test_rmsnorm_setup_path_diagnosis():
    run = abo.load_run(RMS_RUN)
    diag = abo.diagnose(run)
    knobs = {p["knob"]: p for p in diag["proposals"]}
    assert "setup_paths" in diag["risks"]
    assert "GRT_RESIZER_SETUP_SLACK_MARGIN" in knobs
    assert knobs["GRT_RESIZER_SETUP_SLACK_MARGIN"]["new"] > (run["config"].get("GRT_RESIZER_SETUP_SLACK_MARGIN") or 0)
    assert na.lead_recipe(diag) == "rec_timing_incline"


# ---------------------------------------------------------------------------
# early-pruning rules
# ---------------------------------------------------------------------------

def _fake_summary(**over):
    base = {
        "hold_tns_ns": 0.0, "setup_wns_ns": 0.0, "drc_errors": 0,
        "max_slew_violation_count": 0, "hold_vio_count": 0,
    }
    base.update(over)
    return base


def test_prune_rules_field_names_and_thresholds():
    clean = _fake_summary()
    rules = na.build_prune_rules(clean)
    names = {r["name"] for r in rules}
    assert {"hold_regression_check", "setup_regression_check",
            "break_zero_drc_check", "break_zero_slew_check"} <= names
    view = na._prune_view({"predicted_setup_wns_ns": -3.0}, clean)
    hit = na._first_prune(rules, view)
    assert hit and hit["rule"] == "setup_regression_check"
    # clean candidate never prunes
    assert na._first_prune(rules, na._prune_view({}, clean)) is None


def test_prune_rules_use_neon_autotune_surface():
    # aggressive mode prepends the any-DRC rule
    base = _fake_summary()
    rules = na.build_prune_rules(base)
    assert {r["name"] for r in rules} == {
        "hold_regression_check", "setup_regression_check",
        "break_zero_drc_check", "break_zero_slew_check"}
    aggressive = na.build_prune_rules(base, aggressive=True)
    assert aggressive[0]["name"] == "any_drc_check"
    view = na._prune_view({"predicted_drc": 5}, _fake_summary(drc_errors=0))
    hit = na._first_prune(rules, view)
    assert hit and hit["rule"] == "break_zero_drc_check"


# ---------------------------------------------------------------------------
# bounded budget + checkpoint/resume (neon_abo mechanics)
# ---------------------------------------------------------------------------

def test_budget_exhaustion_reasons():
    budget = abo.Budget(wall_seconds=1e18, max_trials=2)
    assert budget.exhausted(0) is None
    assert budget.exhausted(2) == "max_trials_reached"
    tiny = abo.Budget(wall_seconds=0.0, max_trials=100)
    assert tiny.exhausted(0) == "time_budget_exhausted"


def test_jsonl_checkpoint_roundtrip(tmp_path):
    state_path = tmp_path / "state.jsonl"
    abo.record_trial(state_path, {"trial_id": 1, "seed": 5, "status": "ok"})
    abo.record_trial(state_path, {"trial_id": 2, "seed": 6, "status": "pruned"})
    state = abo.load_state(state_path)
    assert [r["seed"] for r in state] == [5, 6]
    assert all(r["trial_id"] == i + 1 for i, r in enumerate(state))


# ---------------------------------------------------------------------------
# neon_overnight v2: resume + pruning + autotune wiring
# ---------------------------------------------------------------------------

def test_overnight_resume_skips_done_seeds(tmp_path):
    calls = []

    def evaluator(seed):
        calls.append(seed)
        return {"seed": seed}, float(seed), {"tps": float(seed)}

    archive = tmp_path / "run"
    ckpt = tmp_path / "ck.jsonl"
    m1 = no.run_bounded_search("t", [1, 2, 3], evaluator, archive / "a1", top_k=2,
                               checkpoint_jsonl=ckpt, measurement_kind="analytical_proxy")
    assert [r.seed for r in m1.finalists] == [3, 2]
    assert calls == [1, 2, 3]
    calls.clear()
    m2 = no.run_bounded_search("t", [1, 2, 3, 4], evaluator, archive / "a2",
                               checkpoint_jsonl=ckpt, top_k=4)
    assert calls == [4]  # 1,2,3 skipped from checkpoint
    assert m2.resumed_trials == 3
    assert [r.seed for r in m2.finalists] == [4, 3, 2, 1]


def test_overnight_prunes_go_to_prunes_dir(tmp_path):
    def evaluator(seed):
        return {"seed": seed}, 1.0, {}

    manifest = no.run_bounded_search(
        "t", [1, 2, 3, 4], evaluator, tmp_path / "run",
        prune_if=lambda s: "skip" if s % 2 == 0 else None,
        measurement_kind="analytical_proxy",
    )
    assert manifest.pruned_trials == 2
    assert manifest.completed_trials == 2
    assert len(list((tmp_path / "run" / "prunes").glob("*.json"))) == 2
    assert len(list((tmp_path / "run" / "results").glob("*.json"))) == 2


def test_overnight_measurement_kind_validation(tmp_path):
    with pytest.raises(ValueError):
        no.run_bounded_search("t", [1], lambda s: ({}, 1.0, {}), tmp_path / "r",
                              measurement_kind="fictional")


def test_overnight_autotune_evaluator_uses_real_telemetry(tmp_path):
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    evaluator = no.build_autotune_evaluator(REAL_RUNS[0])
    cfg, score, metrics = evaluator(87)
    assert score > 0
    assert metrics["fmax_ghz"] > 0 and metrics["die_area_um2"] > 0
    assert "knobs" in cfg


# ---------------------------------------------------------------------------
# CLI surface: optimize + report + diagnose
# ---------------------------------------------------------------------------

def test_optimize_cli_replay_smoke(tmp_path, monkeypatch):
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    out = tmp_path / "autotune"
    code = na.main([
        "optimize", "--run", str(REAL_RUNS[0]), "--mode", "replay",
        "--trials", "3", "--budget-s", "30", "--output", str(out),
    ])
    assert code == 0
    report = json.loads((out / "optimize-report.json").read_text())
    assert report["measurement_kind"] == "analytical_proxy"
    assert report["hard_constraints"] == ["0-DRC", "0-hold", "0-slew"]
    assert report["trials_completed"] >= 2
    state = [json.loads(l) for l in (out / "autotune-state.jsonl").read_text().splitlines()]
    assert len(state) == report["trials_completed"]
    assert state[0]["proposal_source"] == "rule_based_diagnosis"
    assert any(r["proposal_source"] == "nsga2" for r in state)


def test_hypervolume_3d_exact_value():
    objectives = [[3, 2, 2], [2, 3, 2]]
    assert abo.hypervolume_indicator(objectives, ref=[1, 1, 1]) == pytest.approx(3.0)


def test_optimize_librelane_requires_driver():
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    with pytest.raises(ValueError, match="driver"):
        na.run_optimize(REAL_RUNS[0], mode="librelane")


@pytest.mark.parametrize("live_drc", [None, 0, 1])
def test_optimize_librelane_uses_live_evidence(tmp_path, monkeypatch, live_drc):
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    measured = na.summarize_run(na.load_run(REAL_RUNS[0]))
    measured.update(
        drc_errors=live_drc,
        hold_tns_ns=0,
        hold_vio_count=0,
        setup_wns_ns=0,
        max_slew_violation_count=0,
    )

    def driver(_cmd, _cfg, trial_dir, timeout_s):
        assert 0 < timeout_s <= 30
        if live_drc is None:
            return None
        return {"summary": measured, "run_dir": str(trial_dir), "driver_exit": 0}

    monkeypatch.setattr(na, "_evaluate_live_run", driver)
    report = na.run_optimize(
        REAL_RUNS[0], mode="librelane", driver="unused",
        trials=1, budget_s=30, out_dir=tmp_path,
    )
    rec = json.loads((tmp_path / "autotune-state.jsonl").read_text())
    assert report["measured_trials"] == int(live_drc is not None)
    assert report["measurement_kind"] == ("missing" if live_drc is None else "post_route_extracted")
    assert rec["measurement_kind"] == report["measurement_kind"]
    assert rec["prediction"]["measurement_kind"] == ("analytical_proxy" if live_drc is None else "post_route_extracted")
    assert rec["feasible_constraints"] == (live_drc == 0)
    assert bool(report["pareto"]) == (live_drc == 0)


def test_report_cli_tags_post_route(tmp_path):
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    code = na.main(["report", "--dir", str(REAL_RUNS[0]), "--name", "t",
                    "--output", str(tmp_path / "report.json")])
    assert code == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["measurement_kind"] == "post_route_extracted"
    assert report["recipe_label"].startswith("rec_")


def test_diagnose_cli_aggregates_real_runs(tmp_path):
    if not REAL_RUNS:
        pytest.skip("no real runs available")
    out = tmp_path / "diag.json"
    code = na.main(["diagnose", *[str(p) for p in REAL_RUNS], "--output", str(out)])
    assert code == 0
    report = json.loads(out.read_text())
    assert len(report["runs"]) == len(REAL_RUNS)
    assert report["proposed_improvements"]["runs_analyzed"] == len(REAL_RUNS)
    assert report["proposed_improvements"]["knob_impacts"]
    for impact in report["proposed_improvements"]["knob_impacts"]:
        assert impact["knob"] in abo.KNOB_SPACE
        assert impact["occurrences"] >= 1


# ---------------------------------------------------------------------------
# LLM plugin hook
# ---------------------------------------------------------------------------

def test_llm_plugin_hook_is_optional_and_failure_tolerant():
    assert na.llm_proposals({}, {"risks": []}) == []  # no plugin installed

    def broken(seed_config, diagnosis):
        raise RuntimeError("model offline")

    na.install_plugin(broken)
    try:
        assert na.llm_proposals({}, {"risks": []}) == []
    finally:
        na.install_plugin(lambda s, d: [{"FP_CORE_UTIL": 55}] if d.get("risks") else [])
    # working plugin contributes
    out = na.llm_proposals({}, {"risks": ["setup_paths"]})
    assert out == [{"FP_CORE_UTIL": 55}]
    na.LLM_PLUGIN = None  # reset global
def test_live_fmax_uses_ghz():
    summary = {
        "clock_period_ns": 10.0,
        "setup_wns_ns": -0.827,
        "die_area_um2": 100.0,
        "power_mw": 1.0,
        "hold_tns_ns": 0.0,
        "drc_errors": 0,
        "max_slew_violation_count": 0,
    }
    assert na._real_summary_to_pred(summary)["fmax_ghz"] == pytest.approx(0.0924)
