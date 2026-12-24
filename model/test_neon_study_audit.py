"""Evidence gates for saved and live physical design trials."""
import json
import pytest

from tools import neon_autotune as na


def metrics():
    return dict(route__drc_errors=0, magic__drc_error__count=0, klayout__drc_error__count=0,
                timing__hold__tns=0, timing__hold__wns=0, timing__hold_vio__count=0,
                design__max_slew_violation__count=0, timing__setup__wns=0,
                power__total=0.002, design__die__area=123)


def config():
    return dict(CLOCK_PERIOD=10, DESIGN_NAME="demo", PDK="sky130A",
                STD_CELL_LIBRARY="sky130_fd_sc_hd")


@pytest.mark.parametrize("key,value", [
    ("timing__hold__tns", -0.000001),
    ("timing__hold__ws__corner:ff", -0.1),
    ("design__max_slew_violation__count__corner:ss", 2),
    ("timing__hold_vio__count", False),
    ("power__total", 0),
    ("design__die__area", float("inf")),
    ("klayout__drc_error__count", 1),
])
def test_constraints_before_rounding(key, value):
    assert key in na.evidence_issues({**metrics(), key: value}, config(), 0)


def test_failed_driver_and_missing_deck():
    m = metrics()
    assert not na.evidence_issues(m, config(), 0)
    assert "driver_exit" in na.evidence_issues(m, config(), 2)
    del m["klayout__drc_error__count"]
    assert na.evidence_issues(m, config(), 0)
    assert not na.evidence_issues(m, dict(config(), RUN_KLAYOUT_DRC=False), 0)


def test_hold_must_be_clean():
    assert not na.constraints_hold(dict(hold_tns_ns=-0.01, hold_vio_count=0,
                                        drc_errors=0, max_slew_violation_count=0))


def test_replay_separates_designs_and_excludes_stale_metrics(tmp_path):
    records = []
    for number, top, area in [(1, "a", 1), (2, "a", 2), (3, "b", 3), (4, "a", 4)]:
        directory = tmp_path / "trials" / f"trial_{number:03d}" / "final"
        directory.mkdir(parents=True)
        m = dict(metrics(), design__die__area=area)
        (directory / "metrics.json").write_text(json.dumps(m))
        cfg = dict(config(), DESIGN_NAME=top)
        pred = na._real_summary_to_pred(na.summarize_run(dict(metrics=m, config=cfg)))
        pred["driver_exit"] = 0
        if number == 4:
            pred["power_mw"] = 10
        records.append(dict(trial_id=number, prediction=pred, config=cfg, status="measured",
                            measurement_kind=na.POST_ROUTE))
    state = tmp_path / "autotune-state.jsonl"
    state.write_text("\n".join(map(json.dumps, records)))
    audit = na.audit_studies([tmp_path])
    assert [r["trial_ids"] for r in audit["fronts"]] == [[1], [3]]
    assert not audit["trials"][-1]["eligible"]
    state.write_text("\n".join(map(json.dumps, records + records[:1])))
    with pytest.raises(ValueError, match="ambiguous"):
        na.audit_studies([tmp_path])

