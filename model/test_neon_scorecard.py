"""Phase D5 scorecard contract tests (pytest).

Covers: harvesting from real repo artefacts, Rule-of-Iron citation/honesty
enforcement, stale-data detection via the re-extraction engines, --verify exit
codes, and deterministic Markdown rendering.

Run (inside WSL + source env.sh):
    python3 -m pytest model/test_neon_scorecard.py -v
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
TOOL = REPO_ROOT / "tools" / "neon_scorecard.py"

_spec = importlib.util.spec_from_file_location("neon_scorecard", TOOL)
ns = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(ns)


# ---------------------------------------------------------------------------
# Session fixture: one real harvest of the actual repo
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def snapshot():
    return ns.harvest(REPO_ROOT)


@pytest.fixture(scope="session")
def rows_by_id(snapshot):
    return {r["row_id"]: r for r in snapshot["rows"]}


# ---------------------------------------------------------------------------
# Vocabulary / schema
# ---------------------------------------------------------------------------
def test_schema_constants_exportable():
    assert ns.SCHEMA_NAME.startswith("NEONSILICON_")
    assert ns.SCHEMA_VERSION
    assert "missing" in ns.MEASUREMENT_KINDS
    assert "published_literature" in ns.REFERENCE_KINDS
    assert "unavailable_no_commercial_license" in ns.REFERENCE_KINDS
    assert "neonsilicon_measured" in ns.REFERENCE_KINDS


def test_every_row_carries_measurement_and_reference_kind(snapshot):
    for row in snapshot["rows"]:
        assert row["measurement_kind"] in ns.MEASUREMENT_KINDS, row["row_id"]
        assert row["reference_kind"] in ns.REFERENCE_KINDS, row["row_id"]
        assert row["section"] in ns.SECTIONS, row["row_id"]


def test_every_row_has_reproduce_command(snapshot):
    for row in snapshot["rows"]:
        assert row["reproduce_command"].strip(), row["row_id"]


# ---------------------------------------------------------------------------
# Harvesting: real repo artefacts
# ---------------------------------------------------------------------------
def test_harvest_finds_real_physical_runs(rows_by_id):
    # The two benchmark-tagged runs must exist as rows when local gitignored
    # asic/*/runs/ artefacts are present on disk.
    if "run:vec_add_fp32:vec_clean50b2" not in rows_by_id:
        pytest.skip("local gitignored asic/*/runs artifacts not present")
    vec = rows_by_id["run:vec_add_fp32:vec_clean50b2"]
    assert vec["evidence_path"] == "asic/vec_add_fp32/runs/vec_clean50b2/final/metrics.json"
    assert (REPO_ROOT / vec["evidence_path"]).is_file()
    sdram = rows_by_id["run:sdram_ctrl:RUN_2026-12-10_17-07-29"]
    assert sdram["evidence_path"] == "asic/sdram_ctrl/runs/RUN_2026-12-10_17-07-29/final/metrics.json"


def test_benchmark_fmax_matches_tagged_suite_values(rows_by_id):
    """Cross-check the exact selected run, including per-run clock overrides."""
    if not any(k.startswith("run:") for k in rows_by_id):
        pytest.skip("local gitignored asic/*/runs artifacts not present")
    suite = json.loads((REPO_ROOT / "docs/benchmark-suite.json").read_text(encoding="utf-8"))
    checked = set()
    for entry in suite["entries"]:
        if entry["status"] != "measured" or entry["pdk"] == "asap7":
            continue
        row = rows_by_id[f"run:{entry['design']}:{entry['run_tag']}"]
        assert row["evidence_path"] == entry["metrics_path"]
        assert row["pdk"] == entry["pdk"]
        assert row["values"]["fmax_mhz"]["value"] == pytest.approx(
            entry["ppa"]["fmax_mhz"], abs=0.0001
        )
        checked.add((entry["design"], entry["pdk"]))
    assert {("vec_add_fp32", "sky130A"), ("sdram_ctrl", "sky130A")} <= checked


def test_harvest_covers_pdk_span(rows_by_id):
    pdks = {r.get("pdk") for r in ns.harvest(REPO_ROOT)["rows"] if r.get("pdk")}
    assert "sky130A" in pdks
    assert "gf180mcuD" in pdks


def test_hierarchy_campaign_harvested(rows_by_id):
    if "hier:e2m1_mul_sky130:e2m1_mul_asic" not in rows_by_id:
        pytest.skip("local gitignored build/hier_pnr artifacts not present")
    leaf = rows_by_id["hier:e2m1_mul_sky130:e2m1_mul_asic"]
    assert leaf["values"]["lef_verified"]["value"] is True
    assert leaf["values"]["lib_verified"]["value"] is True
    parent = rows_by_id["hier:e2m1_mul_sky130:parent_readback"]
    assert parent["values"]["macro_count"]["value"] == 2


def test_flow_rows_harvest_c1_c4_artifacts(rows_by_id):
    expected = {
        "flow:c1_icg_vec_add_fp32": REPO_ROOT / "build/c1/icg_vec_add_fp32.json",
        "flow:c1_datapath_cs3": REPO_ROOT / "build/c1/dp_mx_dot_mac.json",
        "flow:c4_eco_e2m1_mul_asic": (
            REPO_ROOT / "build/roadmap_part2_c4/eco/e2m1_mul_asic.eco.json"
            if (REPO_ROOT / "build/roadmap_part2_c4/eco/e2m1_mul_asic.eco.json").is_file()
            else REPO_ROOT / "build/eco/e2m1_mul_all/e2m1_mul_asic.eco.json"
        ),
        "flow:c3_wiremask_16m": REPO_ROOT / "build/floorplan/benchmark_report.json",
        "flow:b3_vcd_power_mxdot": REPO_ROOT / "build/power_signoff/mxdot_opensta_vcd_power.json",
        "flow:b4_coverage_verilator": REPO_ROOT / "build/coverage/coverage_summary.json",
    }
    if not any(p.is_file() for p in expected.values()):
        pytest.skip("local gitignored build/ flow artifacts not present")
    for rid, path in expected.items():
        if path.is_file():
            assert rid in rows_by_id, rid


# ---------------------------------------------------------------------------
# Rule of Iron: citation & honesty enforcement
# ---------------------------------------------------------------------------
def test_harvest_passes_honesty_validation(snapshot):
    assert ns.validate_snapshot(snapshot) == []


def test_published_literature_rows_are_cited_and_numberless(snapshot):
    pub = [r for r in snapshot["rows"] if r["reference_kind"] == "published_literature"]
    assert pub, "registry must contain literature anchors"
    for row in pub:
        assert row["reference_citation"], row["row_id"]
        assert row["values"] == {}, f"{row['row_id']} must carry no numbers"


def test_unavailable_commercial_rows_are_empty(rows_by_id):
    absent = [r for r in rows_by_id.values()
              if r["reference_kind"] == "unavailable_no_commercial_license"]
    assert absent
    for row in absent:
        assert row["values"] == {}, f"{row['row_id']} must carry no numbers (Rule of Iron)"
        assert row.get("reference_citation") is None, row["row_id"]


def test_every_measured_value_declares_verify_engine(snapshot):
    for row in snapshot["rows"]:
        if row["reference_kind"] not in ("neonsilicon_measured",
                                         "measured_with_repo_baseline_tag"):
            continue
        for key, cell in row["values"].items():
            if cell["value"] is not None:
                assert (cell.get("verify") or {}).get("kind") in ns._CELL_VERIFIERS, \
                    f"{row['row_id']}.{key}"


def test_validator_rejects_fabricated_published_row(snapshot):
    bad = copy.deepcopy(snapshot)
    row = next(r for r in bad["rows"]
               if r["reference_kind"] == "published_literature")
    row["values"] = {"invented_commercial_qor": {"value": 42, "unit": None}}
    errors = ns.validate_snapshot(bad)
    assert any("must not carry values" in e for e in errors)


def test_validator_rejects_fabricated_unavailable_row(snapshot):
    bad = copy.deepcopy(snapshot)
    row = next(r for r in bad["rows"]
               if r["reference_kind"] == "unavailable_no_commercial_license")
    row["values"] = {"commercial_adp_pct": {"value": 7.5, "unit": "percent"}}
    errors = ns.validate_snapshot(bad)
    assert any("must not carry any values" in e for e in errors)


def test_validator_rejects_uncited_literature(snapshot):
    bad = copy.deepcopy(snapshot)
    row = next(r for r in bad["rows"]
               if r["reference_kind"] == "published_literature")
    row["reference_citation"] = None
    errors = ns.validate_snapshot(bad)
    assert any("reference_citation" in e for e in errors)


def test_validator_rejects_missing_verify_engine(snapshot):
    bad = copy.deepcopy(snapshot)
    row = next(r for r in bad["rows"]
               if r["reference_kind"] == "neonsilicon_measured" and r["values"])
    key = next(iter(row["values"]))
    row["values"][key]["verify"] = {"kind": "trust_me_i_swear"}
    errors = ns.validate_snapshot(bad)
    assert any(f"{row['row_id']}" in e and "verify kind" in e for e in errors)


def test_validator_rejects_unverifiable_measured_value(snapshot):
    bad = copy.deepcopy(snapshot)
    row = next(r for r in bad["rows"]
               if r["reference_kind"] == "neonsilicon_measured" and r["values"])
    key = next(iter(row["values"]))
    row["values"][key]["value"] = 12345.678  # fabricate a number
    errors = ns.verify_row_values(bad, REPO_ROOT)
    assert any(f"{row['row_id']}.{key}" in e for e in errors)


# ---------------------------------------------------------------------------
# Stale-data detection
# ---------------------------------------------------------------------------
def test_verify_row_values_clean_on_real_repo(snapshot):
    assert ns.verify_row_values(snapshot, REPO_ROOT) == []


def test_stale_numeric_is_detected(rows_by_id):
    if "run:vec_add_fp32:vec_clean50b2" in rows_by_id:
        bad = {"rows": [copy.deepcopy(rows_by_id["run:vec_add_fp32:vec_clean50b2"])]}
        field = "die_area_um2"
    else:
        bad = {"rows": [copy.deepcopy(rows_by_id["bench:summary"])]}
        field = "total_pairs"
    bad["rows"][0]["values"][field]["value"] = 999999.0
    errors = ns.verify_row_values(bad, REPO_ROOT)
    assert any(field in e and "stale" in e for e in errors)


def test_stale_doc_locked_literal_is_detected(rows_by_id):
    bad = {"rows": [copy.deepcopy(rows_by_id["claim:a1_asap7_tt_fmax_uplift"])]}
    bad["rows"][0]["values"]["grid_acc_tt_fmax_uplift_pct"]["verify"]["literals"] = ["no-such-literal-ez"]
    errors = ns.verify_row_values(bad, REPO_ROOT)
    assert any("doc_contains" not in e and "verify error" in e for e in errors)


def test_missing_evidence_path_is_detected(rows_by_id):
    row_key = "flow:c4_eco_e2m1_mul_asic" if "flow:c4_eco_e2m1_mul_asic" in rows_by_id else "bench:summary"
    bad = {"rows": [copy.deepcopy(rows_by_id[row_key])]}
    bad["rows"][0]["evidence_path"] = "build/eco/gone/nope.json"
    errors = ns.verify_row_values(bad, REPO_ROOT)
    assert any("missing on disk" in e or "verify error" in e for e in errors)


def test_derived_fmax_engine_recompute_exact():
    src = {"_data": {"timing__setup__ws": 1.0, "timing__setup__ws__corner:x__y": 0.5}}
    verify = {"kind": "derived_fmax", "period_ns": 10.0,
              "ws_paths": ["timing__setup__ws", "timing__setup__ws__corner:x__y"]}
    val, err = ns._cell_derived_fmax(src, verify, REPO_ROOT)
    assert err is None
    assert val == pytest.approx(1000.0 / 9.5)  # worst ws = 0.5 -> period - ws = 9.5


def test_derived_fmax_engine_reports_lower_fmax_for_failing_setup():
    """A negative worst setup ws is REAL repo data (e.g. run:e2m1_mul:latest): the
    formula yields the lower frequency at which the run closes - documented
    semantics, NOT an error."""
    src = {"_data": {"timing__setup__ws": -2.0}}
    verify = {"kind": "derived_fmax", "period_ns": 10.0, "ws_paths": ["timing__setup__ws"]}
    val, err = ns._cell_derived_fmax(src, verify, REPO_ROOT)
    assert err is None
    assert val == pytest.approx(1000.0 / 12.0)  # 83.33 MHz < 100 MHz target


def test_derived_fmax_engine_refuses_degenerate_slack():
    """ws >= clock period is a physically impossible setup slack: refuse
    instead of emitting a nonsense fmax."""
    src = {"_data": {"timing__setup__ws": 25.0}}
    verify = {"kind": "derived_fmax", "period_ns": 10.0, "ws_paths": ["timing__setup__ws"]}
    val, err = ns._cell_derived_fmax(src, verify, REPO_ROOT)
    assert val is None and err


# ---------------------------------------------------------------------------
# --verify exit codes (real CLI, real repo data)
# ---------------------------------------------------------------------------
def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(TOOL), *args],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=300,
    )


def test_cli_verify_passes_on_fresh_generated_markdown():
    gen = _run_cli()  # regenerate json + markdown
    assert gen.returncode == 0, gen.stderr
    res = _run_cli("--verify")
    assert res.returncode == 0, res.stderr
    assert "VERIFY PASS" in res.stdout


def test_cli_verify_fails_when_markdown_stale(tmp_path):
    md = tmp_path / "commercial-reference-scorecard.md"
    md.write_text("stale placeholder\n", encoding="utf-8")
    res = _run_cli("--verify", "--markdown", str(md))
    assert res.returncode != 0
    assert "STALE" in res.stderr


def test_cli_verify_row_scoped_pass_and_unknown_row(rows_by_id):
    row_id = "run:vec_add_fp32:vec_clean50b2" if "run:vec_add_fp32:vec_clean50b2" in rows_by_id else "bench:summary"
    res = _run_cli("--verify", "--row", row_id)
    assert res.returncode == 0, res.stderr
    res2 = _run_cli("--verify", "--row", "row:does:not:exist")
    assert res2.returncode != 0
    assert "not found" in res2.stderr


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def test_markdown_contains_required_sections_and_honesty_clauses(snapshot):
    md = ns.render_markdown(snapshot)
    for heading in ("# NeonSilicon Commercial-Reference Scorecard",
                    "## Honesty policy (Rule of Iron)",
                    "## 1. NeonSilicon measured runs",
                    "## 2. Part 2 section 9 Commercial-Parity Exit Criteria",
                    "## 3. NeonSilicon Part 2 flows vs stock LibreLane/ORFS",
                    "## 4. Commercial-reference registry",
                    "## 5. Benchmark-suite coverage"):
        assert heading in md, heading
    assert "published_literature" in md
    assert "unavailable_no_commercial_license" in md
    assert "ZERO fabricated" in md or "none invented" in md or "nothing invented" in md


def test_markdown_citations_rendered_for_literature_rows(snapshot):
    md = ns.render_markdown(snapshot)
    assert "eth_pulp" not in md or "ETH Zurich PULP" in md
    assert "ISPD 2023" in md  # published citation rendered inline


def test_markdown_is_deterministic(snapshot):
    assert ns.render_markdown(snapshot) == ns.render_markdown(snapshot)


def test_markdown_no_volatile_timestamp_in_body(snapshot):
    """Fresh renders of the same data must be byte-identical for the
    --verify markdown freshness check to work; generated_utc must not leak
    into the markdown."""
    md = ns.render_markdown(snapshot)
    assert snapshot["generated_utc"] not in md


def test_coverage_separates_negative_missing_and_estimated_slack(rows_by_id):
    template = next(row for key, row in rows_by_id.items() if key.startswith("bench:measured:"))
    rows = []
    for i, hold in enumerate([0, -0.00001, None, 1.0]):
        row = copy.deepcopy(template)
        row["row_id"] = f"bench:measured:block{i}:demo"
        row["pdk"] = "demo"
        row["measurement_kind"] = "pre_route_estimate" if i == 3 else "post_route_extracted"
        row["values"]["setup_ws_ns"] = {"value": 0.0}
        row["values"]["hold_ws_ns"] = {"value": hold}
        rows.append(row)
    md = ns.render_markdown({"rows": rows, "summary": ns._summarize(rows)})
    assert "| demo | 4 | 4 | 3 | 1 | 0 |" in md


def test_markdown_renders_unhardened_rows_as_empty(rows_by_id):
    key = next((k for k in rows_by_id if k.startswith("bench:unhardened:")), None)
    if key is None:
        pytest.skip("All pairs have measurements")
    rows = [rows_by_id[key]]
    md = ns.render_markdown({"rows": rows, "summary": ns._summarize(rows)})
    assert key in md
    assert "unhardened" in md
