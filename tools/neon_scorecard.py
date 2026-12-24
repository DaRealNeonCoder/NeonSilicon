#!/usr/bin/env python3
"""Reproducible commercial-reference scorecard (Part 2, Phase D5).

Harvests every real, completed NeonSilicon physical run and tool-flow artefact
on disk (``asic/*/runs/*/final/metrics.json``, METRICS2.1
``build/hier_pnr/*/metrics.json``, ``build/sky130-signoff/*/metrics.json``,
``build/c1/*.json``, ``build/eco/*.json``, ``build/floorplan/*.json``,
``build/power_signoff/*.json``, ``build/coverage/*.json`` and
``docs/benchmark-suite.json``), evaluates them against the Part 2 section 9
Commercial-Parity Exit Criteria, and compares NeonSilicon Part 2 flows
(USE_SLANG, A1 ASAP7 multi-corner, C1 ICG/e-graph, C3 WireMask-BBO, C4 ECO)
against stock LibreLane/ORFS baselines and cited published commercial-reference
material.

RULE OF IRON (enforced by :func:`validate_snapshot`; red tests rely on it):
  * Every published commercial-tool reference MUST carry an explicit
    ``reference_citation`` and ``reference_kind == "published_literature"``;
    registry rows are citation anchors and carry NO values (nothing invented).
  * Rows with no commercial run available are marked
    ``reference_kind == "unavailable_no_commercial_license"`` and their
    ``values`` dict is EMPTY (no zero, no range, not even a label).
  * Every NeonSilicon number is harvested from a real on-disk artefact with an
    explicit ``measurement_kind`` and a ``verify`` entry whose engine
    re-extracts the claimed value from its source on demand.
  * Numbers that exist only as text inside ``docs/WORKFLOW_ROADMAP_PT2.md``
    (execution-record console readings) use
    ``reference_kind == "measured_with_repo_baseline_tag"`` with
    ``doc_contains`` verification against the quoted literals.

``--verify`` re-extracts every claimed number from its on-disk source,
validates the honesty contract, detects stale rows, and checks that the
generated ``docs/commercial-reference-scorecard.md`` matches a fresh render
of the on-disk data.  Exits non-zero on any mismatch.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Callable


SCHEMA_NAME = "NEONSILICON_COMMERCIAL_REFERENCE_SCORECARD"
SCHEMA_VERSION = "1.0"

# ---------------------------------------------------------------------
# Vocabulary contracts (imported by tests)
# ---------------------------------------------------------------------
MEASUREMENT_KINDS: tuple[str, ...] = (
    "analytical_proxy",
    "pre_route_estimate",
    "post_route_extracted",
    "post_synth_extracted",
    "rtl_coverage",
    "static_analysis",
    "derived",
    "missing",
)
REFERENCE_KINDS: tuple[str, ...] = (
    "neonsilicon_measured",               # harvested straight from a repo artefact
    "measured_with_repo_baseline_tag",    # real measurement tracked in roadmap execution record
    "published_literature",               # external published source; citation mandatory, no numbers
    "unavailable_no_commercial_license",  # no commercial run exists; values MUST stay empty
)
SECTIONS: tuple[str, ...] = (
    "neon_runs",
    "exit_criteria",
    "flow_comparison",
    "commercial_reference",
    "benchmark_coverage",
)

_ABSENT_REFERENCE_KIND = "unavailable_no_commercial_license"
_MEASURED_REFERENCE_KINDS = ("neonsilicon_measured", "measured_with_repo_baseline_tag")


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------
def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _sha256(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _git_rev(root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"rev": None, "dirty": None}
    try:
        rev = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        if rev.returncode == 0:
            info["rev"] = rev.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, timeout=30,
        )
        if dirty.returncode == 0:
            info["dirty"] = bool(dirty.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def _path_get(obj: Any, path: list[Any]) -> Any:
    cur = obj
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list) and isinstance(key, int) and 0 <= key < len(cur):
            cur = cur[key]
        else:
            return None
    return cur


def _round_sig(value: Any, digits: int = 6) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if isinstance(value, int):
        return value
    if value == 0 or not math.isfinite(value):
        return value
    return round(value, digits)


def _num(value: Any, unit: str | None = None, **verify: Any) -> dict[str, Any]:
    cell: dict[str, Any] = {"value": _round_sig(value), "unit": unit}
    v = dict(verify)
    if v:
        kind = v.pop("kind")
        cell["verify"] = {"kind": kind, **v}
    return cell


def _txt(value: Any, **verify: Any) -> dict[str, Any]:
    cell: dict[str, Any] = {"value": value, "unit": None}
    v = dict(verify)
    if v:
        kind = v.pop("kind")
        cell["verify"] = {"kind": kind, **v}
    return cell


# ---------------------------------------------------------------------
# Verification primitives (re-extraction engines)
# ---------------------------------------------------------------------
def _cell_extract(src: dict, verify: dict, repo_root: Path) -> tuple[Any, str | None]:
    if verify.get("file"):
        data = _load_json(repo_root / verify["file"])
    else:
        data = src.get("_data")
    val = _path_get(data, verify["path"])
    return val, None if val is not None else f"key {verify['path']!r} missing in artefact"


def _cell_doc_contains(src: dict, verify: dict, repo_root: Path) -> tuple[Any, str | None]:
    """Value provenance lives in a repo document; verify the doc still states
    every quoted literal (catches stale doc-locked numbers)."""
    path = repo_root / verify["path"]
    if not path.is_file():
        return None, f"document {verify['path']} missing"
    text = path.read_text(encoding="utf-8")
    missing = [lit for lit in verify.get("literals", []) if lit not in text]
    return None, ("literals vanished from document: " + ", ".join(missing)) if missing else None


def _pair_resolve(src: dict, repo_root: Path, spec: dict) -> Any:
    if spec.get("path"):
        data = _load_json(repo_root / spec["path"])
        if not isinstance(data, dict):
            return None
        return _path_get(data, spec["key"])
    return _path_get(src.get("_data"), spec["key"])


def _cell_pair(src: dict, verify: dict, repo_root: Path) -> tuple[Any, str | None]:
    """Value derived from two on-disk sources (or two keys of one artefact)."""
    base = _pair_resolve(src, repo_root, verify["base"])
    opt = _pair_resolve(src, repo_root, verify["opt"])
    op = verify.get("op")
    if base is None or opt is None:
        return None, "pair source key missing on disk"
    if not isinstance(base, (int, float)) or isinstance(base, bool):
        return None, "pair base value not numeric"
    if not isinstance(opt, (int, float)) or isinstance(opt, bool):
        return None, "pair opt value not numeric"
    if op == "pct_change":
        if base == 0:
            return None, "pct_change base is zero"
        return (opt - base) / abs(base) * 100.0, None
    if op == "ratio":
        if base == 0:
            return None, "ratio base is zero"
        return opt / base, None
    if op == "sum":
        return base + opt, None
    if op == "max":
        return max(base, opt), None
    return None, f"unknown pair op {op!r}"


def _cell_derived_fmax(src: dict, verify: dict, repo_root: Path) -> tuple[Any, str | None]:
    """Fmax (MHz) = 1000 / (clock_period_ns - worst setup ws ns).

    Semantics: a negative worst setup ws (a run that fails setup at its target
    period) yields a LOWER derived fmax - that is the frequency at which the
    run closes timing - so it is reported, not refused. Only the degenerate
    case worst_ws >= clock period (physically impossible setup slack) is
    refused.

    ``period_ns`` is the clock period used for the run (from the artefact or
    from ``asic/<block>/config.json`` - both are repo artefacts of the run);
    ``ws_paths`` lists every ``timing__setup__ws`` key (flat + per-corner).
    """
    data = src.get("_data")
    period = verify.get("period_ns")
    if period is None and verify.get("period_key_path"):
        period = _path_get(data, verify["period_key_path"])
    if verify.get("period_file"):
        period = _path_get(_load_json(repo_root / verify["period_file"]) or {},
                           verify.get("period_path") or [])
    values: list[float] = []
    for key in verify.get("ws_paths", []):
        val = _path_get(data, [key]) if isinstance(key, str) else _path_get(data, key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            values.append(float(val))
    if not values or period is None or not isinstance(period, (int, float)) or period <= 0:
        return None, "no setup ws keys or clock period found for fmax derivation"
    worst_ws = min(values)
    if period <= worst_ws:
        return None, "clock period <= worst setup ws (setup is failing)"
    return 1000.0 / (period - worst_ws), None


def _cell_parsed_text(src: dict, verify: dict, repo_root: Path) -> tuple[Any, str | None]:
    """Value regex-harvested from a text artefact (e.g. OpenROAD sta.log)."""
    path = repo_root / verify["path"]
    if not path.is_file():
        return None, f"text artefact {verify['path']} missing"
    text = path.read_text(encoding="utf-8", errors="replace")
    matched = re.findall(verify["pattern"], text)
    if not matched:
        return None, "pattern not found in text artefact"
    idx = verify.get("index", 0)
    if idx >= len(matched):
        return None, "pattern index out of range"
    raw = matched[idx]
    raw = raw if isinstance(raw, str) else raw[0]
    try:
        return float(raw), None
    except ValueError:
        return None, f"non-numeric parse {raw!r}"


def _cell_list_agg(src: dict, verify: dict, repo_root: Path) -> tuple[Any, str | None]:
    """Aggregate an in-artefact list: min/max/sum/len/all/any over each item's
    ``item_field_path`` (or the item itself when the path is empty)."""
    data = src.get("_data")
    items = _path_get(data, verify["list_path"])
    if not isinstance(items, list):
        return None, f"list {verify['list_path']!r} missing in artefact"
    op = verify.get("op")
    if op == "len":
        return len(items), None
    field = verify.get("item_field_path") or []
    vals: list[Any] = []
    for item in items:
        v = _path_get(item, field) if field else item
        if v is None:
            if verify.get("missing_ok"):
                continue
            return None, f"item field {field!r} missing in list entry"
        vals.append(v)
    if op in ("min", "max", "sum"):
        nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(nums) != len(vals) or not nums:
            return None, f"agg {op}: list values not all numeric"
        return {"min": min, "max": max, "sum": sum}[op](nums), None
    if op == "all":
        return all(bool(v) for v in vals), None
    if op == "any":
        return any(bool(v) for v in vals), None
    return None, f"unknown list_agg op {op!r}"


_CELL_VERIFIERS: dict[str, Callable[..., tuple[Any, str | None]]] = {
    "extract": _cell_extract,
    "doc_contains": _cell_doc_contains,
    "pair": _cell_pair,
    "derived_fmax": _cell_derived_fmax,
    "parsed_text": _cell_parsed_text,
    "list_agg": _cell_list_agg,
}


# ---------------------------------------------------------------------
# Row builder
# ---------------------------------------------------------------------
def make_row(
    *,
    row_id: str,
    section: str,
    design: str | None,
    pdk: str | None,
    run_tag: str | None,
    tool: str,
    flow: str,
    values: dict[str, dict[str, Any]],
    measurement_kind: str,
    reference_kind: str,
    reference_citation: str | None,
    evidence_path: str | None,
    reproduce_command: str,
    notes: str = "",
    baseline_kind: str | None = None,
    gate_status: str | None = None,
    gate_target: str | None = None,
    evaluates_rows: list[str] | None = None,
    run_status: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "row_id": row_id,
        "section": section,
        "design": design,
        "pdk": pdk,
        "run_tag": run_tag,
        "tool": tool,
        "flow": flow,
        "values": values,
        "measurement_kind": measurement_kind,
        "reference_kind": reference_kind,
        "reference_citation": reference_citation,
        "evidence_path": evidence_path,
        "reproduce_command": reproduce_command,
        "notes": notes,
    }
    if baseline_kind is not None:
        row["baseline_kind"] = baseline_kind
    if gate_status is not None:
        row["gate_status"] = gate_status
    if gate_target is not None:
        row["gate_target"] = gate_target
    if evaluates_rows is not None:
        row["evaluates_rows"] = list(evaluates_rows)
    if run_status is not None:
        row["run_status"] = run_status
    return row


# ---------------------------------------------------------------------
# METRICS2.1 harvesting helpers
# ---------------------------------------------------------------------
_PDK_FROM_CORNER = (
    (re.compile(r"1v80|1v60|1v95"), "sky130A"),
    (re.compile(r"4v50|5v00|5v50"), "gf180mcuD"),
)


def _infer_pdk(metrics: dict) -> str | None:
    corners = [k.split("__corner:")[1] for k in metrics if "__corner:" in k]
    for label in corners:
        for pattern, pdk in _PDK_FROM_CORNER:
            if pattern.search(label):
                return pdk
    text = json.dumps(metrics)[:20000]
    if "sky130" in text:
        return "sky130A"
    if "gf180" in text:
        return "gf180mcuD"
    return None


def _design_of(root: Path, block: str) -> str:
    cfg = _load_json(root / "asic" / block / "config.json")
    if isinstance(cfg, dict) and cfg.get("DESIGN_NAME"):
        return str(cfg["DESIGN_NAME"])
    return block


def _clock_period_of(root: Path, block: str) -> float | None:
    cfg = _load_json(root / "asic" / block / "config.json")
    if isinstance(cfg, dict):
        val = cfg.get("CLOCK_PERIOD")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    return None


_MET21_VALUE_KEYS: tuple[tuple[str, str, str], ...] = (
    ("setup_ws_ns", "timing__setup__ws", "ns"),
    ("hold_ws_ns", "timing__hold__ws", "ns"),
    ("setup_tns_ns", "timing__setup__tns", "ns"),
    ("power_total_w", "power__total", "W"),
    ("leakage_w", "power__leakage__total", "W"),
    ("die_area_um2", "design__die__area", "um2"),
    ("core_area_um2", "design__core__area", "um2"),
    ("stdcell_area_um2", "design__instance__area__stdcell", "um2"),
    ("stdcell_count", "design__instance__count__stdcell", None),
    ("utilization", "design__instance__utilization", "fraction"),
    ("wirelength_um", "route__wirelength", "um"),
    ("max_slew_violations", "design__max_slew_violation__count", None),
    ("max_cap_violations", "design__max_cap_violation__count", None),
    ("max_fanout_violations", "design__max_fanout_violation__count", None),
    ("lvs_errors", "design__lvs_error__count", None),
    ("antenna_violations", "route__antenna_violation__count", None),
    ("ir_drop_worst_v", "ir__drop__worst", "V"),
)


def _harvest_met21_run(
    root: Path,
    rel: str,
    *,
    row_id: str,
    block: str,
    run_tag: str,
    tool: str,
    flow: str,
    notes: str = "",
    clock_period_ns: float | None = None,
    allow_config_clock: bool = True,
) -> dict[str, Any] | None:
    metrics = _load_json(root / rel)
    if not isinstance(metrics, dict):
        return None
    # The design's current defaults may differ from the run's actual constraints.
    config_file = f"asic/{block}/config.json"
    resolved_file = (Path(rel).parent.parent / "resolved.json").as_posix()
    resolved = (_load_json(root / resolved_file) or {}) if rel.startswith("asic/") else {}
    pdk = resolved.get("PDK") or _infer_pdk(metrics)
    design = metrics.get("design__name") or resolved.get("DESIGN_NAME")
    if not design and (root / "asic" / block / "config.json").is_file():
        design = _design_of(root, block)
    design = str(design or block)
    period_raw = metrics.get("clock__period__ns")
    if isinstance(period_raw, (int, float)) and not isinstance(period_raw, bool):
        clock_period_ns = float(period_raw)
    if clock_period_ns is None and allow_config_clock:
        if isinstance(resolved.get("CLOCK_PERIOD"), (int, float)):
            config_file = resolved_file
            clock_period_ns = float(resolved["CLOCK_PERIOD"])
        else:
            clock_period_ns = _clock_period_of(root, block)
    per_src_note = ""
    if clock_period_ns is not None and period_raw is None:
        per_src_note = (
            f" The artefact records no clock__period__ns; CLOCK_PERIOD {clock_period_ns} ns is "
            f"harvested from {config_file}."
        )
    values: dict[str, dict[str, Any]] = {}
    if clock_period_ns:
        ws_keys = sorted(k for k in metrics
                         if k == "timing__setup__ws" or k.startswith("timing__setup__ws__corner:"))
        ws_vals = [metrics[k] for k in ws_keys]
        if ws_vals and min(ws_vals) < clock_period_ns:
            worst = min(ws_vals)
            fmax = 1000.0 / (clock_period_ns - worst)
            if period_raw is not None:
                values["clock_period_ns"] = _num(clock_period_ns, "ns",
                                                 kind="extract", path=["clock__period__ns"])
            else:
                values["clock_period_ns"] = _num(clock_period_ns, "ns",
                                                 kind="extract",
                                                 file=config_file,
                                                 path=["CLOCK_PERIOD"])
            fmax_verify: dict[str, Any] = {"kind": "derived_fmax",
                                           "period_ns": _round_sig(clock_period_ns),
                                           "ws_paths": ws_keys}
            if period_raw is None:
                fmax_verify["period_file"] = config_file
                fmax_verify["period_path"] = ["CLOCK_PERIOD"]
            values["fmax_mhz"] = _num(fmax, "MHz", **fmax_verify)
            notes = (notes + per_src_note +
                     f" Fmax derived as 1000/(clock period {clock_period_ns} ns - worst setup ws "
                     f"{_round_sig(worst)} ns over {len(ws_keys)} ws keys).").lstrip()
    for name, key, unit in _MET21_VALUE_KEYS:
        raw = metrics.get(key)
        if raw is None:
            continue
        values[name] = _num(raw, unit, kind="extract", path=[key])
    drc_keys = ("route__drc_errors", "magic__drc_error__count", "klayout__drc_error__count")
    reported_drc = [key for key in drc_keys if isinstance(metrics.get(key), (int, float))]
    if reported_drc:
        worst_drc = max(reported_drc, key=metrics.__getitem__)
        values["drc_errors"] = _num(metrics[worst_drc], None, kind="extract", path=[worst_drc])
        notes = (notes + " DRC is the maximum available router, Magic, or KLayout count.").lstrip()
    if not values:
        return None
    return make_row(
        row_id=row_id,
        section="neon_runs",
        design=design,
        pdk=str(pdk) if pdk else None,
        run_tag=run_tag,
        tool=tool,
        flow=flow,
        values=values,
        measurement_kind=str(metrics.get("measurement_kind") or "post_route_extracted"),
        reference_kind="neonsilicon_measured",
        reference_citation=None,
        evidence_path=rel,
        reproduce_command=f"python3 tools/neon_scorecard.py --verify --row {row_id}",
        notes=notes.strip(),
    )


# ---------------------------------------------------------------------
# HARVEST: real physical runs
# ---------------------------------------------------------------------
def harvest_neon_runs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # 1) LibreLane/OpenROAD-flow block runs: asic/<block>/runs/<tag>/final/metrics.json
    for metrics_path in sorted((root / "asic").glob("*/runs/*/final/metrics.json")):
        rel_parts = metrics_path.relative_to(root).parts
        block, run_tag = rel_parts[1], rel_parts[3]
        rel = metrics_path.relative_to(root).as_posix()
        row = _harvest_met21_run(
            root, rel,
            row_id=f"run:{block}:{run_tag}",
            block=block, run_tag=run_tag,
            tool="LibreLane / OpenROAD / OpenSTA",
            flow="stock_orfs_route",
            notes=("Stock LibreLane/ORFS physical run (METRICS2.1 final/metrics.json). "
                   "USE_SLANG frontend declared repo-wide since Phase A2 "
                   "(asic/<block>/config.json, every block)."),
        )
        if row:
            rows.append(row)
    # 2) sky130 signoff-closure reruns: build/sky130-signoff/<tag>/metrics.json
    signoff_rows: list[dict[str, Any]] = []
    for metrics_path in sorted((root / "build" / "sky130-signoff").glob("*/metrics.json")):
        tag = metrics_path.parts[-2]
        rel = metrics_path.relative_to(root).as_posix()
        block = "vec_add_fp32" if tag.startswith("vec-add") else "rmsnorm_lut"
        row = _harvest_met21_run(
            root, rel,
            row_id=f"signoff:{block}:{tag}",
            block=block, run_tag=tag,
            tool="LibreLane / OpenROAD / OpenSTA",
            flow="sky130_signoff_repair",
            notes=("SKY130 signoff-closure rerun (export-sky130-signoff.sh campaign). This "
                   "metrics artefact carries no clock__period__ns and the campaign SDC is not "
                   "captured per tag, so fmax is NOT derived here (honesty guard): setup/hold/"
                   "area/power are reported exactly as measured. Block attribution comes from "
                   "the campaign tag naming (vec-add-* -> vec_add_fp32, rmsnorm-* -> rmsnorm_lut)."),
            allow_config_clock=False,
        )
        if row:
            signoff_rows.append(row)
    rows.extend(sorted(signoff_rows, key=lambda r: r["row_id"]))
    return rows


# ---------------------------------------------------------------------
# HARVEST: hierarchical macro hardening (C2)
# ---------------------------------------------------------------------
def harvest_hier_pnr(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for report_path in sorted((root / "build" / "hier_pnr").glob("*/hier_pnr_report.json")):
        report = _load_json(report_path)
        if not isinstance(report, dict):
            continue
        campaign = report_path.parts[-2]
        rel = report_path.relative_to(root).as_posix()
        for idx, leaf in enumerate(report.get("leaf_macros") or []):
            macro = str(leaf.get("name") or "macro")
            macro_metrics_rel = f"build/hier_pnr/{campaign}/macros/{macro}/metrics.json"
            report_slice = ["leaf_macros", idx, "metrics"]
            on_disk = (root / macro_metrics_rel).is_file()
            evidence = macro_metrics_rel if on_disk else rel
            prefix: list[Any] = [] if on_disk else report_slice
            src_rel = macro_metrics_rel if on_disk else rel
            metrics = _load_json(root / src_rel) or {}
            if not metrics:
                continue

            def cell(key: str, unit: str | None, _m=metrics, _p=prefix) -> dict[str, Any]:
                path = _p + [key]
                val = _path_get(_m, [key]) if not _p else _path_get(_m, path)
                return _num(val, unit, kind="extract", path=path)

            def tcell(key: str, _m=metrics, _p=prefix) -> dict[str, Any]:
                path = _p + [key]
                val = _path_get(_m, [key]) if not _p else _path_get(_m, path)
                return _txt(val, kind="extract", path=path)

            values: dict[str, dict[str, Any]] = {
                "macro_width_um": cell("macro__width_um", "um"),
                "macro_height_um": cell("macro__height_um", "um"),
                "die_area_um2": cell("design__die__area", "um2"),
                "setup_ws_ns": cell("timing__setup__ws", "ns"),
                "hold_ws_ns": cell("timing__hold__ws", "ns"),
                "drc_errors": cell("route__drc_errors", None),
                "lef_verified": tcell("macro__abstract__lef_verified"),
                "lib_verified": tcell("macro__abstract__lib_verified"),
            }
            rows.append(make_row(
                row_id=f"hier:{campaign}:{macro}",
                section="neon_runs",
                design=macro,
                pdk="sky130A",
                run_tag=campaign,
                tool="OpenROAD (neon_hier_pnr.py)",
                flow="c2_hier_macro_hardening",
                values=values,
                measurement_kind=str(_path_get(report, report_slice + ["measurement_kind"])
                                     or "post_route_extracted"),
                reference_kind="neonsilicon_measured",
                reference_citation=None,
                evidence_path=evidence,
                reproduce_command=(
                    "python3 tools/neon_hier_pnr.py --preset e2m1_mul_asic --pdk sky130 "
                    "(then: python3 tools/neon_scorecard.py --verify)"
                ),
                notes=("Leaf macro hardened to .lef + .lib (C2). Abstract verification flags "
                       "are re-extracted from the macro's own METRICS2.1 slice; the report's lib "
                       f"summary records timing_arc_count="
                       f"{(leaf.get('lib_summary') or {}).get('timing_arc_count')} "
                       "(report-only field, therefore not claimed as a scored value)."),
            ))
        parent = report.get("parent_assembly") or {}
        if parent:
            rows.append(make_row(
                row_id=f"hier:{campaign}:parent_readback",
                section="neon_runs",
                design=str(parent.get("parent_design") or f"{campaign}_top"),
                pdk="sky130A",
                run_tag=campaign,
                tool="OpenROAD (neon_hier_pnr.py)",
                flow="c2_hier_parent_readback",
                values={
                    "macro_count": _num(parent.get("macro_count"), None,
                                        kind="extract", path=["parent_assembly", "macro_count"]),
                    "die_area_um2": _num(parent.get("die_area_um2"), "um2",
                                         kind="extract", path=["parent_assembly", "die_area_um2"]),
                    "setup_ws_ns": _num(parent.get("setup_ws_ns"), "ns",
                                        kind="extract", path=["parent_assembly", "setup_ws_ns"]),
                    "hold_ws_ns": _num(parent.get("hold_ws_ns"), "ns",
                                       kind="extract", path=["parent_assembly", "hold_ws_ns"]),
                    "readback_verified": _txt(parent.get("readback_verified"),
                                              kind="extract",
                                              path=["parent_assembly", "readback_verified"]),
                    "cross_macro_paths_checked": _txt(parent.get("cross_macro_paths_checked"),
                                                      kind="extract",
                                                      path=["parent_assembly",
                                                            "cross_macro_paths_checked"]),
                },
                measurement_kind=str(parent.get("measurement_kind") or "post_route_extracted"),
                reference_kind="neonsilicon_measured",
                reference_citation=None,
                evidence_path=rel,
                reproduce_command=("python3 tools/neon_hier_pnr.py --preset e2m1_mul_asic "
                                   "--pdk sky130 --parent-design e2m1_mul_asic_cluster_top "
                                   "--num-macros 2"),
                notes="Parent cluster assembly with cross-macro STA read-back (Part 2 section 13 C2).",
            ))
    return rows


# ---------------------------------------------------------------------
# HARVEST: A1/A2 doc-tracked claims + C1 artefacts
# ---------------------------------------------------------------------
_DOCS_REL = "docs/WORKFLOW_ROADMAP_PT2.md"


def harvest_asap7_and_doc_locked(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.append(make_row(
        row_id="claim:a1_asap7_tt_fmax_uplift",
        section="flow_comparison",
        design="grid_acc & mxdot_fma",
        pdk="asap7",
        run_tag="phase-a1",
        tool="OpenROAD (tools/grid_route.tcl Phase A1 multi-corner upgrade)",
        flow="a1_asap7_multicorner",
        values={
            "grid_acc_tt_fmax_uplift_pct": _num(38.9, "percent",
                                                kind="doc_contains", path=_DOCS_REL,
                                                literals=["TT Fmax +38.9%"]),
            "mxdot_fma_tt_fmax_uplift_pct": _num(35.4, "percent",
                                                 kind="doc_contains", path=_DOCS_REL,
                                                 literals=["+35.4%"]),
        },
        measurement_kind="derived",
        reference_kind="measured_with_repo_baseline_tag",
        reference_citation=(
            "NeonSilicon repo-recorded evidence: WORKFLOW_ROADMAP_PT2.md section 7 (A1, "
            "commit 848157c) and section 2 active-claims table (two-block replay verified)"),
        evidence_path=_DOCS_REL,
        reproduce_command=("python3 tools/neon_scorecard.py --verify --row "
                           "claim:a1_asap7_tt_fmax_uplift"),
        baseline_kind="measured_with_repo_baseline_tag",
        notes=("Pre-upgrade single-corner baselines were removed from disk by the A1 rewrite; "
               "the delta reading is a recorded repo measurement (tagged, not promoted to "
               "published_literature)."),
    ))
    rows.append(make_row(
        row_id="claim:a2_slang_frontend",
        section="flow_comparison",
        design="e2m1_mul_asic + tt_um_neon_mxdot synth",
        pdk="gf180mcuD + sky130A",
        run_tag="phase-a2",
        tool="yosys-slang (read_slang) vs read_verilog -sv",
        flow="a2_use_slang",
        values={
            "e2m1_gf180_ppa_delta_pct": _num(0.0, "percent",
                                             kind="doc_contains", path=_DOCS_REL,
                                             literals=["0 PPA delta"]),
            "e2m1_synth_step_s_read_verilog": _num(36.563, "s",
                                                   kind="doc_contains", path=_DOCS_REL,
                                                   literals=["36.563 s"]),
            "e2m1_synth_step_s_read_slang": _num(4.261, "s",
                                                 kind="doc_contains", path=_DOCS_REL,
                                                 literals=["4.261 s"]),
            "neon_mxdot_rows4_slang_area_um2": _num(51176.58, "um2",
                                                    kind="doc_contains", path=_DOCS_REL,
                                                    literals=["51,176.58"]),
            "neon_mxdot_rows4_readverilog_area_um2": _num(50743.67, "um2",
                                                          kind="doc_contains", path=_DOCS_REL,
                                                          literals=["50,743.67"]),
            "neon_mxdot_rows4_area_delta_pct": _num(0.85, "percent",
                                                    kind="doc_contains", path=_DOCS_REL,
                                                    literals=["+0.85%"]),
        },
        measurement_kind="derived",
        reference_kind="measured_with_repo_baseline_tag",
        reference_citation=(
            "NeonSilicon repo-recorded evidence: WORKFLOW_ROADMAP_PT2.md section 11 A2 "
            "(USE_SLANG rollout) and section 2 active-claims table (A2, done)"),
        evidence_path=_DOCS_REL,
        reproduce_command="python3 tools/neon_scorecard.py --verify --row claim:a2_slang_frontend",
        baseline_kind="measured_with_repo_baseline_tag",
        notes=("Dual-run baseline (read_verilog -sv) executed in-session by the A2 subagent; "
               "the numbers are recorded repo measurements, not literature. Synth-step runtime "
               "caveat: cache/threading differences noted upstream (section 11 A2)."),
    ))

    icg_vec = _load_json(root / "build/c1/icg_vec_add_fp32.json") or {}
    icg_sync = _load_json(root / "build/c1/icg_sync_fifo.json") or {}
    dp = _load_json(root / "build/c1/dp_mx_dot_mac.json") or {}
    syn = _load_json(root / "build/c1/synth_opt_e2m1_mul.json") or {}

    def icg_row(row_id: str, design: str, data: dict, rel: str, repro: str,
                notes: str = "", with_total: bool = False) -> dict[str, Any]:
        base_area = data.get("baseline_area_um2")
        post_area = data.get("post_icg_area_um2")
        pct = (post_area - base_area) / abs(base_area) * 100.0 if base_area else 0.0
        values: dict[str, dict[str, Any]] = {
            "baseline_area_um2": _num(base_area, "um2", kind="extract",
                                      path=["baseline_area_um2"]),
            "post_icg_area_um2": _num(post_area, "um2", kind="extract",
                                      path=["post_icg_area_um2"]),
            "area_delta_pct": _num(pct, "percent", kind="pair",
                                   base={"path": rel, "key": ["baseline_area_um2"]},
                                   opt={"path": rel, "key": ["post_icg_area_um2"]},
                                   op="pct_change"),
            "gated_ff_bits": _num(data.get("gated_ff_bits"), None,
                                  kind="extract", path=["gated_ff_bits"]),
            "icg_cells_inserted": _num(data.get("icg_cells_inserted"), None,
                                       kind="extract", path=["icg_cells_inserted"]),
            "gated_ff_pct": _num(data.get("gated_ff_pct"), "percent",
                                 kind="extract", path=["gated_ff_pct"]),
            "lec_status": _txt(data.get("lec_status"), kind="extract", path=["lec_status"]),
        }
        if with_total:
            values["total_ff_bits"] = _num(data.get("total_ff_bits"), None,
                                           kind="extract", path=["total_ff_bits"])
        return make_row(
            row_id=row_id,
            section="flow_comparison",
            design=design,
            pdk="sky130A",
            run_tag="phase-c1",
            tool="neon_clock_gate.py (Yosys + Yosys LEC)",
            flow="c1_icg",
            values=values,
            measurement_kind=str(data.get("measurement_kind") or "post_synth_extracted"),
            reference_kind="neonsilicon_measured",
            reference_citation=None,
            evidence_path=rel,
            reproduce_command=repro,
            baseline_kind="measured_same_artifact",
            notes=notes or ("Automated PDK ICG insertion with formal LEC gate. The artefact "
                            "field clock_power_savings_est_pct is an ANALYTICAL ESTIMATE and is "
                            "deliberately excluded from these values (Rule of Iron)."),
        )

    for design, folder in (("weight_dma", "mem"), ("sdram_ctrl", "mem"), ("rmsnorm_lut", "norm")):
        rel = f"docs/evidence/c1/{design}.json"
        data = _load_json(root / rel)
        if data:
            rows.append(icg_row(
                f"flow:c1_icg_{design}", design, data, rel,
                f"python3 tools/neon_clock_gate.py --top {design} --rtl rtl/{folder}/{design}.sv "
                f"--liberty $SKY130_TT --output {rel}", with_total=True,
            ))

    rel = "docs/evidence/c1/gpt_oss_power.json"
    power = _load_json(root / rel)
    if power:
        values = {}
        for variant in ("baseline", "gated"):
            values[f"{variant}_dynamic_w"] = _num(
                power[variant]["dynamic_w"], "W", kind="pair", op="sum",
                base={"key": [variant, "internal_w"]}, opt={"key": [variant, "switching_w"]},
            )
            for key in ("annotated_pins", "unannotated_pins"):
                values[f"{variant}_{key}"] = _num(power[variant][key], None, kind="extract",
                                                 path=[variant, key])
        values["dynamic_delta_pct"] = _num(
            -power["dynamic_reduction_pct"], "percent", kind="pair", op="pct_change",
            base={"key": ["baseline", "dynamic_w"]}, opt={"key": ["gated", "dynamic_w"]},
        )
        values["lec_status"] = _txt(power["lec_status"], kind="extract", path=["lec_status"])
        rows.append(make_row(
            row_id="flow:c1_icg_gpt_oss_power", section="flow_comparison",
            design="gpt_oss_top", pdk="sky130A", run_tag="two-layer-token-pass",
            tool="Yosys + OpenSTA read_vcd", flow="c1_icg_power", values=values,
            measurement_kind="post_synth_extracted", reference_kind="neonsilicon_measured",
            reference_citation=None, evidence_path=rel,
            reproduce_command="python3 tools/neon_icg_power.py --liberty $SKY130_TT",
            baseline_kind="measured_same_artifact",
            notes="Two-layer RTL trace at 100 MHz. OpenSTA propagates activity on mapped netlists without routed parasitics.",
        ))

    if icg_vec:
        rows.append(icg_row(
            "flow:c1_icg_vec_add_fp32", "vec_add_fp32", icg_vec,
            "build/c1/icg_vec_add_fp32.json",
            ("python3 tools/neon_clock_gate.py --top vec_add_fp32 "
             "--rtl rtl/norm/vec_add_fp32.sv --pdk sky130"),
            notes=("PDK ICG (sky130_fd_sc_hd__dlclkp_1) insertion + formal LEC gate. "
                   "Dynamic-power drop is NOT measured here (area only) - the section 9 >=25% "
                   "dynamic-power gate on gpt_oss_top remains unmet (see "
                   "gate:synthesis_adp_parity)."),
            with_total=True,
        ))
    if icg_sync:
        rows.append(icg_row(
            "flow:c1_icg_sync_fifo", "sync_fifo", icg_sync,
            "build/c1/icg_sync_fifo.json",
            ("python3 tools/neon_clock_gate.py --top sync_fifo "
             "--rtl rtl/common/sync_fifo.sv --pdk sky130"),
        ))
    if dp:
        gold = dp.get("gold_area_um2")
        gate = dp.get("gate_area_um2")
        rows.append(make_row(
            row_id="flow:c1_datapath_cs3",
            section="flow_comparison",
            design="mx_dot_mac",
            pdk="sky130A",
            run_tag="phase-c1",
            tool="neon_datapath_opt.py (e-graph) + Yosys LEC",
            flow="c1_egraph_datapath",
            values={
                "gold_area_um2": _num(gold, "um2", kind="extract", path=["gold_area_um2"]),
                "gate_area_um2": _num(gate, "um2", kind="extract", path=["gate_area_um2"]),
                "area_delta_pct": _num((gate - gold) / abs(gold) * 100.0 if gold else 0.0,
                                       "percent", kind="pair",
                                       base={"path": "build/c1/dp_mx_dot_mac.json",
                                             "key": ["gold_area_um2"]},
                                       opt={"path": "build/c1/dp_mx_dot_mac.json",
                                            "key": ["gate_area_um2"]},
                                       op="pct_change"),
                "lec_proven_equiv": _num(dp.get("lec_proven_equiv"), None,
                                         kind="extract", path=["lec_proven_equiv"]),
                "lec_status": _txt(dp.get("lec_status"), kind="extract", path=["lec_status"]),
            },
            measurement_kind=str(dp.get("measurement_kind") or "post_synth_extracted"),
            reference_kind="neonsilicon_measured",
            reference_citation=None,
            evidence_path="build/c1/dp_mx_dot_mac.json",
            reproduce_command=("python3 tools/neon_datapath_opt.py --name mx_dot_mac --expr "
                               "'((a * 12) + (b * 12)) + c' --width 16"),
            baseline_kind="measured_same_artifact",
            notes=("Equality-saturation rewrite a*12+b*12+c -> csa3 form gated by Yosys formal "
                   "LEC (PASS_SAT, 16/16 bits). The artefact also records area_savings_pct: "
                   f"{dp.get('area_savings_pct')} (same dual)."),
        ))
    trials = syn.get("trials") or []
    if syn and trials:
        rows.append(make_row(
            row_id="flow:c1_synth_opt_e2m1_mul",
            section="flow_comparison",
            design="e2m1_mul",
            pdk="sky130A",
            run_tag="phase-c1",
            tool="neon_synth_opt.py (Yosys read_slang + ABC recipes)",
            flow="c1_synth_opt",
            values={
                "best_delay_ps": _num((syn.get("best_delay") or {}).get("delay_ps"), "ps",
                                      kind="extract", path=["best_delay", "delay_ps"]),
                "best_area_um2": _num((syn.get("best_area") or {}).get("area_um2"), "um2",
                                      kind="extract", path=["best_area", "area_um2"]),
                "trials": _num(len(trials), None, kind="list_agg",
                               list_path=["trials"], op="len"),
            },
            measurement_kind=str(syn.get("measurement_kind") or "post_synth_extracted"),
            reference_kind="neonsilicon_measured",
            reference_citation=None,
            evidence_path="build/c1/synth_opt_e2m1_mul.json",
            reproduce_command=("python3 tools/neon_synth_opt.py --top e2m1_mul --mode yosys "
                               "--rtl <rtl/e2m1_mul*.sv>"),
            baseline_kind="measured_same_artifact",
            notes=("Pareto search over real Yosys/ABC recipes; every trial is extracted via "
                   "Yosys/ABC (measurement_kind post_synth_extracted)."),
        ))
    return rows


# ---------------------------------------------------------------------
# HARVEST: gate-relevant artefacts (coverage, power, floorplan, ECO)
# ---------------------------------------------------------------------
def harvest_flow_artifacts(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # B4 coverage
    cov = _load_json(root / "build/coverage/coverage_summary.json")
    if isinstance(cov, dict):
        totals = cov.get("totals") or {}
        values: dict[str, dict[str, Any]] = {}
        for metric in ("line", "branch", "toggle"):
            entry = totals.get(metric) or {}
            if entry.get("pct") is not None:
                values[f"{metric}_pct"] = _num(entry["pct"], "percent",
                                               kind="extract", path=["totals", metric, "pct"])
                values[f"{metric}_hit"] = _num(entry.get("hit"), None,
                                               kind="extract", path=["totals", metric, "hit"])
                values[f"{metric}_total"] = _num(entry.get("total"), None,
                                                 kind="extract",
                                                 path=["totals", metric, "total"])
        if values:
            rows.append(make_row(
                row_id="flow:b4_coverage_verilator",
                section="flow_comparison",
                design="e2m1_mul + sync_fifo",
                pdk="sky130A",
                run_tag="phase-b4",
                tool="neon_verif.py (Verilator COVERAGE=1)",
                flow="b4_coverage",
                values=values,
                measurement_kind=str(cov.get("measurement_kind") or "rtl_coverage"),
                reference_kind="neonsilicon_measured",
                reference_citation=None,
                evidence_path="build/coverage/coverage_summary.json",
                reproduce_command=("COVERAGE=1 python3 -m pytest tb/test_e2m1_mul.py "
                                   "tb/test_sync_fifo.py && python3 tools/neon_verif.py"),
                baseline_kind=None,
            ))
    # B3 vector-driven power / SI / PDNSim artefacts
    vcd = _load_json(root / "build/power_signoff/mxdot_opensta_vcd_power.json")
    if isinstance(vcd, dict):
        rows.append(make_row(
            row_id="flow:b3_vcd_power_mxdot",
            section="flow_comparison",
            design=str(vcd.get("top_module") or "tt_um_neon_mxdot"),
            pdk="sky130A",
            run_tag="m5_9corner_d4",
            tool="neon_vcd_power.py --opensta (OpenSTA read_vcd)",
            flow="b3_vcd_power",
            values={
                "internal_power_mw": _num(vcd.get("internal_power_mw"), "mW",
                                          kind="extract", path=["internal_power_mw"]),
                "switching_power_mw": _num(vcd.get("switching_power_mw"), "mW",
                                           kind="extract", path=["switching_power_mw"]),
                "leakage_power_mw": _num(vcd.get("leakage_power_mw"), "mW",
                                         kind="extract", path=["leakage_power_mw"]),
                "total_power_mw": _num(vcd.get("total_power_mw"), "mW",
                                       kind="extract", path=["total_power_mw"]),
            },
            measurement_kind=str(vcd.get("measurement_kind") or "post_route_extracted"),
            reference_kind="neonsilicon_measured",
            reference_citation=None,
            evidence_path="build/power_signoff/mxdot_opensta_vcd_power.json",
            reproduce_command=("python3 tools/neon_vcd_power.py --opensta --run-dir "
                               "asic/neon_mxdot/runs/m5_9corner_d4 --vcd "
                               "build/power_signoff/mxdot_stimulus.vcd"),
            baseline_kind=None,
            notes=("VCD-annotated extracted power (model opensta_read_vcd); relevant to the "
                   "section 9 ICG-dynamic-power gate once a gpt_oss_top ICG+VCD run exists."),
        ))
    power = _load_json(root / "build/power_signoff/mxdot_power_signoff.json")
    if isinstance(power, dict):
        rows.append(make_row(
            row_id="flow:b3_pdnsim_ir_mxdot",
            section="flow_comparison",
            design=str(power.get("top_module") or "tt_um_neon_mxdot"),
            pdk="sky130A",
            run_tag="m5_9corner_d4",
            tool="neon_power_signoff.py (VCD->OpenSTA->PDNSim->thermal)",
            flow="b3_power_signoff_ir",
            values={
                "ir_drop_budget_pct": _num(power.get("ir_drop_budget_pct"), "percent",
                                           kind="extract", path=["ir_drop_budget_pct"]),
                "ir_drop_worst_v": _num(_path_get(power, ["pdnsim", "worstcase_ir_drop_v"]), "V",
                                        kind="extract",
                                        path=["pdnsim", "worstcase_ir_drop_v"]),
                "ir_drop_pct": _num(_path_get(power, ["pdnsim", "percentage_drop"]), "percent",
                                    kind="extract", path=["pdnsim", "percentage_drop"]),
                "thermal_peak_c": _num(_path_get(power, ["thermal", "peak_temp_c"]), "C",
                                       kind="extract", path=["thermal", "peak_temp_c"]),
                "thermal_converged": _txt(power.get("thermal_converged"), kind="extract",
                                          path=["thermal_converged"]),
            },
            measurement_kind=str(power.get("measurement_kind") or "post_route_extracted"),
            reference_kind="neonsilicon_measured",
            reference_citation=None,
            evidence_path="build/power_signoff/mxdot_power_signoff.json",
            reproduce_command=("python3 tools/neon_power_signoff.py --top tt_um_neon_mxdot "
                               "--run-dir asic/neon_mxdot/runs/m5_9corner_d4"),
            baseline_kind=None,
            notes=("PDNSim percentage_drop is recorded in percent already "
                   "(0.00024 V / 1.8 V = 0.0133% of VDD, artefact rounds to 0.01); the "
                   "section 9 <3% VDD gate is compared against that percent figure."),
        ))
    mcmm = _load_json(root / "build/power_signoff/mxdot_mcmm_si.json")
    if isinstance(mcmm, dict):
        scenarios = mcmm.get("scenarios") or []
        if scenarios:
            wns_max = [s.get("wns_max_ns") for s in scenarios
                       if isinstance(s.get("wns_max_ns"), (int, float))]
            wns_min = [s.get("wns_min_ns") for s in scenarios
                       if isinstance(s.get("wns_min_ns"), (int, float))]
            rows.append(make_row(
                row_id="flow:b3_mcmm_si_mxdot",
                section="flow_comparison",
                design=str(mcmm.get("top_module") or "tt_um_neon_mxdot"),
                pdk="sky130A",
                run_tag="m5_9corner_d4",
                tool="neon_mcmm.py (OpenSTA MCMM + OpenRCX SI)",
                flow="b3_mcmm_si",
                values={
                    "scenarios": _num(len(scenarios), None,
                                      kind="list_agg", list_path=["scenarios"], op="len"),
                    "worst_wns_max_ns": _num(min(wns_max) if wns_max else None, "ns",
                                             kind="list_agg", list_path=["scenarios"],
                                             item_field_path=["wns_max_ns"], op="min"),
                    "worst_wns_min_ns": _num(min(wns_min) if wns_min else None, "ns",
                                             kind="list_agg", list_path=["scenarios"],
                                             item_field_path=["wns_min_ns"], op="min"),
                    "setup_pass_all": _txt(all(s.get("setup_passed") for s in scenarios),
                                           kind="list_agg", list_path=["scenarios"],
                                           item_field_path=["setup_passed"], op="all"),
                    "hold_pass_all": _txt(all(s.get("hold_passed") for s in scenarios),
                                          kind="list_agg", list_path=["scenarios"],
                                          item_field_path=["hold_passed"], op="all"),
                },
                measurement_kind=str(mcmm.get("measurement_kind") or "post_route_extracted"),
                reference_kind="neonsilicon_measured",
                reference_citation=None,
                evidence_path="build/power_signoff/mxdot_mcmm_si.json",
                reproduce_command=("python3 tools/neon_mcmm.py --run-dir "
                                   "asic/neon_mxdot/runs/m5_9corner_d4 --modes func"),
                baseline_kind=None,
                notes=("Per-scenario wns_max_ns / wns_min_ns are the late/early WNS as reported "
                       "by neon_mcmm.py (M5 9-corner MCMM + OpenRCX coupled-SPEF SI model)."),
            ))
    # C3 macro placement: wiremask_bbo vs stock ring (both inside the artefact)
    bench = _load_json(root / "build/floorplan/benchmark_report.json")
    if isinstance(bench, dict):
        for idx, scenario in enumerate(bench.get("scenarios") or []):
            backends = scenario.get("backends") or {}
            ring = backends.get("ring") or {}
            wire = backends.get("wiremask_bbo") or {}
            if not (ring and wire):
                continue
            ring_hpwl = ring.get("netlist_hpwl_um")
            wire_hpwl = wire.get("netlist_hpwl_um")
            pct = (wire_hpwl - ring_hpwl) / abs(ring_hpwl) * 100.0 if ring_hpwl else None
            rows.append(make_row(
                row_id=f"flow:c3_wiremask_{scenario.get('num_macros')}m",
                section="flow_comparison",
                design=str(scenario.get("design_name")),
                pdk="asap7",
                run_tag="phase-c3",
                tool="neon_floorplan.py (ring vs wiremask_bbo)",
                flow="c3_wiremask_bbo",
                values={
                    "ring_hpwl_um": _num(ring_hpwl, "um", kind="extract",
                                         path=["scenarios", idx, "backends", "ring",
                                               "netlist_hpwl_um"]),
                    "wiremask_hpwl_um": _num(wire_hpwl, "um", kind="extract",
                                             path=["scenarios", idx, "backends", "wiremask_bbo",
                                                   "netlist_hpwl_um"]),
                    "hpwl_delta_pct": _num(pct, "percent", kind="pair",
                                           base={"path": "build/floorplan/benchmark_report.json",
                                                 "key": ["scenarios", idx, "backends", "ring",
                                                         "netlist_hpwl_um"]},
                                           opt={"path": "build/floorplan/benchmark_report.json",
                                                "key": ["scenarios", idx, "backends",
                                                        "wiremask_bbo", "netlist_hpwl_um"]},
                                           op="pct_change"),
                },
                measurement_kind=str(bench.get("measurement_kind") or "analytical_proxy"),
                reference_kind="neonsilicon_measured",
                reference_citation=None,
                evidence_path="build/floorplan/benchmark_report.json",
                reproduce_command=("python3 tools/neon_floorplan.py benchmark --backend ring "
                                   "--backend wiremask_bbo"),
                baseline_kind="measured_same_artifact",
                notes=("Analytical RUDY/HPWL macro-placement delta vs the stock perimeter-ring "
                       "baseline (measurement_kind analytical_proxy - NOT a "
                       "post-route-extracted DRC/LVS/antenna number)."),
            ))
    # C4 ECO: in-artefact before/after duals
    eco_path = "build/roadmap_part2_c4/eco/e2m1_mul_asic.eco.json"
    eco = _load_json(root / eco_path)
    if not isinstance(eco, dict):
        eco_path = "build/eco/e2m1_mul_all/e2m1_mul_asic.eco.json"
        eco = _load_json(root / eco_path)
    if isinstance(eco, dict):
        rows.append(make_row(
            row_id="flow:c4_eco_e2m1_mul_asic",
            section="flow_comparison",
            design=str(eco.get("design") or "e2m1_mul_asic"),
            pdk=str(eco.get("pdk") or "gf180mcuD"),
            run_tag="phase-c4",
            tool="neon_eco.py (OpenROAD/OpenDB incremental ECO)",
            flow="c4_incremental_eco",
            values={
                "before_setup_wns_ns": _num((eco.get("before") or {}).get("setup_wns_ns"), "ns",
                                            kind="extract", path=["before", "setup_wns_ns"]),
                "after_setup_wns_ns": _num((eco.get("after") or {}).get("setup_wns_ns"), "ns",
                                           kind="extract", path=["after", "setup_wns_ns"]),
                "before_max_slew_violations": _num(
                    (eco.get("before") or {}).get("max_slew_violations"), None,
                    kind="extract", path=["before", "max_slew_violations"]),
                "after_max_slew_violations": _num(
                    (eco.get("after") or {}).get("max_slew_violations"), None,
                    kind="extract", path=["after", "max_slew_violations"]),
                "leakage_delta_pct": _num((eco.get("delta") or {}).get("leakage_power_pct"),
                                          "percent", kind="extract",
                                          path=["delta", "leakage_power_pct"]),
                "full_pnr_wall_s": _num(eco.get("full_pnr_wall_s"), "s", kind="extract",
                                         path=["full_pnr_wall_s"]),
                "eco_wall_s": _num(eco.get("eco_wall_s"), "s", kind="extract",
                                   path=["eco_wall_s"]),
                "drc_violations": _num(eco.get("drc_violations"), None, kind="extract",
                                       path=["drc_violations"]),
            },
            measurement_kind=str(eco.get("measurement_kind") or "post_route_extracted"),
            reference_kind="neonsilicon_measured",
            reference_citation=None,
            evidence_path=eco_path,
            reproduce_command="python3 tools/neon_scorecard.py --verify --row flow:c4_eco_e2m1_mul_asic",
            baseline_kind="measured_same_artifact",
            notes="Full-PnR runtime is reported when the ECO artifact has a matched baseline.",
        ))
    return rows


# ---------------------------------------------------------------------
# HARVEST: benchmark-suite coverage (6 designs x 4 PDKs)
# ---------------------------------------------------------------------
def harvest_benchmark_coverage(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    suite = _load_json(root / "docs" / "benchmark-suite.json")
    if isinstance(suite, dict):
        summary = suite.get("summary") or {}
        rows.append(make_row(
            row_id="bench:summary",
            section="benchmark_coverage",
            design="(6-design x 4-PDK benchmark matrix)",
            pdk=None,
            run_tag=None,
            tool="neon_bench_suite.py",
            flow="b5_benchmark_suite",
            values={
                "total_pairs": _num(summary.get("total_pairs"), None,
                                    kind="extract", path=["summary", "total_pairs"]),
                "measured_pairs": _num(summary.get("measured_pairs"), None,
                                       kind="extract", path=["summary", "measured_pairs"]),
                "unhardened_pairs": _num(summary.get("unhardened_pairs"), None,
                                         kind="extract", path=["summary", "unhardened_pairs"]),
            },
            measurement_kind=str(suite.get("measurement_kind") or "post_route_extracted"),
            reference_kind="neonsilicon_measured",
            reference_citation=None,
            evidence_path="docs/benchmark-suite.json",
            reproduce_command=("python3 tools/neon_bench_suite.py collect --repo-root . "
                               "-o docs/benchmark-suite.json"),
            notes=("Strict DESIGN_NAME identity matching: asic/weight_dma (weight_dma) and "
                   "asic/neon_mxdot (tt_um_neon_mxdot) are NOT bucketed to different benchmark "
                   "designs. Each measured entry records its run tag and metrics path."),
        ))
        for index, entry in enumerate(suite.get("entries", [])):
            if entry.get("status") != "measured":
                continue
            design, pdk = entry["design"], entry["pdk"]
            fields = ("fmax_mhz", "setup_ws_ns", "hold_ws_ns", "die_area_um2", "drc_errors",
                      "lvs_errors", "antenna_violations")
            rows.append(make_row(
                row_id=f"bench:measured:{design}:{pdk}", section="benchmark_coverage",
                design=design, pdk=pdk, run_tag=entry["run_tag"], run_status="measured",
                tool="OpenROAD" if pdk == "asap7" else "LibreLane / OpenROAD",
                flow="b5_benchmark_suite",
                values={key: _num(entry["ppa"][key], kind="extract",
                                  path=["entries", index, "ppa", key])
                        for key in fields if entry["ppa"][key] is not None},
                measurement_kind=entry["measurement_kind"], reference_kind="neonsilicon_measured",
                reference_citation=None, evidence_path="docs/benchmark-suite.json",
                reproduce_command="python3 tools/neon_bench_suite.py verify --snapshot "
                                  "docs/benchmark-suite.json --evidence-root docs/evidence/b5",
                notes=entry["metrics_path"],
            ))
        # Missing pairs carry no PPA values.
        for design in suite.get("designs") or []:
            name = design.get("name")
            for pdk in ("sky130A", "gf180mcuD", "ihp-sg13g2", "asap7"):
                entry = next((e for e in suite.get("entries") or []
                              if e.get("design") == name and e.get("pdk") == pdk), None)
                if not entry or entry.get("status") == "measured":
                    continue
                rows.append(make_row(
                    row_id=f"bench:unhardened:{name}:{pdk}",
                    section="benchmark_coverage",
                    design=name,
                    pdk=pdk,
                    run_tag=entry.get("run_tag"),
                    tool="LibreLane/OpenROAD (none completed)",
                    flow="b5_benchmark_suite",
                    values={},  # Rule of Iron: nothing measured exists -> nothing claimed
                    measurement_kind="missing",
                    reference_kind="unavailable_no_commercial_license",
                    reference_citation=None,
                    evidence_path="docs/benchmark-suite.json",
                    reproduce_command="python3 tools/neon_bench_suite.py collect --repo-root .",
                    run_status="unhardened",
                    notes=("Benchmark pair present in the manifest but NOT hardened/completed "
                           "in this repo; no numbers exist and none may be invented "
                           "(Rule of Iron)."),
                ))
    return rows


# ---------------------------------------------------------------------
# HARVEST: commercial-reference registry (citations + unavailable rows)
# ---------------------------------------------------------------------
PUBLISHED_CITATIONS: tuple[dict[str, Any], ...] = (
    {
        "row_id": "ref:eth_pulp_yosys_slang",
        "topic": "SystemVerilog synthesis frontend (yosys-slang)",
        "cited_in": ("WORKFLOW_ROADMAP_PT2.md section 10 - 'yosys-slang & pyslang "
                     "(IEEE 1800-2023 SystemVerilog AST & synthesis frontend; ETH Zurich "
                     "PULP VLSI 2025 benchmarks)'"),
        "citation": ("ETH Zurich PULP group, yosys-slang SystemVerilog synthesis frontend, "
                     "VLSI 2025. Benchmarks per NeonSilicon WORKFLOW_ROADMAP_PT2.md section 10 "
                     "(source: ETH Zurich PULP, yosys-slang VLSI 2025)"),
        "supports_flow": "a2_use_slang",
    },
    {
        "row_id": "ref:autodmp_ispd23",
        "topic": "Macro placement (AutoDMP / mixed-size analytical placement + BO)",
        "cited_in": ("WORKFLOW_ROADMAP_PT2.md section 10 - 'AutoDMP (NVlabs/AutoDMP, ISPD "
                     "2023) & DREAMPlace 4.0'"),
        "citation": ("NVlabs AutoDMP, ISPD 2023 benchmark publication. "
                     "Per WORKFLOW_ROADMAP_PT2.md section 10 (source: NVlabs/AutoDMP, "
                     "ISPD 2023)"),
        "supports_flow": "c3_wiremask_bbo",
    },
    {
        "row_id": "ref:wiremask_incremacro",
        "topic": "Macro placement (WireMask-BBO / IncreMacro)",
        "cited_in": ("WORKFLOW_ROADMAP_PT2.md section 10 - 'WireMask-BBO & IncreMacro / "
                     "Hier-RTLMP / DG-RePlAce (ICLR 2026 macro placement benchmarks)'"),
        "citation": ("WireMask-BBO / IncreMacro macro placement, ICLR 2026 macro-placement "
                     "benchmarks. Per WORKFLOW_ROADMAP_PT2.md section 10 (source: ICLR 2026 "
                     "macro placement benchmarks)"),
        "supports_flow": "c3_wiremask_bbo",
    },
    {
        "row_id": "ref:rover_cav23",
        "topic": "Formally verified e-graph datapath rewriting (ROVER)",
        "cited_in": ("WORKFLOW_ROADMAP_PT2.md section 10 - 'ROVER (Coward et al., CAV 2023 - "
                     "verified e-graph RTL datapath optimization)'"),
        "citation": ("Coward et al., verified e-graph RTL datapath optimization (ROVER), CAV "
                     "2023. Per WORKFLOW_ROADMAP_PT2.md section 10 (source: Coward et al., "
                     "CAV 2023)"),
        "supports_flow": "c1_egraph_datapath",
    },
    {
        "row_id": "ref:orfs_agent",
        "topic": "LLM + METRICS2.1 Bayesian closed-loop optimization for ORFS",
        "cited_in": ("WORKFLOW_ROADMAP_PT2.md section 10 - 'ORFS-agent (arXiv:2506.08332 - "
                     "LLM + METRICS2.1 + BO closed-loop flow optimization)'"),
        "citation": ("ORFS-agent, arXiv:2506.08332. Per WORKFLOW_ROADMAP_PT2.md section 10 "
                     "(source: arXiv:2506.08332)"),
        "supports_flow": "(future D2 autotune) - no DSE timing artefact harvested yet",
    },
    {
        "row_id": "ref:circuitnet3",
        "topic": "Multi-modal RTL-to-layout PPA dataset (CircuitNet 3.0)",
        "cited_in": ("WORKFLOW_ROADMAP_PT2.md section 10 - 'CircuitNet 3.0 (ICLR 2026 - "
                     "multi-modal RTL-to-layout PPA dataset)'"),
        "citation": ("CircuitNet 3.0, ICLR 2026. Per WORKFLOW_ROADMAP_PT2.md section 10 "
                     "(source: ICLR 2026)"),
        "supports_flow": "(future D3 ML surrogates) - no surrogate number harvested yet",
    },
)


def harvest_commercial_reference(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pub in PUBLISHED_CITATIONS:
        rows.append(make_row(
            row_id=pub["row_id"],
            section="commercial_reference",
            design=None,
            pdk=None,
            run_tag=None,
            tool="(external literature)",
            flow=str(pub["supports_flow"]),
            values={},  # pure citation anchor: NO numbers claimed from literature
            measurement_kind="missing",
            reference_kind="published_literature",
            reference_citation=pub["citation"],
            evidence_path=_DOCS_REL,
            reproduce_command=(f"grep -n '{pub['row_id']}' "
                               "docs/commercial-reference-scorecard.md"),
            notes=(f"Literature anchor cited in {pub['cited_in']}. No commercial-tool numeric "
                   "comparison is performed (Rule of Iron): this row carries NO fabricated "
                   "numbers - it binds the NeonSilicon flow named in 'flow' to its published "
                   f"methodological lineage. Topic: {pub['topic']}."),
        ))
    # Commercial-tool comparison rows: honest 'no licensed commercial run exists' rows.
    absent = (
        {
            "row_id": "ref:commercial_synth_adp",
            "design": "(commercial synthesis ADP reference)",
            "pdk": "asap7 / sky130A / ihp-sg13g2",
            "tool": "(Synopsys Fusion Compiler / Cadence Genus - no license available)",
            "flow": "synthesis_adp_parity",
            "reproduce": ("python3 tools/neon_scorecard.py --verify --row "
                          "ref:commercial_synth_adp"),
            "notes": ("No commercial EDA license is available in this $0 repo/toolchain - no "
                      "commercial synthesis run exists or is planned. The section 9 gate "
                      "target 'within 5-10% of commercial reference ADP' therefore has NO "
                      "mechanical pass criterion; it stays UNVERIFIED rather than fabricating "
                      "a comparison."),
        },
        {
            "row_id": "ref:commercial_icg_power",
            "design": "(commercial clock-gating power-reduction benchmark)",
            "pdk": None,
            "tool": "(Synopsys DC -gate_clock / Cadence Genus clock gating)",
            "flow": "c1_icg",
            "reproduce": ("python3 tools/neon_scorecard.py --verify --row "
                          "ref:commercial_icg_power"),
            "notes": ("WORKFLOW_ROADMAP_PT2.md section 5 Track B asserts commercial compilers "
                      "cut dynamic power 30-50% via ICG, but that figure is an uncited "
                      "workload-dependent estimate, not a published, citeable reference "
                      "grounded in this repo's PDK/design context. Per the Rule of Iron this "
                      "row stays empty (unavailable_no_commercial_license)."),
        },
        {
            "row_id": "ref:commercial_pnr_macro",
            "design": "(commercial macro placer / hierarchical flow reference)",
            "pdk": None,
            "tool": "(Innovus Mixed-Placer / Fusion Compiler / ICC2)",
            "flow": "c3_wiremask_bbo",
            "reproduce": ("python3 tools/neon_scorecard.py --verify --row "
                          "ref:commercial_pnr_macro"),
            "notes": ("No commercial macro-placement/hierarchical-flow run exists or can be "
                      "licensed. The C3 WireMask-BBO results are compared ONLY against the "
                      "repo's stock ring baseline (measured_same_artifact), never against an "
                      "invented commercial number."),
        },
        {
            "row_id": "ref:commercial_eco_turnaround",
            "design": "(commercial incremental-ECO turnaround reference)",
            "pdk": None,
            "tool": "(Innovus ECO / Fusion Compiler ECO)",
            "flow": "c4_incremental_eco",
            "reproduce": ("python3 tools/neon_scorecard.py --verify --row "
                          "ref:commercial_eco_turnaround"),
            "notes": ("No commercial ECO timing data available; C4 ECO results are recorded "
                      "with their exact source tool and wall-time measured on this workstation "
                      "only."),
        },
    )
    for entry in absent:
        rows.append(make_row(
            row_id=entry["row_id"],
            section="commercial_reference",
            design=entry["design"],
            pdk=entry["pdk"],
            run_tag=None,
            tool=entry["tool"],
            flow=entry["flow"],
            values={},  # Rule of Iron: EMPTY, zero insertion points for fabrication
            measurement_kind="missing",
            reference_kind="unavailable_no_commercial_license",
            reference_citation=None,
            evidence_path=None,
            reproduce_command=entry["reproduce"],
            notes=entry["notes"],
        ))
    return rows


# ---------------------------------------------------------------------
# Exit-criteria gate evaluation (Part 2 section 9)
# ---------------------------------------------------------------------
GATE_DEFS: tuple[dict[str, Any], ...] = (
    {
        "gate_id": "synthesis_adp_parity",
        "name": "Synthesis & Datapath - commercial-reference ADP parity",
        "target": ("Within 5-10% of commercial reference ADP on ASAP7/SKY130/IHP benchmarks "
                   "(USE_SLANG + AO/OA + multi-Vt + ICG + BOiLS/e-graph); >=25% dynamic power "
                   "drop on gpt_oss_top via ICG"),
    },
    {
        "gate_id": "hier_pnr_macro_abstraction",
        "name": "Hierarchical PnR & Macro Placement",
        "target": (".lef/.lib/.gds tile hardening + cluster assembly with 0 DRC, 0 LVS, 0 "
                   "antenna, <1% global-routing overflow on >=16-32 SRAM-macro designs "
                   "(mpl2/WireMask-BBO/AutoDMP)"),
    },
    {
        "gate_id": "signoff_14gate_cockpit",
        "name": "Signoff Confidence (14-gate cockpit)",
        "target": ("0 setup/hold/slew/cap/fanout violations across all PVTxRC corners & modes, "
                   "0 SDC check_timing errors, 0 CDC/RDC, 100% post-route LEC, min/max SDF "
                   "GLS pass, SI crosstalk clean, vector-driven PDNSim IR drop <3% VDD + "
                   "hotspot thermal limit"),
    },
    {
        "gate_id": "verification_coverage_dft",
        "name": "Verification & Testability (DFT)",
        "target": (">=95% merged line/toggle coverage on signoff blocks; >98% stuck-at fault "
                   "coverage via scan stitching + SAT-ATPG; verified AutoMBIST on all SRAM "
                   "macros"),
    },
    {
        "gate_id": "eco_turnaround_autotune",
        "name": "Turnaround Time & Autonomy",
        "target": ("Incremental .odb ECO closes late fixes in <10% of full PnR time; "
                   "ORFS-agent + BO DSE finds Pareto-optimal post-route PPA within <=24h"),
    },
)


def evaluate_gates(rows: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    by_id = {r["row_id"]: r for r in rows}

    def finding(gate_id: str, status: str, note: str, evidence: list[str],
                reference_kind: str) -> dict[str, Any]:
        gate = next(g for g in GATE_DEFS if g["gate_id"] == gate_id)
        return make_row(
            row_id=f"gate:{gate_id}",
            section="exit_criteria",
            design=gate["name"],
            pdk=None,
            run_tag=None,
            tool="neon_scorecard.py gate evaluator",
            flow="exit_criteria_part2_s9",
            values={},  # gate rows are evaluations, not measured numbers
            measurement_kind="derived",
            reference_kind=reference_kind,
            reference_citation=None,
            evidence_path=None,
            reproduce_command=f"python3 tools/neon_scorecard.py --verify --row gate:{gate_id}",
            notes=note,
            gate_status=status,
            gate_target=gate["target"],
            evaluates_rows=evidence,
        )

    findings: list[dict[str, Any]] = []

    # --- Synthesis & datapath --------------------------------------------
    has_c1 = any(r["row_id"].startswith(("flow:c1_synth_opt", "flow:c1_icg"))
                 for r in rows)
    findings.append(finding(
        "synthesis_adp_parity",
        "PARTIAL_HAS_REPO_DATA_UNVERIFIED_VS_COMMERCIAL" if has_c1 else "NOT_MET",
        ("USE_SLANG + multi-recipe Yosys/ABC search + e-graph datapath + ICG data gathered on "
         "real SKY130 runs (flow:c1_*), but the only numerical gate - within 5-10% of "
         "COMMERCIAL reference ADP - has no licensed commercial reference to measure against; "
         "see ref:commercial_synth_adp. " +
         ("The GPT-OSS power comparison is a post-synthesis estimate on a two-layer trace."
          if "flow:c1_icg_gpt_oss_power" in by_id else "GPT-OSS power evidence is missing.")),
        ["flow:c1_icg_vec_add_fp32", "flow:c1_datapath_cs3", "flow:b3_vcd_power_mxdot",
         *(["flow:c1_icg_gpt_oss_power"] if "flow:c1_icg_gpt_oss_power" in by_id else []),
         "ref:commercial_synth_adp", "ref:commercial_icg_power"],
        "unavailable_no_commercial_license",
    ))

    # --- Hierarchical PnR -------------------------------------------------
    hier_rows = [r for r in rows if r["row_id"].startswith("hier:")]
    findings.append(finding(
        "hier_pnr_macro_abstraction",
        "PARTIAL_HAS_REPO_DATA_UNVERIFIED_VS_COMMERCIAL" if hier_rows else "NOT_MET",
        ("Leaf macro hardening (C2) reaches 0 DRC + verified .lef/.lib on e2m1_mul_asic "
         "(sky130A) and a 2-macro parent cluster STA read-back, but the >=16-32 SRAM-macro "
         "cluster target has ZERO physical runs so far: the only 16/32-macro evidence in "
         "build/floorplan/benchmark_report.json is analytical_proxy HPWL/RUDY - not "
         "post-route-extracted DRC/LVS/antenna. SRAM-macro-cluster DRC/LVS/antenna/overflow "
         "checks therefore remain UNVERIFIED, not fabricated clean."),
        [r["row_id"] for r in hier_rows] + ["flow:c3_wiremask_16m", "flow:c3_wiremask_32m"],
        "neonsilicon_measured",
    ))

    # --- Signoff 14-gate cockpit ------------------------------------------
    signoff_runs = [r for r in rows
                    if r["section"] == "neon_runs" and r["values"].get("setup_ws_ns")]
    clean_runs: list[str] = []
    dirty_runs: list[tuple[str, list[str]]] = []
    for r in signoff_runs:
        v = r["values"]
        issues: list[str] = []
        ws = (v.get("setup_ws_ns") or {}).get("value")
        hold = (v.get("hold_ws_ns") or {}).get("value")
        if isinstance(ws, (int, float)) and not isinstance(ws, bool) and ws < 0:
            issues.append(f"setup_ws {ws}")
        if isinstance(hold, (int, float)) and not isinstance(hold, bool) and hold < 0:
            issues.append(f"hold_ws {hold}")
        for name in ("max_slew_violations", "max_cap_violations", "max_fanout_violations",
                     "drc_errors", "lvs_errors", "antenna_violations"):
            val = (v.get(name) or {}).get("value")
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                issues.append(f"{name} {val}")
        if issues:
            dirty_runs.append((r["row_id"], issues))
        else:
            clean_runs.append(r["row_id"])
    findings.append(finding(
        "signoff_14gate_cockpit",
        "FAIL" if dirty_runs else ("PASS" if clean_runs else "NOT_MET"),
        (f"Evaluated against post-route on-disk METRICS2.1 across {len(signoff_runs)} harvested "
         f"runs: {len(clean_runs)} clean ({', '.join(clean_runs) or 'none'}) and "
         f"{len(dirty_runs)} with live violations (e.g. "
         + "; ".join(f"{rid}: " + ", ".join(iss[:3]) for rid, iss in dirty_runs[:3])
         + "). Gates beyond on-disk METRICS2.1 (CDC/RDC, SDC lint, LEC across all blocks, "
           "SDF GLS min+max, SI clean, PDNSim IR<3%) are recorded in "
           "tools/neon_signoff.py's own 14-gate scorecard and are MISSING here when no "
           "evidence artefact exists - this evaluator never infers pass where the repo has "
           "not recorded it."),
        ["run:*", "signoff:*", "flow:b3_mcmm_si_mxdot", "flow:b3_pdnsim_ir_mxdot"],
        "neonsilicon_measured",
    ))

    # --- Verification & DFT ---------------------------------------------
    cov_row = by_id.get("flow:b4_coverage_verilator")
    cov_toggle = (((cov_row or {}).get("values", {}) or {}).get("toggle_pct") or {}).get("value")
    findings.append(finding(
        "verification_coverage_dft",
        "PARTIAL_HAS_REPO_DATA_UNVERIFIED_VS_COMMERCIAL",
        (f"Historical two-block Verilator batch: {cov_toggle}% toggle coverage. "
         "The roadmap records additional RTL coverage, scan ATPG and SRAM model MBIST runs. "
         "Inventory-wide verification and physical SRAM MBIST remain open."),
        ["flow:b4_coverage_verilator"],
        "neonsilicon_measured",
    ))

    # --- Turnaround & autonomy -------------------------------------------
    eco_row = by_id.get("flow:c4_eco_e2m1_mul_asic")
    eco_values = (eco_row or {}).get("values", {})
    eco_wall = eco_values.get("eco_wall_s", {}).get("value")
    full_wall = eco_values.get("full_pnr_wall_s", {}).get("value")
    ratio = eco_wall / full_wall if eco_wall is not None and full_wall and full_wall > 0 else None
    if ratio is None:
        turnaround_status = "UNVERIFIED_PREREQ_MISSING"
        turnaround_note = f"Incremental ECO wall time: {eco_wall}s. A matched full-PnR runtime is missing."
    else:
        turnaround_status = "FAIL" if ratio >= 0.1 else "PARTIAL"
        turnaround_note = f"Incremental ECO took {eco_wall}s versus {full_wall}s full PnR ({ratio:.2%})."
    findings.append(finding(
        "eco_turnaround_autotune",
        turnaround_status,
        turnaround_note + " A bounded real post-route Pareto search remains unverified.",
        ["flow:c4_eco_e2m1_mul_asic", "ref:commercial_eco_turnaround"],
        "neonsilicon_measured",
    ))
    return findings


# ---------------------------------------------------------------------
# Aggregation entry point
# ---------------------------------------------------------------------
def harvest(repo_root: Path | None = None) -> dict[str, Any]:
    root = (repo_root or _default_repo_root()).resolve()
    rows: list[dict[str, Any]] = []
    rows.extend(harvest_neon_runs(root))
    rows.extend(harvest_hier_pnr(root))
    rows.extend(harvest_asap7_and_doc_locked(root))
    rows.extend(harvest_flow_artifacts(root))
    rows.extend(harvest_benchmark_coverage(root))
    rows.extend(harvest_commercial_reference(root))
    rows.extend(evaluate_gates(rows, root))
    section_order = {s: i for i, s in enumerate(SECTIONS)}
    rows.sort(key=lambda r: (section_order.get(r["section"], 99), r["row_id"]))
    gitinfo = _git_rev(root)
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": gitinfo.get("rev"),
        "git_dirty": gitinfo.get("dirty"),
        "honesty_policy": {
            "rule_of_iron": ("ZERO fabricated commercial-tool numbers: every commercial "
                             "reference row is either a cited published_literature anchor or "
                             "an empty unavailable_no_commercial_license row."),
            "measurement_kinds": list(MEASUREMENT_KINDS),
            "reference_kinds": list(REFERENCE_KINDS),
        },
        "rows": rows,
        "summary": _summarize(rows),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total_rows": len(rows),
        "neon_run_rows": sum(1 for r in rows if r["section"] == "neon_runs"),
        "flow_comparison_rows": sum(1 for r in rows if r["section"] == "flow_comparison"),
        "commercial_reference_rows": sum(
            1 for r in rows if r["section"] == "commercial_reference"),
        "exit_criteria_rows": sum(1 for r in rows if r["section"] == "exit_criteria"),
        "benchmark_rows": sum(1 for r in rows if r["section"] == "benchmark_coverage"),
        "measured_rows_neonsilicon": sum(
            1 for r in rows if r["reference_kind"] == "neonsilicon_measured"),
        "measured_rows_baseline_tagged": sum(
            1 for r in rows if r["reference_kind"] == "measured_with_repo_baseline_tag"),
        "published_literature_rows": sum(
            1 for r in rows if r["reference_kind"] == "published_literature"),
        "unavailable_commercial_rows": sum(
            1 for r in rows if r["reference_kind"] == _ABSENT_REFERENCE_KIND),
    }


# ---------------------------------------------------------------------
# Honesty validator - nothing may violate the Rule of Iron
# ---------------------------------------------------------------------
def validate_snapshot(snapshot: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for row in snapshot.get("rows", []):
        rid = row.get("row_id", "<missing row_id>")
        if rid in seen:
            errors.append(f"duplicate row_id {rid!r}")
        seen.add(rid)

        if row.get("section") not in SECTIONS:
            errors.append(f"{rid}: invalid section {row.get('section')!r}")
        mk = row.get("measurement_kind")
        if mk not in MEASUREMENT_KINDS:
            errors.append(f"{rid}: invalid/missing measurement_kind {mk!r}")
        rk = row.get("reference_kind")
        if rk not in REFERENCE_KINDS:
            errors.append(f"{rid}: invalid/missing reference_kind {rk!r}")
        if not (row.get("reproduce_command") or "").strip():
            errors.append(f"{rid}: reproduce_command must be non-empty")

        values = row.get("values")
        if not isinstance(values, dict):
            errors.append(f"{rid}: values must be a dict")
            values = {}

        # every claimed cell must carry a registered verification engine
        for key, cell in values.items():
            if not isinstance(cell, dict) or "value" not in cell:
                errors.append(f"{rid}: value cell {key!r} must be a dict with a 'value' key")
                continue
            if cell.get("value") is not None:
                kind = (cell.get("verify") or {}).get("kind")
                if kind not in _CELL_VERIFIERS:
                    errors.append(
                        f"{rid}: measured value {key!r} must declare a verify kind in "
                        f"{sorted(_CELL_VERIFIERS)} (got {kind!r})")

        if rk == "published_literature":
            if not row.get("reference_citation"):
                errors.append(f"{rid}: published_literature row must carry reference_citation")
            if values:
                errors.append(f"{rid}: published_literature rows are citation anchors and must "
                              f"not carry values (found {sorted(values)})")
        elif rk == _ABSENT_REFERENCE_KIND:
            if values:
                errors.append(f"{rid}: unavailable_no_commercial_license row must not carry "
                              f"any values (found {sorted(values)})")
            if row.get("reference_citation"):
                errors.append(f"{rid}: unavailable_no_commercial_license row must not claim "
                              f"a reference_citation (no run, no citation)")
        elif rk in _MEASURED_REFERENCE_KINDS:
            if row.get("section") == "exit_criteria":
                if not row.get("gate_status"):
                    errors.append(f"{rid}: exit_criteria row must declare gate_status")
            elif not values:
                errors.append(f"{rid}: measured row must carry at least one value")
            if values and not row.get("evidence_path"):
                errors.append(f"{rid}: row with measured values must declare evidence_path")
    return errors


# ---------------------------------------------------------------------
# Number re-extraction / staleness verifier
# ---------------------------------------------------------------------
def verify_row_values(snapshot: dict[str, Any], repo_root: Path) -> list[str]:
    errors: list[str] = []
    root = repo_root.resolve()
    for row in snapshot.get("rows", []):
        rid = row["row_id"]
        if row.get("reference_kind") == _ABSENT_REFERENCE_KIND:
            continue  # Rule of Iron: empty values already validated; nothing to extract
        source_rel = row.get("evidence_path")
        src_data = None
        if source_rel and source_rel.endswith(".json") and ", " not in source_rel:
            src_data = _load_json(root / source_rel)
        src = {"_data": src_data, "_path": source_rel, "_row_id": rid}
        for key, cell in (row.get("values") or {}).items():
            if not isinstance(cell, dict):
                continue
            verify = cell.get("verify")
            if not verify:
                continue
            kind = verify.get("kind")
            fn = _CELL_VERIFIERS.get(kind)
            if fn is None:
                errors.append(f"{rid}.{key}: unknown verify kind {kind!r}")
                continue
            actual, err = fn(src, verify, root)
            if err:
                errors.append(f"{rid}.{key}: verify error: {err}")
                continue
            claimed = cell.get("value")
            if kind == "doc_contains":
                continue  # literal-presence verification ran above
            if claimed is None:
                if actual is not None:
                    errors.append(f"{rid}.{key}: stale/claimed-null value: source extract "
                                  f"yields {actual!r}")
                continue
            if isinstance(claimed, bool) or isinstance(actual, bool):
                if bool(claimed) != bool(actual):
                    errors.append(f"{rid}.{key}: stale value: claimed {claimed!r} "
                                  f"!= actual {actual!r}")
            elif isinstance(claimed, (int, float)) and isinstance(actual, (int, float)):
                if not math.isclose(float(claimed), float(actual),
                                    rel_tol=1e-3, abs_tol=1e-6):
                    errors.append(f"{rid}.{key}: stale numeric: claimed {claimed!r} "
                                  f"!= actual {actual!r}")
            elif claimed != actual:
                errors.append(f"{rid}.{key}: stale value: claimed {claimed!r} "
                              f"!= actual {actual!r}")
        if source_rel and ", " not in source_rel and not (root / source_rel).is_file():
            errors.append(f"{rid}: evidence_path missing on disk: {source_rel}")
    return errors


# ---------------------------------------------------------------------
# Markdown rendering (deterministic: no volatile fields)
# ---------------------------------------------------------------------
def _fmt_value(cell: dict[str, Any]) -> str:
    val = (cell or {}).get("value")
    unit = (cell or {}).get("unit") or ""
    if val is None:
        return "n/a"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, float):
        return f"{val:.4f}{'' if not unit else ' ' + unit}"
    return f"{val}{' ' + unit if unit else ''}"


def render_markdown(snapshot: dict[str, Any], max_lines: int = 2000) -> str:
    lines: list[str] = []
    rows = snapshot.get("rows", [])
    summary = snapshot.get("summary", {})

    def line(text: str = "") -> None:
        lines.append(text)

    def table(headers: list[str], body: list[list[str]]) -> None:
        line("| " + " | ".join(headers) + " |")
        line("|" + "|".join([" --- "] * len(headers)) + "|")
        for row in body:
            line("| " + " | ".join(row) + " |")
        line()

    line("# NeonSilicon Commercial-Reference Scorecard")
    line()
    line("_Generated by `python3 tools/neon_scorecard.py` (schema "
         f"{SCHEMA_NAME} v{SCHEMA_VERSION}). Refresh with the same command; verify every "
         "number with `python3 tools/neon_scorecard.py --verify` (exit 0 = all claimed "
         "values re-extract exactly from their on-disk sources)._")
    line()
    line("## Honesty policy (Rule of Iron)")
    line()
    line("- `reference_kind: published_literature` - external published source, always "
         "cited; registry rows carry no numbers here (nothing invented).")
    line("- `reference_kind: neonsilicon_measured` - value harvested from a real "
         "NeonSilicon on-disk artefact, re-extractable via its `verify` entry.")
    line("- `reference_kind: measured_with_repo_baseline_tag` - real measured delta whose "
         "provenance is tracked in the roadmap execution record (baseline runs removed from "
         "disk or a synchronous dual) rather than in a JSON artefact; values are "
         "`doc_contains`-verified against the cited roadmap evidence.")
    line("- `reference_kind: unavailable_no_commercial_license` - commercial comparison "
         "row with no commercial run; **must be empty** - not a zero, not a range.")
    line()
    line(f"Rows harvested: **{summary.get('total_rows', len(rows))}** "
         f"(neon_runs={summary.get('neon_run_rows')}, "
         f"flow_comparison={summary.get('flow_comparison_rows')}, "
         f"exit_criteria={summary.get('exit_criteria_rows')}, "
         f"commercial_reference={summary.get('commercial_reference_rows')}, "
         f"benchmark_coverage={summary.get('benchmark_rows')}).")
    line()

    # ---- 1: NeonSilicon run rows ----------------------------------------
    line("## 1. NeonSilicon measured runs (post-route / signoff)")
    body: list[list[str]] = []
    for r in [r for r in rows if r["section"] == "neon_runs"]:
        v = r["values"]
        body.append([
            r["row_id"], r.get("design") or "", r.get("pdk") or "", r.get("run_tag") or "",
            r.get("flow") or "",
            _fmt_value(v.get("fmax_mhz", {})), _fmt_value(v.get("setup_ws_ns", {})),
            _fmt_value(v.get("hold_ws_ns", {})), _fmt_value(v.get("die_area_um2", {})),
            _fmt_value(v.get("power_total_w", {})), _fmt_value(v.get("drc_errors", {})),
            _fmt_value(v.get("lvs_errors", {})), _fmt_value(v.get("antenna_violations", {})),
            r["measurement_kind"], r["reference_kind"], r["evidence_path"] or "",
        ])
    table(["row_id", "design", "pdk", "run_tag", "flow", "fmax_mhz", "setup_ws_ns",
           "hold_ws_ns", "die_area_um2", "power_total_w", "drc", "lvs", "antenna",
           "measurement_kind", "reference_kind", "evidence_path"], body)

    # ---- 2: Exit-criteria gates -----------------------------------------
    line("## 2. Part 2 section 9 Commercial-Parity Exit Criteria - gate evaluation")
    body = []
    for r in [r for r in rows if r["section"] == "exit_criteria"]:
        body.append([
            r["row_id"],
            (r.get("gate_target") or "")[:240],
            r.get("gate_status") or "",
            ", ".join((r.get("evaluates_rows") or [])[:6]),
            r["reference_kind"],
        ])
    table(["row_id", "target", "status", "evaluates rows", "reference_kind"], body)
    line("**Gate statuses:** `PASS` = target met on real harvested data. "
         "`PARTIAL_HAS_REPO_DATA_UNVERIFIED_VS_COMMERCIAL` = real repo flow exists and is "
         "measured, but the numeric pass criterion depends on a commercial reference that "
         "does not exist here. `NOT_MET` = measurable requirement is unmet on real data "
         "(not fabricated). `UNVERIFIED_PREREQ_MISSING` = prerequisite baseline recording "
         "is missing.")
    line()

    # ---- 3: flow comparison rows ----------------------------------------
    line("## 3. NeonSilicon Part 2 flows vs stock LibreLane/ORFS baselines + commercial references")
    body = []
    for r in [r for r in rows if r["section"] == "flow_comparison"]:
        key_vals = "; ".join(
            f"{k}={_fmt_value(c)}"
            for k, c in r["values"].items())
        body.append([
            r["row_id"], r.get("flow") or "", r.get("tool") or "",
            r.get("baseline_kind") or "n/a",
            key_vals[:320], r["measurement_kind"], r["reference_kind"],
            (r.get("reference_citation") or (r.get("evidence_path") or ""))[:120],
        ])
    table(["row_id", "flow", "tool", "baseline_kind", "measured deltas (from artefact)",
           "measurement_kind", "reference_kind", "citation / evidence"], body)

    if any(r["row_id"] == "flow:c1_icg_gpt_oss_power" for r in rows):
        line("GPT-OSS dynamic power includes internal and switching power. OpenSTA used "
             "the same two-layer RTL trace at 100 MHz for both mapped netlists. "
             "Activity outside the annotated pins is estimated. No routed parasitics "
             "or physical clock tree are included. See [measurement details](evidence/c1/README.md).")
        line()

    # ---- 4: commercial reference registry --------------------------------
    line("## 4. Commercial-reference registry")
    body = []
    for r in [r for r in rows if r["section"] == "commercial_reference"]:
        body.append([
            r["row_id"], r.get("flow") or "", r["reference_kind"],
            (r.get("reference_citation") or "(none - see notes)")[:320],
            (r.get("notes") or "")[:220],
        ])
    table(["row_id", "supports_flow", "reference_kind", "citation", "note"], body)
    line("**Rule of Iron audited rows:** every published_literature row carries an explicit "
         "paper/source citation; every commercial comparison row without a licence is "
         "`unavailable_no_commercial_license` and holds no values.")
    line()

    # ---- 5: benchmark coverage ------------------------------------------
    line("## 5. Benchmark-suite coverage (6 designs x 4 PDKs)")
    bench_rows = [r for r in rows if r["section"] == "benchmark_coverage"]
    summary_row = next((r for r in bench_rows if r["row_id"] == "bench:summary"), None)
    if summary_row:
        v = summary_row["values"]
        line(f"Benchmark matrix: **{_fmt_value(v.get('total_pairs', {}))} pairs**, "
             f"**{_fmt_value(v.get('measured_pairs', {}))} measured**, "
             f"**{_fmt_value(v.get('unhardened_pairs', {}))} unhardened** (honest empty "
             "rows, zero PPA fabricated).")
        line()
    measured = [r for r in bench_rows if r["row_id"].startswith("bench:measured:")]
    unhard = [r for r in bench_rows if r["row_id"].startswith("bench:unhardened:")]
    if measured:
        def timing_met(row):
            slacks = [row["values"].get(key, {}).get("value")
                      for key in ("setup_ws_ns", "hold_ws_ns")]
            return all(isinstance(s, (int, float)) and s >= 0 for s in slacks)

        line("The timing column counts extracted runs with nonnegative setup and hold "
             "slack. Missing slack does not qualify. Physical checks are listed separately.")
        line()
        coverage = []
        for pdk in sorted({r["pdk"] for r in measured + unhard}) + [None]:
            group = [r for r in measured if pdk is None or r["pdk"] == pdk]
            missing = sum(pdk is None or r["pdk"] == pdk for r in unhard)
            extracted = [r for r in group if r["measurement_kind"] == "post_route_extracted"]
            coverage.append([pdk or "Total", str(len(group) + missing), str(len(group)),
                             str(len(extracted)), str(sum(map(timing_met, extracted))), str(missing)])
        table(["PDK", "Pairs", "Measured", "Extracted", "Timing met", "Missing"], coverage)
        line("ASAP7 Fmax uses the TT timing report. LibreLane Fmax uses the run clock "
             "period and worst setup slack. Slack includes all reported corners. "
             "A measured run can fail timing. See [reproduction instructions](evidence/b5/README.md).")
        line()
        table(["design", "pdk", "run", "Fmax (MHz)", "setup (ns)", "hold (ns)",
               "die (µm²)", "DRC", "LVS", "antenna"],
              [[r["design"], r["pdk"], r["run_tag"]] +
               [_fmt_value(r["values"].get(k, {})) for k in
                ("fmax_mhz", "setup_ws_ns", "hold_ws_ns", "die_area_um2",
                 "drc_errors", "lvs_errors", "antenna_violations")] for r in measured])
    if unhard:
        body = [[r["row_id"], r.get("design") or "", r.get("pdk") or "",
                 r.get("run_status") or "", r["measurement_kind"], r["reference_kind"]]
                for r in unhard]
        table(["row_id", "design", "pdk", "run_status", "measurement_kind",
               "reference_kind"], body)

    line("---")
    line()
    line("_Any claimed number in this document can be independently re-checked against its "
         "source artefact with `python3 tools/neon_scorecard.py --verify`; stale or "
         "mismatched data exits non-zero._")

    rendered_lines = lines[:max_lines] if max_lines and len(lines) > max_lines else lines
    return "\n".join(rendered_lines) + "\n"


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def _rows_by_id(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["row_id"]: r for r in snapshot.get("rows", [])}


def verify_cli(repo_root: Path, row_filter: str | None = None,
               markdown_path: Path | None = None) -> tuple[int, list[str]]:
    """Harvest fresh data, validate honesty policy, re-extract every claimed
    number, and compare the on-disk Markdown against a fresh render."""
    snapshot = harvest(repo_root)
    errors = validate_snapshot(snapshot)
    errors.extend(verify_row_values(snapshot, repo_root))

    if row_filter:
        errors = [e for e in errors if e.startswith(row_filter)]
        if not errors and row_filter not in _rows_by_id(snapshot):
            errors = [f"row {row_filter!r} not found in fresh harvest"]
    else:
        md_path = markdown_path or (repo_root / "docs" / "commercial-reference-scorecard.md")
        if not md_path.is_file():
            errors.append(f"missing generated markdown: {md_path}")
        else:
            fresh_md = render_markdown(snapshot)
            on_disk = md_path.read_text(encoding="utf-8")
            if on_disk != fresh_md:
                errors.append(
                    "docs/commercial-reference-scorecard.md is STALE (does not match a fresh "
                    "render of current on-disk data) - re-run "
                    "`python3 tools/neon_scorecard.py` to regenerate")
    return (1 if errors else 0), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neon_scorecard.py",
        description=("Reproducible commercial-reference scorecard (Part 2 Phase D5). "
                     "Harvests real NeonSilicon physical runs, evaluates Part 2 section 9 "
                     "exit-criteria gates, compares Part 2 flows vs stock LibreLane/ORFS "
                     "baselines and cited published commercial references; emits "
                     "scorecard.json + Markdown."))
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="Repository root (default: auto-detect).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory for scorecard.json (default: <root>/build).")
    parser.add_argument("--scorecard", type=Path, default=None,
                        help="Explicit scorecard JSON output path.")
    parser.add_argument("--markdown", type=Path, default=None,
                        help="Explicit Markdown output path (write and verify).")
    parser.add_argument("--verify", action="store_true",
                        help="Verify mode: re-extract every claimed number against its "
                             "on-disk source, enforce honesty policy, check Markdown "
                             "freshness; exit non-zero on stale/mismatched data.")
    parser.add_argument("--row", type=str, default=None,
                        help="With --verify: restrict verification to a single row_id.")
    parser.add_argument("--max-md-lines", type=int, default=2000,
                        help="Max lines in generated Markdown (default 2000).")
    parser.add_argument("--print-summary", action="store_true",
                        help="Print harvest summary JSON to stdout.")
    args = parser.parse_args(argv)

    root = (args.repo_root or _default_repo_root()).resolve()

    if args.verify:
        code, errors = verify_cli(root, args.row, args.markdown)
        if errors:
            print(f"NEON_SCORECARD: VERIFY FAILED ({len(errors)} issue(s)):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
        else:
            scope = (f"row {args.row}" if args.row
                     else "all claimed values + markdown freshness")
            print(f"NEON_SCORECARD: VERIFY PASS ({scope})")
        return code

    snapshot = harvest(root)
    errors = validate_snapshot(snapshot)
    if errors:
        print("NEON_SCORECARD: harvest violates honesty policy:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 2

    out_dir = (args.output_dir or (root / "build")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    scorecard_path = (args.scorecard or out_dir / "scorecard.json").resolve()
    md_path = (args.markdown or (root / "docs" / "commercial-reference-scorecard.md")).resolve()
    md_path.parent.mkdir(parents=True, exist_ok=True)

    scorecard_path.write_text(json.dumps(snapshot, indent=2, sort_keys=False) + "\n",
                              encoding="utf-8")
    md_path.write_text(render_markdown(snapshot, max_lines=args.max_md_lines),
                       encoding="utf-8")

    print(f"NEON_SCORECARD: wrote {scorecard_path}")
    print(f"NEON_SCORECARD: wrote {md_path}")
    if args.print_summary:
        print(json.dumps(snapshot["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
