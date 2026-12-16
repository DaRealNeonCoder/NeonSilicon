#!/usr/bin/env python3
"""Unified commercial signoff cockpit & METRICS2.1 backbone (Part 2, A3).

Single machine-readable signoff scorecard + offline HTML report that gates a
tapeout candidate on the 14 hard commercial signoff checks from
``docs/WORKFLOW_ROADMAP_PT2.md`` (Track D3 / Phase A3).

Design rules:
  * Never report PASS without evidence.  Every gate is PASS / FAIL / SKIPPED /
    MISSING, and MISSING gates are surfaced in the overall status
    (PASS vs FAIL vs INCOMPLETE).
  * Every emitted record declares ``measurement_kind`` using exactly one of
    ``analytical_proxy``, ``ml_surrogate``, ``pre_route_estimate`` or
    ``post_route_extracted`` so proxies are never confused with extracted
    post-route silicon.
  * Reuse ``tools/neon_pnr_report.py`` parsers (``parse_librelane_metrics``,
    ``parse_pnr_summary``, ``parse_sta_report``) instead of duplicating log
    parsing.  ``tools/neon_lint_cdc.py`` (owned by a parallel agent) is only
    imported lazily and optionally; absence never breaks this tool.
"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

try:
    from tools import neon_pnr_report
except ImportError:  # pragma: no cover - direct script execution
    import neon_pnr_report  # type: ignore[no-redef]


MEASUREMENT_KINDS = (
    "analytical_proxy",
    "ml_surrogate",
    "pre_route_estimate",
    "post_route_extracted",
)
GATE_STATUSES = ("PASS", "FAIL", "SKIPPED", "MISSING")
OVERALL_STATUSES = ("PASS", "FAIL", "INCOMPLETE")

# Ordered 14-gate checklist (number, id, display name).
GATE_SPECS: tuple[tuple[int, str, str], ...] = (
    (1, "rtl_lint", "RTL Lint"),
    (2, "cdc_rdc", "Static CDC / RDC"),
    (3, "sdc_check_timing", "SDC check_timing"),
    (4, "functional_coverage", "Functional + Coverage Verification"),
    (5, "formal_sby", "Formal Unit Properties (sby)"),
    (6, "post_route_lec", "Post-Route Formal LEC"),
    (7, "mcmm_timing", "Multi-Corner Setup/Hold STA"),
    (8, "drv_signoff", "Electrical DRV Signoff"),
    (9, "si_crosstalk", "SI / Crosstalk"),
    (10, "sdf_gls", "SDF Timing-Annotated GLS"),
    (11, "physical_drc", "Physical DRC"),
    (12, "lvs_antenna", "LVS + Antenna"),
    (13, "pdn_ir_drop", "Power Grid Continuity & IR Drop"),
    (14, "dft_mbist", "DFT / MBIST"),
)

_LIBRELANE_PREFIXES = (
    "timing__",
    "design__",
    "route__",
    "power__",
    "antenna__",
    "ir__",
    "magic__",
    "klayout__",
    "global_route__",
    "clock__",
    "synthesis__",
    "flow__",
)


# ---------------------------------------------------------------------------
# Small numeric / conversion helpers
# ---------------------------------------------------------------------------


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        try:
            num = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return num if math.isfinite(num) else None


def _to_int(value: Any) -> int | None:
    num = _to_float(value)
    return int(round(num)) if num is not None else None


def _check_numeric(value: Any) -> bool:
    """Return True when value is a finite numeric value (not bool/NaN/Inf)."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _present(data: dict[str, Any], *keys: str) -> bool:
    return any(k in data and data[k] is not None for k in keys)


def _get(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def _unwrap_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """If a wrapper dict has a nested metrics object, still look in both."""
    return payload


# ---------------------------------------------------------------------------
# METRICS2.1 validation / normalization
# ---------------------------------------------------------------------------


def _infer_measurement_kind(payload: dict[str, Any], source_format: str) -> str:
    has_route = any(
        key in payload
        for key in (
            "route__drc_errors",
            "route__wirelength",
            "route__wirelength__estimated",
            "magic__drc_error__count",
            "klayout__drc_error__count",
            "design_powergrid__drop__worst",
            "antenna__violating__nets",
        )
    )
    if source_format in ("librelane_flat", "metrics21") and has_route:
        return "post_route_extracted"
    return "pre_route_estimate"


def _extract_corners(
    payload: dict[str, Any], errors: list[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, int]]]:
    corner_map = {
        "timing__setup__ws": "setup_ws_ns",
        "timing__setup__wns": "setup_wns_ns",
        "timing__setup__tns": "setup_tns_ns",
        "timing__setup_vio__count": "setup_violations",
        "timing__setup_r2r_vio__count": "setup_r2r_violations",
        "timing__hold__ws": "hold_ws_ns",
        "timing__hold__wns": "hold_wns_ns",
        "timing__hold__tns": "hold_tns_ns",
        "timing__hold_vio__count": "hold_violations",
        "timing__hold_r2r_vio__count": "hold_r2r_violations",
        "design__max_slew_violation__count": "max_slew_violations",
        "design__max_cap_violation__count": "max_cap_violations",
        "design__max_fanout_violation__count": "max_fanout_violations",
        "clock__skew__worst_setup": "clock_skew_setup_ns",
        "clock__skew__worst_hold": "clock_skew_hold_ns",
    }
    corners: dict[str, dict[str, Any]] = {}
    drv_per_corner: dict[str, dict[str, int]] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or "__corner:" not in key:
            continue
        base, corner = key.split("__corner:", 1)
        field = corner_map.get(base)
        if field is None:
            continue
        if value is None:
            continue
        if not _check_numeric(value):
            errors.append(f"corner metric '{key}' is not a finite number: {value!r}")
            continue
        entry = corners.setdefault(corner, {})
        entry[field] = _to_int(value) if field.endswith("violations") else _to_float(value)
        if field.endswith("_violations"):
            drv_per_corner.setdefault(corner, {})[field] = int(entry[field])
    return corners, drv_per_corner


def _infer_vdd(payload: dict[str, Any], corners: dict[str, dict[str, Any]]) -> float | None:
    explicit = _to_float(_get(payload, "vdd_v", "supply_voltage_v"))
    if explicit is not None and explicit > 0.0:
        return explicit
    if explicit is None:
        pg = payload.get("power_grid")
        if isinstance(pg, dict):
            explicit = _to_float(_get(pg, "vdd_v", "supply_voltage_v"))
            if explicit is not None and explicit > 0.0:
                return explicit
    voltages: list[float] = []
    preferred: list[float] = []
    for corner in corners:
        m = re.search(r"(?:^|_)(\d+)v(\d+)(?:_|$)", corner)
        if m:
            volts = float(f"{m.group(1)}.{m.group(2)}")
            voltages.append(volts)
            if corner.startswith("nom_"):
                preferred.append(volts)
    if preferred:
        return preferred[0]
    if voltages:
        voltages.sort()
        return voltages[len(voltages) // 2]
    for key in (
        "ir__voltage__worst",
        "design_powergrid__voltage__worst__net:VPWR",
        "design_powergrid__voltage__worst__net:VDD",
        "design_powergrid__voltage__worst",
    ):
        val = _to_float(payload.get(key))
        if val is not None and val > 0.3:
            return round(val, 4)
    return None


def _validate_field(
    data: dict[str, Any],
    key: str,
    errors: list[str],
    label: str,
    *,
    integer: bool = False,
) -> float | int | None:
    if key not in data or data[key] is None:
        return None
    value = data[key]
    if not _check_numeric(value):
        errors.append(f"{label} ('{key}') is not a finite number: {value!r}")
        return None
    return _to_int(value) if integer else _to_float(value)


def _normalize_payload(
    payload: dict[str, Any], errors: list[str]
) -> tuple[dict[str, Any], int]:
    """Extract the normalized signoff-relevant fields from flat/nested JSON."""
    recognized = 0
    flat = _unwrap_payload(payload)

    def flat_or_nested(
        flat_keys: tuple[str, ...],
        nested: dict[str, Any] | None,
        nested_keys: tuple[str, ...],
        label: str,
        *,
        integer: bool = False,
    ) -> float | int | None:
        nonlocal recognized
        for flat_key in flat_keys:
            val = _validate_field(flat, flat_key, errors, label, integer=integer)
            if val is not None:
                recognized += 1
                return val
        if isinstance(nested, dict):
            for nested_key in nested_keys:
                if nested_key in nested and nested[nested_key] is not None:
                    val = _validate_field(nested, nested_key, errors, label, integer=integer)
                    if val is not None:
                        recognized += 1
                        return val
        return None

    timing_nested = flat.get("timing") if isinstance(flat.get("timing"), dict) else None
    drv_nested = flat.get("drv") if isinstance(flat.get("drv"), dict) else None
    drc_nested = flat.get("drc") if isinstance(flat.get("drc"), dict) else None
    lvs_nested = flat.get("lvs") if isinstance(flat.get("lvs"), dict) else None
    ant_nested = flat.get("antenna") if isinstance(flat.get("antenna"), dict) else None
    lint_nested = flat.get("lint") if isinstance(flat.get("lint"), dict) else None
    power_nested = flat.get("power") if isinstance(flat.get("power"), dict) else None
    pg_nested = flat.get("power_grid") if isinstance(flat.get("power_grid"), dict) else None
    area_nested = flat.get("area") if isinstance(flat.get("area"), dict) else None
    flow_nested = flat.get("flow") if isinstance(flat.get("flow"), dict) else None

    corners, drv_per_corner = _extract_corners(flat, errors)
    if corners:
        recognized += len(corners)

    # Timing (top-level worst values).
    setup_wns = flat_or_nested(
        ("timing__setup__wns", "setup_wns_ns", "wns_ns"),
        timing_nested,
        ("setup_wns_ns", "setup_wns", "wns_ns", "wns"),
        "setup_wns_ns",
    )
    setup_ws = flat_or_nested(
        ("timing__setup__ws", "setup_ws_ns", "ws_ns"),
        timing_nested,
        ("setup_ws_ns", "setup_ws", "ws_ns"),
        "setup_ws_ns",
    )
    setup_tns = flat_or_nested(
        ("timing__setup__tns", "setup_tns_ns", "tns_ns"),
        timing_nested,
        ("setup_tns_ns", "setup_tns", "tns_ns"),
        "setup_tns_ns",
    )
    setup_vio = flat_or_nested(
        ("timing__setup_vio__count", "setup_violations", "setup_vio_count"),
        timing_nested,
        ("setup_violations", "setup_vio_count"),
        "setup_violations",
        integer=True,
    )
    hold_wns = flat_or_nested(
        ("timing__hold__wns", "hold_wns_ns", "hold_wns"),
        timing_nested,
        ("hold_wns_ns", "hold_wns"),
        "hold_wns_ns",
    )
    hold_ws = flat_or_nested(
        ("timing__hold__ws", "hold_ws_ns", "hold_ws"),
        timing_nested,
        ("hold_ws_ns", "hold_ws"),
        "hold_ws_ns",
    )
    hold_tns = flat_or_nested(
        ("timing__hold__tns", "hold_tns_ns", "hold_tns"),
        timing_nested,
        ("hold_tns_ns", "hold_tns"),
        "hold_tns_ns",
    )
    hold_vio = flat_or_nested(
        ("timing__hold_vio__count", "hold_violations", "hold_vio_count"),
        timing_nested,
        ("hold_violations", "hold_vio_count"),
        "hold_violations",
        integer=True,
    )

    # DRV counts.
    max_slew = flat_or_nested(
        ("design__max_slew_violation__count", "max_slew_violations"),
        drv_nested,
        ("max_slew_violations", "max_slew", "slew_violations"),
        "max_slew_violations",
        integer=True,
    )
    max_cap = flat_or_nested(
        ("design__max_cap_violation__count", "max_cap_violations"),
        drv_nested,
        ("max_cap_violations", "max_cap", "cap_violations"),
        "max_cap_violations",
        integer=True,
    )
    max_fanout = flat_or_nested(
        ("design__max_fanout_violation__count", "max_fanout_violations"),
        drv_nested,
        ("max_fanout_violations", "max_fanout", "fanout_violations"),
        "max_fanout_violations",
        integer=True,
    )
    floating_nets = flat_or_nested(
        ("timing__drv__floating__nets",),
        drv_nested,
        ("floating_nets",),
        "floating_nets",
        integer=True,
    )

    # Lint.
    lint_errors = flat_or_nested(
        ("design__lint_error__count", "lint_errors", "lint_error_count"),
        lint_nested,
        ("errors", "lint_errors", "error_count"),
        "lint_errors",
        integer=True,
    )
    lint_warnings = flat_or_nested(
        ("design__lint_warning__count", "lint_warnings", "lint_warning_count"),
        lint_nested,
        ("warnings", "lint_warnings", "warning_count"),
        "lint_warnings",
        integer=True,
    )
    lint_timing = flat_or_nested(
        ("design__lint_timing_construct__count", "lint_timing_constructs"),
        lint_nested,
        ("timing_constructs", "lint_timing_constructs"),
        "lint_timing_constructs",
        integer=True,
    )
    inferred_latches = flat_or_nested(
        ("design__inferred_latch__count", "inferred_latches", "inferred_latch_count"),
        lint_nested,
        ("latches", "inferred_latches", "inferred_latch_count"),
        "inferred_latches",
        integer=True,
    )

    # DRC.
    route_drc = flat_or_nested(
        ("route__drc_errors", "route_drc_errors", "drc_violations"),
        drc_nested,
        ("route_drc_errors", "route", "tritonroute_drc"),
        "route_drc_errors",
        integer=True,
    )
    magic_drc = flat_or_nested(
        ("magic__drc_error__count", "magic_drc_errors"),
        drc_nested,
        ("magic_drc_errors", "magic"),
        "magic_drc_errors",
        integer=True,
    )
    klayout_drc = flat_or_nested(
        ("klayout__drc_error__count", "klayout_drc_errors"),
        drc_nested,
        ("klayout_drc_errors", "klayout"),
        "klayout_drc_errors",
        integer=True,
    )
    xor_diff = flat_or_nested(
        ("design__xor_difference__count", "xor_difference_count"),
        drc_nested,
        ("xor_difference_count", "xor_difference", "xor"),
        "xor_difference_count",
        integer=True,
    )
    design_violations = flat_or_nested(
        ("design__violations",),
        drc_nested,
        ("violations_total", "violations", "total_violations"),
        "drc_violations_total",
        integer=True,
    )
    illegal_overlap = flat_or_nested(
        ("magic__illegal_overlap__count", "illegal_overlaps"),
        drc_nested,
        ("illegal_overlaps",),
        "illegal_overlaps",
        integer=True,
    )
    drc_present = [
        v for v in (route_drc, magic_drc, klayout_drc) if v is not None
    ]
    drc_total: int | None
    if drc_present:
        drc_total = sum(int(v) for v in drc_present)
    else:
        drc_total = int(design_violations) if design_violations is not None else None

    # LVS.
    lvs_errors = flat_or_nested(
        ("design__lvs_error__count", "lvs_errors", "lvs_error_count"),
        lvs_nested,
        ("errors", "lvs_errors", "error_count"),
        "lvs_errors",
        integer=True,
    )
    lvs_device_diff = flat_or_nested(
        ("design__lvs_device_difference__count",),
        lvs_nested,
        ("device_difference",),
        "lvs_device_difference",
        integer=True,
    )
    lvs_net_diff = flat_or_nested(
        ("design__lvs_net_difference__count",),
        lvs_nested,
        ("net_difference",),
        "lvs_net_difference",
        integer=True,
    )
    lvs_property_fail = flat_or_nested(
        ("design__lvs_property_fail__count",),
        lvs_nested,
        ("property_failures", "property_fail"),
        "lvs_property_fail",
        integer=True,
    )
    lvs_unmatched_device = flat_or_nested(
        ("design__lvs_unmatched_device__count",),
        lvs_nested,
        ("unmatched_devices",),
        "lvs_unmatched_device",
        integer=True,
    )
    lvs_unmatched_net = flat_or_nested(
        ("design__lvs_unmatched_net__count",),
        lvs_nested,
        ("unmatched_nets",),
        "lvs_unmatched_net",
        integer=True,
    )
    lvs_unmatched_pin = flat_or_nested(
        ("design__lvs_unmatched_pin__count",),
        lvs_nested,
        ("unmatched_pins",),
        "lvs_unmatched_pin",
        integer=True,
    )
    lvs_detail_counts = [
        v
        for v in (
            lvs_device_diff,
            lvs_net_diff,
            lvs_property_fail,
            lvs_unmatched_device,
            lvs_unmatched_net,
            lvs_unmatched_pin,
        )
        if v is not None
    ]
    if lvs_errors is None and lvs_detail_counts:
        lvs_errors = sum(int(v) for v in lvs_detail_counts)

    # Antenna.
    route_antenna = flat_or_nested(
        ("route__antenna_violation__count", "route_antenna_violations"),
        ant_nested,
        ("route_antenna_violations", "route_antenna", "violations"),
        "route_antenna_violations",
        integer=True,
    )
    ant_nets = flat_or_nested(
        ("antenna__violating__nets", "antenna_violating_nets"),
        ant_nested,
        ("violating_nets",),
        "antenna_violating_nets",
        integer=True,
    )
    ant_pins = flat_or_nested(
        ("antenna__violating__pins", "antenna_violating_pins"),
        ant_nested,
        ("violating_pins",),
        "antenna_violating_pins",
        integer=True,
    )
    antenna_present = [v for v in (route_antenna, ant_nets, ant_pins) if v is not None]
    antenna_count: int | None = max(int(v) for v in antenna_present) if antenna_present else None
    adhoc_antenna = _validate_field(flat, "antenna_violations", errors, "antenna_violations", integer=True)
    if adhoc_antenna is not None:
        recognized += 1
        antenna_count = (
            int(adhoc_antenna) if antenna_count is None else max(antenna_count, int(adhoc_antenna))
        )
    ant_diodes = flat_or_nested(
        ("antenna_diodes_count",),
        ant_nested,
        ("diodes", "antenna_diodes"),
        "antenna_diodes",
        integer=True,
    )

    # Power & power grid.
    power_total = flat_or_nested(
        ("power__total", "power__total__corner:nom_tt_025C_1v80", "power_total_w"),
        power_nested,
        ("total_w", "total", "power_total_w"),
        "power_total_w",
    )
    power_internal = flat_or_nested(
        ("power__internal__total",),
        power_nested,
        ("internal_w", "internal"),
        "power_internal_w",
    )
    power_switching = flat_or_nested(
        ("power__switching__total",),
        power_nested,
        ("switching_w", "switching"),
        "power_switching_w",
    )
    power_leakage = flat_or_nested(
        ("power__leakage__total",),
        power_nested,
        ("leakage_w", "leakage"),
        "power_leakage_w",
    )
    worst_drop = flat_or_nested(
        (
            "design_powergrid__drop__worst",
            "design_powergrid__drop__worst__net:VDD",
            "design_powergrid__drop__worst__net:VPWR",
            "ir__drop__worst",
            "ir_drop_worst_v",
            "worst_drop_v",
        ),
        pg_nested,
        ("worst_drop_v", "ir_drop_worst_v", "worst_v", "worst_drop"),
        "ir_drop_worst_v",
    )
    avg_drop = flat_or_nested(
        ("design_powergrid__drop__average", "ir__drop__avg", "ir_drop_avg_v", "avg_drop_v"),
        pg_nested,
        ("avg_drop_v", "ir_drop_avg_v", "average_drop_v"),
        "ir_drop_avg_v",
    )
    worst_voltage = flat_or_nested(
        (
            "design_powergrid__voltage__worst",
            "design_powergrid__voltage__worst__net:VPWR",
            "design_powergrid__voltage__worst__net:VDD",
            "ir__voltage__worst",
            "ir_voltage_worst_v",
            "worst_voltage_v",
        ),
        pg_nested,
        ("worst_voltage_v", "ir_voltage_worst_v"),
        "ir_voltage_worst_v",
    )
    pg_violations = flat_or_nested(
        ("design__power_grid_violation__count", "power_grid_violations", "pg_violations"),
        pg_nested,
        ("violations", "violation_count", "pg_violations"),
        "power_grid_violations",
        integer=True,
    )
    disconnected_pins = flat_or_nested(
        ("design__disconnected_pin__count",),
        pg_nested,
        ("disconnected_nodes", "disconnected_pins"),
        "disconnected_pins",
        integer=True,
    )

    # Area / flow metadata.
    die_area = flat_or_nested(
        ("design__die__area", "die_area_um2", "die_area"),
        area_nested,
        ("die_area_um2", "die_area"),
        "die_area_um2",
    )
    core_area = flat_or_nested(
        ("design__core__area", "core_area_um2", "core_area"),
        area_nested,
        ("core_area_um2", "core_area"),
        "core_area_um2",
    )
    stdcell_area = flat_or_nested(
        ("design__instance__area__stdcell", "design__instance__area", "stdcell_area_um2"),
        area_nested,
        ("stdcell_area_um2", "stdcell_area"),
        "stdcell_area_um2",
    )
    cell_count = flat_or_nested(
        ("design__instance__count__stdcell", "design__instance__count", "cell_count"),
        area_nested,
        ("cell_count", "instance_count"),
        "cell_count",
        integer=True,
    )
    raw_util = flat_or_nested(
        ("design__instance__utilization__stdcell", "design__instance__utilization", "utilization_pct"),
        area_nested,
        ("utilization_pct", "utilization"),
        "utilization_pct",
    )
    utilization_pct: float | None = None
    if raw_util is not None:
        utilization_pct = (
            round(float(raw_util) * 100.0, 4) if raw_util <= 1.0 else round(float(raw_util), 4)
        )
    flow_errors = flat_or_nested(
        ("flow__errors__count", "flow_errors"),
        flow_nested,
        ("errors", "error_count"),
        "flow_errors",
        integer=True,
    )
    flow_warnings = flat_or_nested(
        ("flow__warnings__count", "flow_warnings"),
        flow_nested,
        ("warnings", "warning_count"),
        "flow_warnings",
        integer=True,
    )

    normalized = {
        "timing": {
            "setup_wns_ns": setup_wns,
            "setup_ws_ns": setup_ws,
            "setup_tns_ns": setup_tns,
            "setup_violations": setup_vio,
            "hold_wns_ns": hold_wns,
            "hold_ws_ns": hold_ws,
            "hold_tns_ns": hold_tns,
            "hold_violations": hold_vio,
            "corner_count": len(corners),
            "corners": corners,
        },
        "drv": {
            "max_slew_violations": _to_int(max_slew) if max_slew is not None else None,
            "max_cap_violations": _to_int(max_cap) if max_cap is not None else None,
            "max_fanout_violations": _to_int(max_fanout) if max_fanout is not None else None,
            "floating_nets": _to_int(floating_nets) if floating_nets is not None else None,
            "per_corner": drv_per_corner,
        },
        "lint": {
            "errors": _to_int(lint_errors) if lint_errors is not None else None,
            "warnings": _to_int(lint_warnings) if lint_warnings is not None else None,
            "timing_constructs": _to_int(lint_timing) if lint_timing is not None else None,
            "inferred_latches": _to_int(inferred_latches) if inferred_latches is not None else None,
        },
        "drc": {
            "route_drc_errors": _to_int(route_drc) if route_drc is not None else None,
            "magic_drc_errors": _to_int(magic_drc) if magic_drc is not None else None,
            "klayout_drc_errors": _to_int(klayout_drc) if klayout_drc is not None else None,
            "xor_difference_count": _to_int(xor_diff) if xor_diff is not None else None,
            "design_violations": _to_int(design_violations) if design_violations is not None else None,
            "illegal_overlaps": _to_int(illegal_overlap) if illegal_overlap is not None else None,
            "total_violations": drc_total,
        },
        "lvs": {
            "errors": _to_int(lvs_errors) if lvs_errors is not None else None,
            "device_difference": _to_int(lvs_device_diff) if lvs_device_diff is not None else None,
            "net_difference": _to_int(lvs_net_diff) if lvs_net_diff is not None else None,
            "property_failures": _to_int(lvs_property_fail) if lvs_property_fail is not None else None,
            "unmatched_devices": _to_int(lvs_unmatched_device) if lvs_unmatched_device is not None else None,
            "unmatched_nets": _to_int(lvs_unmatched_net) if lvs_unmatched_net is not None else None,
            "unmatched_pins": _to_int(lvs_unmatched_pin) if lvs_unmatched_pin is not None else None,
        },
        "antenna": {
            "route_antenna_violations": _to_int(route_antenna) if route_antenna is not None else None,
            "violating_nets": _to_int(ant_nets) if ant_nets is not None else None,
            "violating_pins": _to_int(ant_pins) if ant_pins is not None else None,
            "violation_count": antenna_count,
            "diodes": _to_int(ant_diodes) if ant_diodes is not None else None,
        },
        "power": {
            "total_w": power_total,
            "internal_w": power_internal,
            "switching_w": power_switching,
            "leakage_w": power_leakage,
        },
        "power_grid": {
            "worst_drop_v": worst_drop,
            "avg_drop_v": avg_drop,
            "worst_voltage_v": worst_voltage,
            "violation_count": _to_int(pg_violations) if pg_violations is not None else None,
            "disconnected_pin_count": _to_int(disconnected_pins) if disconnected_pins is not None else None,
            "inferred_vdd_v": _infer_vdd(flat, corners),
        },
        "area": {
            "die_area_um2": die_area,
            "core_area_um2": core_area,
            "stdcell_area_um2": stdcell_area,
            "cell_count": _to_int(cell_count) if cell_count is not None else None,
            "utilization_pct": utilization_pct,
        },
        "flow": {
            "errors": _to_int(flow_errors) if flow_errors is not None else None,
            "warnings": _to_int(flow_warnings) if flow_warnings is not None else None,
        },
    }
    return normalized, recognized


def _coerce_metrics_input(metrics: Any, errors: list[str]) -> Any:
    if isinstance(metrics, Path):
        try:
            return json.loads(metrics.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"failed to read metrics JSON {metrics}: {exc}")
            return None
    if isinstance(metrics, str):
        stripped = metrics.strip()
        if stripped.startswith("{"):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"invalid metrics JSON text: {exc}")
                return None
        path = Path(metrics)
        if path.exists() and path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"failed to read metrics JSON {metrics}: {exc}")
                return None
        errors.append(f"metrics source is neither JSON text nor an existing file: {metrics!r}")
        return None
    return metrics


def validate_metrics21(
    payload: Any,
    *,
    measurement_kind: str | None = None,
    design: str | None = None,
    source_name: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize a LibreLane / OpenROAD / ad-hoc payload to METRICS2.1.

    Returns a METRICS2.1-style record with ``valid``, ``errors``, ``warnings``,
    normalized ``timing``/``drv``/``drc``/``lvs``/``antenna``/``power_grid``/
    ``lint``/``area`` sections and a declared ``measurement_kind``.  Never
    raises for malformed user payloads: problems are recorded in ``errors`` and
    ``valid`` becomes False.  An invalid explicit ``measurement_kind`` argument
    raises ``ValueError`` (programming error).
    """
    if measurement_kind is not None and measurement_kind not in MEASUREMENT_KINDS:
        raise ValueError(
            f"measurement_kind must be one of {MEASUREMENT_KINDS}, got {measurement_kind!r}"
        )

    errors: list[str] = []
    warnings: list[str] = []

    data = _coerce_metrics_input(payload, errors)
    if not isinstance(data, dict):
        errors.append("metrics payload must be a JSON object/dict")
        return {
            "schema": "METRICS2.1",
            "schema_version": "2.1",
            "source": source_name,
            "source_format": "invalid",
            "design": design,
            "measurement_kind": measurement_kind or "pre_route_estimate",
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "raw_metric_count": 0,
        }

    keys = list(data.keys())
    if isinstance(data.get("schema"), str) and "METRICS2.1" in data["schema"].upper():
        source_format = "metrics21"
    elif any(
        isinstance(k, str)
        and (
            "__corner:" in k
            or any(k.startswith(prefix) for prefix in _LIBRELANE_PREFIXES)
            or k == "synthesis__check_error__count"
        )
        for k in keys
    ):
        source_format = "librelane_flat"
    else:
        source_format = "ad_hoc"

    declared_kind = data.get("measurement_kind")
    if declared_kind is not None and declared_kind not in MEASUREMENT_KINDS:
        errors.append(
            f"invalid declared measurement_kind {declared_kind!r}; must be one of {MEASUREMENT_KINDS}"
        )

    if measurement_kind is not None:
        kind = measurement_kind
    elif declared_kind in MEASUREMENT_KINDS:
        kind = declared_kind
    else:
        kind = _infer_measurement_kind(data, source_format)

    # Validate raw finite-number invariant for all numeric-valued keys that
    # look like metric counters (tolerate strings such as bounding boxes).
    for key, value in data.items():
        if not isinstance(key, str) or not isinstance(value, float):
            continue
        if not math.isfinite(value):
            errors.append(f"metric '{key}' has a non-finite value {value!r}")

    normalized, recognized = _normalize_payload(data, errors)

    # Empty/ad-hoc payloads must still contain at least one recognizable metric.
    if recognized == 0 and not errors:
        # Allow a payload that declares itself an already-normalized METRICS2.1
        # record with metadata only; otherwise treat as unrecognized.
        if source_format != "metrics21":
            errors.append(
                "no recognized METRICS2.1 / LibreLane / OpenROAD metric fields found"
            )

    if not isinstance(data, dict) or len(keys) == 0:
        if not errors:
            errors.append("metrics payload is empty")

    record: dict[str, Any] = {
        "schema": "METRICS2.1",
        "schema_version": "2.1",
        "source": source_name or data.get("source"),
        "source_format": source_format,
        "design": design or data.get("design") or data.get("design_name") or data.get("name"),
        "measurement_kind": kind,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "raw_metric_count": len(keys),
    }
    if isinstance(data.get("schema"), str):
        record["input_schema"] = data["schema"]
    record.update(normalized)
    return record


def _empty_metrics_record(
    design: str | None, measurement_kind: str | None
) -> dict[str, Any]:
    kind = measurement_kind or "pre_route_estimate"
    if kind not in MEASUREMENT_KINDS:
        raise ValueError(f"measurement_kind must be one of {MEASUREMENT_KINDS}")
    return {
        "schema": "METRICS2.1",
        "schema_version": "2.1",
        "source": None,
        "source_format": "absent",
        "design": design,
        "measurement_kind": kind,
        "valid": True,
        "present": False,
        "errors": [],
        "warnings": ["no metrics.json / LibreLane metrics payload provided"],
        "raw_metric_count": 0,
        "timing": {
            "setup_wns_ns": None,
            "setup_ws_ns": None,
            "setup_tns_ns": None,
            "setup_violations": None,
            "hold_wns_ns": None,
            "hold_ws_ns": None,
            "hold_tns_ns": None,
            "hold_violations": None,
            "corner_count": 0,
            "corners": {},
        },
        "drv": {
            "max_slew_violations": None,
            "max_cap_violations": None,
            "max_fanout_violations": None,
            "floating_nets": None,
            "per_corner": {},
        },
        "lint": {
            "errors": None,
            "warnings": None,
            "timing_constructs": None,
            "inferred_latches": None,
        },
        "drc": {
            "route_drc_errors": None,
            "magic_drc_errors": None,
            "klayout_drc_errors": None,
            "xor_difference_count": None,
            "design_violations": None,
            "illegal_overlaps": None,
            "total_violations": None,
        },
        "lvs": {
            "errors": None,
            "device_difference": None,
            "net_difference": None,
            "property_failures": None,
            "unmatched_devices": None,
            "unmatched_nets": None,
            "unmatched_pins": None,
        },
        "antenna": {
            "route_antenna_violations": None,
            "violating_nets": None,
            "violating_pins": None,
            "violation_count": None,
            "diodes": None,
        },
        "power": {
            "total_w": None,
            "internal_w": None,
            "switching_w": None,
            "leakage_w": None,
        },
        "power_grid": {
            "worst_drop_v": None,
            "avg_drop_v": None,
            "worst_voltage_v": None,
            "violation_count": None,
            "disconnected_pin_count": None,
            "inferred_vdd_v": None,
        },
        "area": {
            "die_area_um2": None,
            "core_area_um2": None,
            "stdcell_area_um2": None,
            "cell_count": None,
            "utilization_pct": None,
        },
        "flow": {"errors": None, "warnings": None},
    }


# ---------------------------------------------------------------------------
# Evidence loading / run-dir & log scraping
# ---------------------------------------------------------------------------


def _load_json_object(value: Any, label: str) -> dict[str, Any] | None:
    """Resolve an evidence argument (dict, JSON path, or JSON object text)."""
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, Path):
        data = json.loads(value.read_text(encoding="utf-8"))
    elif isinstance(value, str):
        if value.strip().startswith("{"):
            data = json.loads(value)
        else:
            path = Path(value)
            if not path.exists() or not path.is_file():
                raise ValueError(f"{label} evidence file not found: {value}")
            data = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"{label} evidence must be a dict, JSON string, or path")
    if not isinstance(data, dict):
        raise ValueError(f"{label} evidence must be a JSON object")
    return data


def _evidence_kind(evidence: dict[str, Any], default_kind: str, label: str) -> str:
    declared = evidence.get("measurement_kind")
    if declared is None:
        return default_kind
    if declared not in MEASUREMENT_KINDS:
        raise ValueError(
            f"{label} evidence declares invalid measurement_kind {declared!r}; "
            f"must be one of {MEASUREMENT_KINDS}"
        )
    return declared


def _read_text_source(source: Any) -> str:
    if isinstance(source, Path):
        return source.read_text(encoding="utf-8", errors="replace")
    if isinstance(source, str):
        candidate = source
        looks_like_path = (
            "\n" not in candidate
            and "\r" not in candidate
            and len(candidate) <= 4096
        )
        if looks_like_path:
            try:
                path = Path(candidate)
                if path.exists() and path.is_file():
                    return path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        return source
    return str(source)


def parse_checks_report(text: str) -> dict[str, Any]:
    """Delegate to ``neon_pnr_report.parse_checks_report`` (single parser)."""
    return neon_pnr_report.parse_checks_report(text)


def _merge_non_none(target: dict[str, Any], source: dict[str, Any]) -> None:
    for key, value in source.items():
        if value is not None and target.get(key) is None:
            target[key] = value


def scrape_run_dir(run_dir: str | Path) -> dict[str, Any]:
    """Scrape a LibreLane/OpenROAD run directory for metrics, logs, and reports.

    Returns a dict with:
      * ``metrics``: parsed ``final/metrics.json`` payload (or None)
      * ``metrics_path``: path as string when found
      * ``pnr_summary``: output of ``neon_pnr_report.parse_pnr_summary`` over logs
      * ``checks``: merged ``parse_checks_report`` results over checks.rpt files
      * ``sdc``: check_setup evidence dict when found
      * ``sdf_files``: number of ``final/sdf/**/*.sdf`` files (presence only,
        not GLS-run evidence)
      * ``sources``: list of inspected file paths
    """
    root = Path(run_dir)
    result: dict[str, Any] = {
        "metrics": None,
        "metrics_path": None,
        "pnr_summary": {},
        "checks": {},
        "sdc": None,
        "sdf_files": 0,
        "sources": [],
    }
    if not root.exists():
        return result

    for candidate in (root / "final" / "metrics.json", root / "metrics.json"):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict):
                result["metrics"] = data
                result["metrics_path"] = str(candidate)
                result["sources"].append(str(candidate))
                break

    log_candidates: list[Path] = []
    for name in ("flow.log", "error.log"):
        p = root / name
        if p.is_file():
            log_candidates.append(p)
    # Include checker / tool logs just below the run root (bounded).
    for pattern in ("*/*.log", "*/*/*.log"):
        for p in sorted(root.glob(pattern)):
            if p.is_file() and p.name not in ("flow.log", "error.log"):
                # Avoid huge OpenROAD raw logs; checkers are small.
                try:
                    if p.stat().st_size <= 1_000_000:
                        log_candidates.append(p)
                except OSError:
                    continue

    pnr_summary: dict[str, Any] = {}
    checks_merged: dict[str, Any] = {}
    check_setup_corners = 0
    check_setup_findings = 0
    for log_path in log_candidates:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if log_path.name in ("flow.log", "error.log") or "checker" in log_path.parent.name.lower():
            _merge_non_none(pnr_summary, neon_pnr_report.parse_pnr_summary(text))
            _merge_non_none(checks_merged, parse_checks_report(text))
            if "check_setup -verbose" in text:
                checks = parse_checks_report(text)
                if checks.get("check_setup_present"):
                    check_setup_corners += 1
                    check_setup_findings += int(checks.get("check_setup_findings") or 0)
            result["sources"].append(str(log_path))

    # Per-corner post-PNR OpenSTA checks reports.
    for checks_path in sorted(root.glob("*stapostpnr*/**/checks.rpt")):
        if not checks_path.is_file():
            continue
        text = checks_path.read_text(encoding="utf-8", errors="replace")
        checks = parse_checks_report(text)
        _merge_non_none(checks_merged, checks)
        if checks.get("check_setup_present"):
            check_setup_corners += 1
            check_setup_findings += int(checks.get("check_setup_findings") or 0)
        result["sources"].append(str(checks_path))

    if check_setup_corners > 0:
        result["sdc"] = {
            "errors": check_setup_findings,
            "corners_checked": check_setup_corners,
            "check_setup_present": True,
            "source": "OpenSTA check_setup (checks.rpt)",
            "measurement_kind": "post_route_extracted",
        }
    result["pnr_summary"] = pnr_summary
    result["checks"] = checks_merged
    sdf_dir = root / "final" / "sdf"
    if sdf_dir.is_dir():
        result["sdf_files"] = sum(1 for _ in sdf_dir.rglob("*.sdf"))
    return result


def _scrape_logs(logs: Any) -> dict[str, Any]:
    """Run ``parse_pnr_summary`` / checks parsing over raw log text or files."""
    sources: list[Any] = []
    if logs is None:
        return {"pnr_summary": {}, "checks": {}, "sources": []}
    if isinstance(logs, (str, Path)):
        sources = [logs]
    else:
        sources = list(logs)
    pnr_summary: dict[str, Any] = {}
    checks_merged: dict[str, Any] = {}
    used: list[str] = []
    for src in sources:
        text = _read_text_source(src)
        if not text.strip():
            continue
        _merge_non_none(pnr_summary, neon_pnr_report.parse_pnr_summary(text))
        _merge_non_none(checks_merged, parse_checks_report(text))
        used.append(str(src) if isinstance(src, (str, Path)) and Path(str(src)).exists() else "<inline log>")
    return {"pnr_summary": pnr_summary, "checks": checks_merged, "sources": used}


# ---------------------------------------------------------------------------
# Optional lazy CDC bridge (A4 owns tools/neon_lint_cdc.py)
# ---------------------------------------------------------------------------


def _try_run_lint_cdc(paths: list[str]) -> dict[str, Any] | None:
    """Best-effort lazy call into ``neon_lint_cdc``; returns None if absent.

    The module is owned by a parallel task (A4) and may not exist yet, and its
    function names are not pinned here; we probe common entry points and treat
    any ImportError/API mismatch as "no evidence" rather than crashing.
    """
    if not paths:
        return None
    module = None
    for name in ("tools.neon_lint_cdc", "neon_lint_cdc"):
        try:
            module = __import__(name, fromlist=["*"])
            break
        except Exception:  # noqa: BLE001 - module may be absent or import-failing
            module = None
    if module is None:
        return None
    for fn_name in ("analyze", "analyze_paths", "check_paths", "check_rtl", "lint_paths", "run"):
        fn = getattr(module, fn_name, None)
        if not callable(fn):
            continue
        try:
            try:
                res = fn(list(paths))
            except TypeError:
                res = fn(*paths)
        except Exception:  # noqa: BLE001 - unknown A4 API
            return None
        if isinstance(res, dict):
            # Normalise the neon_lint_cdc result schema into the CDC/RDC gate
            # fields (only CDC/RDC findings count here; lint/dead-module
            # warnings belong to the separate RTL lint gate).
            if res.get("tool") == "neon_lint_cdc" or res.get("measurement_kind") == "static_analysis":
                findings = res.get("findings") or []
                if isinstance(findings, list):
                    crossings = sum(
                        1
                        for f in findings
                        if isinstance(f, dict)
                        and f.get("kind") in ("cdc_unsynchronized", "rdc_unsynchronized")
                    )
                    res = dict(res)
                    res["violations"] = crossings
                    res.setdefault("source", "neon_lint_cdc")
            return res
        findings = getattr(res, "findings", None)
        if isinstance(findings, list):
            errors = sum(
                1
                for f in findings
                if str(getattr(f, "severity", f.get("severity", "") if isinstance(f, dict) else "")).upper()
                in ("ERROR", "CRITICAL")
            )
            return {"findings": findings, "violations": errors}
    return None


# ---------------------------------------------------------------------------
# Gate evaluation helpers
# ---------------------------------------------------------------------------


def _gate(
    number: int,
    gate_id: str,
    name: str,
    status: str,
    reason: str,
    *,
    sources: list[str] | None = None,
    observations: dict[str, Any] | None = None,
    measurement_kind: str,
) -> dict[str, Any]:
    assert status in GATE_STATUSES, status
    return {
        "number": number,
        "id": gate_id,
        "name": name,
        "status": status,
        "reason": reason,
        "evidence": {
            "sources": [s for s in (sources or []) if s],
            "observations": observations or {},
        },
        "measurement_kind": measurement_kind,
    }


def _eval_rtl_lint(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    record = ctx["metrics"]
    lint = record.get("lint", {}) if isinstance(record.get("lint"), dict) else {}
    lint_ev = ctx["evidence"].get("lint")
    extra = ctx["pnr_extra"]
    obs: dict[str, Any] = {}
    sources: list[str] = []
    errors = lint.get("errors")
    warnings = lint.get("warnings")
    latches = lint.get("inferred_latches")
    if errors is not None or warnings is not None or latches is not None:
        obs.update(
            {
                "lint_errors": errors,
                "lint_warnings": warnings,
                "inferred_latches": latches,
                "tool": "LibreLane lint metrics (verilator lint)",
            }
        )
        if record.get("source"):
            sources.append(str(record["source"]))
        else:
            sources.append("metrics.json")
    if extra.get("lint_errors") is not None:
        obs.setdefault("log_lint_errors", extra["lint_errors"])
        sources.append("run logs (LibreLane Checker)")
        if errors is None:
            errors = extra["lint_errors"]
    if extra.get("lint_warnings") is not None:
        obs.setdefault("log_lint_warnings", extra["lint_warnings"])
        if warnings is None:
            warnings = extra["lint_warnings"]
    passed_flag: bool | None = None
    if lint_ev is not None:
        ev_errors = _to_int(_get(lint_ev, "errors", "lint_errors", "error_count"))
        ev_warnings = _to_int(_get(lint_ev, "warnings", "lint_warnings", "warning_count"))
        ev_latches = _to_int(
            _get(lint_ev, "latches", "inferred_latches", "inferred_latch_count")
        )
        if ev_errors is not None:
            errors = ev_errors
        if ev_warnings is not None:
            warnings = ev_warnings
        if ev_latches is not None:
            latches = ev_latches
        if "passed" in lint_ev:
            passed_flag = bool(lint_ev["passed"])
            if lint_ev["passed"] is None:
                passed_flag = None
        obs.update(
            {
                "evidence_lint_errors": ev_errors,
                "evidence_lint_warnings": ev_warnings,
                "evidence_inferred_latches": ev_latches,
                "tool": lint_ev.get("tool", lint_ev.get("source", "lint_evidence")),
                "passed_flag": passed_flag,
            }
        )
        sources.append(str(lint_ev.get("source", "lint evidence")))

    counts = [errors, warnings, latches]
    if all(c is None for c in counts) and passed_flag is None:
        return "MISSING", "no lint evidence (metrics lint counts or --lint JSON)", {"sources": sources, "observations": obs}
    if any(c is not None and c > 0 for c in counts):
        return (
            "FAIL",
            f"lint violations: errors={errors}, warnings={warnings}, latches={latches}",
            {"sources": sources, "observations": obs},
        )
    if passed_flag is False:
        return "FAIL", "lint evidence reports passed=false", {"sources": sources, "observations": obs}
    return "PASS", "0 lint errors/warnings and 0 inferred latches", {"sources": sources, "observations": obs}


def _eval_cdc(ctx: dict[str, Any], cdc_rtl: list[str] | None) -> tuple[str, str, dict[str, Any]]:
    cdc_ev = ctx["evidence"].get("cdc")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    if cdc_ev is None and cdc_rtl:
        cdc_ev = _try_run_lint_cdc(cdc_rtl)
        if cdc_ev is not None:
            cdc_ev = dict(cdc_ev)
            cdc_ev.setdefault("source", "neon_lint_cdc")
        else:
            sources.append("neon_lint_cdc (unavailable / no usable API)")
            return (
                "MISSING",
                "neon_lint_cdc could not be imported or invoked; CDC/RDC evidence unavailable",
                {"sources": sources, "observations": obs},
            )
    if cdc_ev is None:
        return "MISSING", "no CDC/RDC evidence provided (--cdc JSON or --cdc-rtl)", {"sources": sources, "observations": obs}
    if cdc_ev.get("applicable") is False or cdc_ev.get("skipped") is True:
        return "SKIPPED", "CDC/RDC evidence marks check not applicable", {"sources": [str(cdc_ev.get("source", "cdc evidence"))], "observations": {"applicable": False}}
    violations = _to_int(
        _get(cdc_ev, "violations", "unsynchronized_crossings", "crossings", "total_violations")
    )
    rdc = _to_int(_get(cdc_ev, "rdc_violations", "reset_domain_crossings"))
    findings = cdc_ev.get("findings")
    if violations is None and isinstance(findings, list):
        violations = len(findings)
    total = sum(v for v in (violations, rdc) if v is not None)
    if violations is None and rdc is None:
        violations = _to_int(_get(cdc_ev, "errors", "error_count"))
        total = violations if violations is not None else 0 if cdc_ev.get("passed") is not None else None
    passed_flag = cdc_ev.get("passed")
    obs.update(
        {
            "violations": violations,
            "rdc_violations": rdc,
            "tool": cdc_ev.get("tool", cdc_ev.get("source", "cdc_evidence")),
        }
    )
    sources.append(str(cdc_ev.get("source", "CDC/RDC evidence")))
    if passed_flag is False or (total is not None and total > 0):
        return "FAIL", f"CDC/RDC violations detected: {total if total is not None else 'passed=false'}", {"sources": sources, "observations": obs}
    if passed_flag is True or total == 0:
        return "PASS", "0 unsynchronized clock/reset domain crossings", {"sources": sources, "observations": obs}
    return "MISSING", "CDC/RDC evidence lacks violations or passed status", {"sources": sources, "observations": obs}


def _eval_sdc(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    sdc_ev = ctx["evidence"].get("sdc")
    scraped_sdc = ctx["scrape"].get("sdc")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    payload = sdc_ev if sdc_ev is not None else scraped_sdc
    if payload is None:
        return "MISSING", "no SDC check_timing evidence (--sdc JSON or run-dir checks.rpt)", {"sources": sources, "observations": obs}
    if payload.get("applicable") is False or payload.get("skipped") is True:
        return "SKIPPED", "SDC check_timing evidence marks check not applicable", {"sources": [str(payload.get("source", "sdc evidence"))], "observations": {"applicable": False}}
    total = _to_int(
        _get(
            payload,
            "errors",
            "violations",
            "total",
            "unconstrained_endpoints",
            "loops",
            "no_clock",
        )
    )
    details = {
        "errors": _to_int(payload.get("errors")),
        "unconstrained_endpoints": _to_int(_get(payload, "unconstrained_endpoints", "unconstrained")),
        "combinational_loops": _to_int(_get(payload, "loops", "combinational_loops")),
        "missing_clock": _to_int(_get(payload, "no_clock", "missing_clock")),
    }
    counts = [v for v in details.values() if v is not None]
    if total is None and counts:
        total = sum(counts)
    pass_signal = payload.get("passed")
    obs.update(details)
    obs["source"] = payload.get("source", "sdc evidence")
    if payload.get("corners_checked") is not None:
        obs["corners_checked"] = payload.get("corners_checked")
    sources.append(str(payload.get("source", "SDC check_timing evidence")))
    if pass_signal is False or (total is not None and total > 0):
        return "FAIL", f"check_timing issues found: {total if total is not None else 'passed=false'}", {"sources": sources, "observations": obs}
    if pass_signal is True or (total is not None and total == 0):
        return "PASS", "check_timing clean: 0 unconstrained endpoints/loops", {"sources": sources, "observations": obs}
    return "MISSING", "SDC evidence lacks errors/unconstrained endpoint counts", {"sources": sources, "observations": obs}


def _coverage_value(ev: dict[str, Any]) -> float | None:
    direct = _to_float(
        _get(
            ev,
            "coverage_pct",
            "coverage",
            "line_coverage_pct",
            "total_coverage_pct",
            "merged_line_toggle_coverage_pct",
        )
    )
    if direct is not None:
        return direct
    cov = ev.get("coverage")
    if isinstance(cov, dict):
        for key in ("total_pct", "line_pct", "merged_pct", "pct", "coverage_pct"):
            val = _to_float(cov.get(key))
            if val is not None:
                return val
    return None


def _eval_functional_coverage(ctx: dict[str, Any], target: float) -> tuple[str, str, dict[str, Any]]:
    ev = ctx["evidence"].get("verif")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    if ev is None:
        return "MISSING", "no functional/coverage verification evidence (--verif JSON)", {"sources": sources, "observations": obs}
    sources.append(str(ev.get("source", "verification evidence")))
    tests_total = _to_int(_get(ev, "tests_total", "tests", "total_tests"))
    tests_passed = _to_int(_get(ev, "tests_passed", "passed_tests", "pass_count"))
    tests_failed = _to_int(_get(ev, "tests_failed", "failed_tests", "fail_count"))
    passed_flag = ev.get("passed")
    status = ev.get("status")
    coverage = _coverage_value(ev)
    obs.update(
        {
            "tests_total": tests_total,
            "tests_passed": tests_passed,
            "tests_failed": tests_failed,
            "passed_flag": passed_flag,
            "coverage_pct": coverage,
            "coverage_target_pct": target,
        }
    )
    test_fail = False
    if passed_flag is False or (isinstance(status, str) and status.upper() in ("FAIL", "FAILED")):
        test_fail = True
    if tests_failed is not None and tests_failed > 0:
        test_fail = True
    if (
        tests_total is not None
        and tests_passed is not None
        and tests_passed < tests_total
    ):
        test_fail = True
    test_evidence_present = (
        passed_flag is not None
        or tests_total is not None
        or tests_passed is not None
        or tests_failed is not None
        or isinstance(status, str)
    )
    if not test_evidence_present and coverage is None:
        return "MISSING", "verification evidence lacks test results and coverage", {"sources": sources, "observations": obs}
    if test_fail:
        return (
            "FAIL",
            f"functional regression failures: failed={tests_failed}, passed={tests_passed}/{tests_total}",
            {"sources": sources, "observations": obs},
        )
    test_ok = passed_flag is True or (
        tests_total is not None
        and tests_passed == tests_total
        and (tests_failed in (None, 0))
    ) or (tests_failed == 0 and tests_total is not None) or (
        isinstance(status, str) and status.upper() in ("PASS", "PASSED")
    )
    if not test_ok:
        return "MISSING", "verification evidence lacks 100% test pass confirmation", {"sources": sources, "observations": obs}
    if coverage is None:
        return "MISSING", "tests passed but coverage evidence is absent", {"sources": sources, "observations": obs}
    if coverage < target:
        return (
            "FAIL",
            f"coverage {coverage:.2f}% is below target {target:.2f}%",
            {"sources": sources, "observations": obs},
        )
    return (
        "PASS",
        f"functional tests 100% pass and coverage {coverage:.2f}% >= {target:.2f}%",
        {"sources": sources, "observations": obs},
    )


def _eval_formal(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    ev = ctx["evidence"].get("formal")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    if ev is None:
        return "MISSING", "no formal sby evidence (--formal JSON)", {"sources": sources, "observations": obs}
    sources.append(str(ev.get("source", "formal evidence")))
    cex = _to_int(_get(ev, "counterexamples", "cex", "counterexample_count"))
    failed = _to_int(_get(ev, "failed", "failing", "failures"))
    proved = _to_int(_get(ev, "proved", "proven", "properties", "assertions", "passed_properties"))
    passed_flag = ev.get("passed")
    status = ev.get("status")
    obs.update(
        {
            "properties": proved,
            "counterexamples": cex,
            "failed": failed,
            "passed_flag": passed_flag,
            "status": status,
        }
    )
    if passed_flag is False or (isinstance(status, str) and status.upper() in ("FAIL", "FAILED")):
        return "FAIL", "formal evidence reports failure", {"sources": sources, "observations": obs}
    if (cex is not None and cex > 0) or (failed is not None and failed > 0):
        return (
            "FAIL",
            f"formal counterexamples/failures: counterexamples={cex}, failed={failed}",
            {"sources": sources, "observations": obs},
        )
    if passed_flag is True or (isinstance(status, str) and status.upper() in ("PASS", "PASSED", "PROVED")) or (
        proved is not None and proved > 0 and (cex in (None, 0)) and (failed in (None, 0))
    ):
        return "PASS", "0 formal counterexamples across unit properties", {"sources": sources, "observations": obs}
    return "MISSING", "formal evidence lacks proved property count or counterexample count", {"sources": sources, "observations": obs}


def _eval_lec(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    ev = ctx["evidence"].get("lec")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    if ev is None:
        return "MISSING", "no post-route LEC evidence (--lec JSON)", {"sources": sources, "observations": obs}
    sources.append(str(ev.get("source", "LEC evidence")))
    mismatches = _to_int(
        _get(ev, "mismatches", "non_equivalent", "nonequiv", "non_equiv_cells", "failed_points", "failed")
    )
    passed_flag = ev.get("passed")
    status = ev.get("status")
    checked = _to_int(_get(ev, "cells_compared", "points_checked", "compared", "equivalent"))
    obs.update(
        {
            "mismatches": mismatches,
            "points_checked": checked,
            "passed_flag": passed_flag,
            "status": status,
            "tool": ev.get("tool", ev.get("source", "lec_evidence")),
        }
    )
    if passed_flag is False or (isinstance(status, str) and status.upper() in ("FAIL", "FAILED", "NON_EQUIVALENT")):
        return "FAIL", "post-route LEC reports non-equivalence", {"sources": sources, "observations": obs}
    if mismatches is not None and mismatches > 0:
        return "FAIL", f"post-route LEC mismatches: {mismatches}", {"sources": sources, "observations": obs}
    if passed_flag is True or (isinstance(status, str) and status.upper() in ("PASS", "PASSED", "EQUIVALENT")) or (
        mismatches == 0 and (checked or 0) > 0
    ):
        return "PASS", "RTL == post-route routed netlist (0 mismatches)", {"sources": sources, "observations": obs}
    if mismatches == 0:
        return "PASS", "post-route LEC reports 0 mismatches", {"sources": sources, "observations": obs}
    return "MISSING", "LEC evidence lacks mismatch or pass status", {"sources": sources, "observations": obs}


def _eval_mcmm_timing(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    record = ctx["metrics"]
    timing = record.get("timing", {})
    corners = timing.get("corners") or {}
    sta = ctx.get("sta_parsed")
    obs: dict[str, Any] = {"corners": {}, "sta_report": sta}
    sources: list[str] = []
    setup_values: list[float] = []
    hold_values: list[float] = []
    violations: list[str] = []

    def _corner_slacks(entry: dict[str, Any], label: str) -> None:
        setup_slack = entry.get("setup_ws_ns")
        if setup_slack is None:
            setup_slack = entry.get("setup_wns_ns")
        hold_slack = entry.get("hold_ws_ns")
        if hold_slack is None:
            hold_slack = entry.get("hold_wns_ns")
        if setup_slack is not None:
            setup_values.append(float(setup_slack))
            if setup_slack < 0.0:
                violations.append(f"{label}: setup slack {setup_slack:.4f} ns < 0")
        if hold_slack is not None:
            hold_values.append(float(hold_slack))
            if hold_slack < 0.0:
                violations.append(f"{label}: hold slack {hold_slack:.4f} ns < 0")
        for key, field in (
            ("setup_violations", "setup_violations"),
            ("hold_violations", "hold_violations"),
            ("setup_violations", "setup_r2r_violations"),
            ("hold_violations", "hold_r2r_violations"),
        ):
            count = entry.get(field)
            if count is not None and count > 0:
                violations.append(f"{label}: {field}={count}")
        obs["corners"][label] = {
            "setup_slack_ns": setup_slack,
            "hold_slack_ns": hold_slack,
            "setup_violations": entry.get("setup_violations"),
            "hold_violations": entry.get("hold_violations"),
        }

    if corners:
        for corner in sorted(corners):
            _corner_slacks(corners[corner], corner)
        if record.get("source"):
            sources.append(str(record["source"]))
        else:
            sources.append("metrics.json (Multi-corner STA)")
    else:
        top = {
            "setup_ws_ns": timing.get("setup_ws_ns"),
            "setup_wns_ns": timing.get("setup_wns_ns"),
            "hold_ws_ns": timing.get("hold_ws_ns"),
            "hold_wns_ns": timing.get("hold_wns_ns"),
            "setup_violations": timing.get("setup_violations"),
            "hold_violations": timing.get("hold_violations"),
        }
        if any(v is not None for v in top.values()):
            _corner_slacks(top, "top_level")
            if record.get("source"):
                sources.append(str(record["source"]))
            else:
                sources.append("metrics.json (STA)")

    if sta is not None:
        sources.append("OpenSTA report (parse_sta_report)")
        wns = sta.get("wns_ns")
        if wns is not None:
            obs["sta_report_wns_ns"] = wns
            setup_values.append(float(wns))
            if wns < 0.0:
                violations.append(f"sta_report: WNS {wns:.4f} ns < 0")
        if sta.get("critical_path") is not None:
            obs["critical_path"] = sta["critical_path"]
        if sta.get("fmax_mhz") is not None:
            obs["fmax_mhz"] = sta["fmax_mhz"]

    obs["worst_setup_slack_ns"] = min(setup_values) if setup_values else None
    obs["worst_hold_slack_ns"] = min(hold_values) if hold_values else None
    obs["violations"] = violations

    if not setup_values and not hold_values:
        return "MISSING", "no multi-corner setup/hold timing evidence", {"sources": sources, "observations": obs}
    if violations:
        return "FAIL", "; ".join(violations[:5]), {"sources": sources, "observations": obs}
    if not setup_values:
        return "MISSING", "setup timing evidence missing (only hold reported)", {"sources": sources, "observations": obs}
    if not hold_values:
        return "MISSING", "hold timing evidence missing (only setup reported)", {"sources": sources, "observations": obs}
    corner_count = len(corners) if corners else 1
    return (
        "PASS",
        f"WNS >= 0 for setup ({min(setup_values):.4f} ns) and hold ({min(hold_values):.4f} ns) across {corner_count} corner(s)",
        {"sources": sources, "observations": obs},
    )


def _eval_drv(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    record = ctx["metrics"]
    drv = record.get("drv", {})
    drv_ev = ctx["evidence"].get("drv")
    checks = ctx["scrape"].get("checks") or {}
    obs: dict[str, Any] = {}
    sources: list[str] = []
    values: dict[str, int | None] = {
        "max_slew_violations": _to_int(drv.get("max_slew_violations")),
        "max_cap_violations": _to_int(drv.get("max_cap_violations")),
        "max_fanout_violations": _to_int(drv.get("max_fanout_violations")),
    }
    if any(v is not None for v in values.values()):
        sources.append(str(record.get("source") or "metrics.json"))
    # Per-corner maxes (top-level LibreLane value is already worst-case, but
    # tolerate payloads that only carry per-corner counts).
    per_corner = drv.get("per_corner") or {}
    for corner_entry in per_corner.values():
        for key in values:
            corner_val = _to_int(corner_entry.get(key))
            if corner_val is None:
                continue
            if values[key] is None or corner_val > values[key]:
                values[key] = corner_val
    # Scraped checks.rpt values.
    if checks:
        for key in values:
            if checks.get(key) is not None:
                sources.append("OpenSTA checks.rpt (parse_checks_report)")
                if values[key] is None:
                    values[key] = int(checks[key])
                else:
                    values[key] = max(values[key], int(checks[key]))
    # Explicit evidence.
    if drv_ev is not None:
        sources.append(str(drv_ev.get("source", "DRV evidence")))
        for key, aliases in (
            ("max_slew_violations", ("max_slew_violations", "max_slew", "slew_violations")),
            ("max_cap_violations", ("max_cap_violations", "max_cap", "cap_violations")),
            ("max_fanout_violations", ("max_fanout_violations", "max_fanout", "fanout_violations")),
        ):
            ev_val = _to_int(_get(drv_ev, *aliases))
            if ev_val is not None:
                values[key] = ev_val
        if drv_ev.get("passed") is True and all(v is None for v in values.values()):
            values = {
                "max_slew_violations": 0,
                "max_cap_violations": 0,
                "max_fanout_violations": 0,
            }
        if drv_ev.get("passed") is False:
            return (
                "FAIL",
                "DRV evidence reports passed=false",
                {"sources": list(dict.fromkeys(sources)), "observations": {**values, "slack_ok": False}},
            )
    obs.update(values)
    obs["floating_nets"] = drv.get("floating_nets")
    unique_sources = list(dict.fromkeys(sources))
    violating = [k for k, v in values.items() if v is not None and v > 0]
    if violating:
        return (
            "FAIL",
            "DRV violations: " + ", ".join(f"{k}={values[k]}" for k in violating),
            {"sources": unique_sources, "observations": obs},
        )
    missing = [k for k, v in values.items() if v is None]
    if missing:
        if any(v is not None for v in values.values()):
            return (
                "MISSING",
                "DRV evidence incomplete; missing " + ", ".join(missing),
                {"sources": unique_sources, "observations": obs},
            )
        return "MISSING", "no max-slew/max-cap/max-fanout evidence", {"sources": unique_sources, "observations": obs}
    return "PASS", "0 max-slew, 0 max-cap, 0 max-fanout violations", {"sources": unique_sources, "observations": obs}


def _eval_si(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    ev = ctx["evidence"].get("si")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    if ev is None:
        return "MISSING", "no SI/crosstalk evidence (--si JSON)", {"sources": sources, "observations": obs}
    sources.append(str(ev.get("source", "SI evidence")))
    if ev.get("applicable") is False or ev.get("skipped") is True:
        return "SKIPPED", "SI/crosstalk evidence marks check not applicable", {"sources": sources, "observations": {"applicable": False}}
    glitch = _to_int(_get(ev, "glitch_violations", "glitches", "glitch"))
    delta = _to_int(_get(ev, "delta_delay_violations", "delta_delay", "crosstalk_violations"))
    total = _to_int(_get(ev, "violations", "total_violations"))
    if total is None:
        present = [v for v in (glitch, delta) if v is not None]
        total = sum(present) if present else None
    passed_flag = ev.get("passed")
    obs.update({"glitch_violations": glitch, "delta_delay_violations": delta, "violations": total, "passed_flag": passed_flag})
    if passed_flag is False or (total is not None and total > 0):
        return "FAIL", f"SI/crosstalk violations: {total if total is not None else 'passed=false'}", {"sources": sources, "observations": obs}
    if passed_flag is True or (total is not None and total == 0):
        return "PASS", "0 SI glitch/delta-delay violations", {"sources": sources, "observations": obs}
    return "MISSING", "SI evidence lacks violation counts or pass status", {"sources": sources, "observations": obs}


def _eval_sdf_gls(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    ev = ctx["evidence"].get("sdf")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    if ev is None:
        sdf_files = ctx["scrape"].get("sdf_files") or 0
        note = f" (found {sdf_files} SDF file(s) in run dir; file presence is not GLS evidence)" if sdf_files else ""
        return "MISSING", "no SDF-annotated GLS evidence" + note, {"sources": sources, "observations": {"run_dir_sdf_files": sdf_files}}
    sources.append(str(ev.get("source", "SDF GLS evidence")))
    timing_viol = _to_int(_get(ev, "timing_violations", "timing_violations_count", "violations"))
    x_fail = _to_int(_get(ev, "x_prop_failures", "x_failures", "xprop_failures"))
    passed_flag = ev.get("passed")
    bit_exact = ev.get("bit_exact")
    status = ev.get("status")
    obs.update(
        {
            "passed_flag": passed_flag,
            "bit_exact": bit_exact,
            "timing_violations": timing_viol,
            "x_prop_failures": x_fail,
            "corners": ev.get("corners"),
        }
    )
    fail = (
        passed_flag is False
        or bit_exact is False
        or (isinstance(status, str) and status.upper() in ("FAIL", "FAILED"))
        or (timing_viol is not None and timing_viol > 0)
        or (x_fail is not None and x_fail > 0)
    )
    if fail:
        return (
            "FAIL",
            f"SDF GLS failures: timing_violations={timing_viol}, x_prop_failures={x_fail}, passed={passed_flag}, bit_exact={bit_exact}",
            {"sources": sources, "observations": obs},
        )
    if passed_flag is True or bit_exact is True:
        return "PASS", "SDF-annotated GLS bit-exact with 0 timing/X-prop failures", {"sources": sources, "observations": obs}
    if timing_viol == 0 and x_fail == 0:
        return "MISSING", "SDF GLS evidence lacks bit-exact/pass confirmation", {"sources": sources, "observations": obs}
    return "MISSING", "SDF GLS evidence lacks pass/timing-violation counts", {"sources": sources, "observations": obs}


def _eval_drc(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    record = ctx["metrics"]
    drc = record.get("drc", {})
    drc_ev = ctx["evidence"].get("drc")
    pnr = ctx["pnr_extra"]
    obs: dict[str, Any] = {}
    sources: list[str] = []
    route = _to_int(drc.get("route_drc_errors"))
    magic = _to_int(drc.get("magic_drc_errors"))
    klayout = _to_int(drc.get("klayout_drc_errors"))
    xor = _to_int(drc.get("xor_difference_count"))
    design_viol = _to_int(drc.get("design_violations"))
    illegal = _to_int(drc.get("illegal_overlaps"))

    def _take(name: str, value: int | None) -> None:
        nonlocal route, magic, klayout, xor, design_viol, illegal
        if value is None:
            return
        current = {
            "route": route,
            "magic": magic,
            "klayout": klayout,
            "xor": xor,
            "design_violations": design_viol,
            "illegal_overlaps": illegal,
        }[name]
        merged = value if current is None else max(current, value)
        if name == "route":
            route = merged
        elif name == "magic":
            magic = merged
        elif name == "klayout":
            klayout = merged
        elif name == "xor":
            xor = merged
        elif name == "design_violations":
            design_viol = merged
        else:
            illegal = merged

    if any(v is not None for v in (route, magic, klayout, xor, design_viol)):
        sources.append(str(record.get("source") or "metrics.json"))
    if drc_ev is not None:
        sources.append(str(drc_ev.get("source", "DRC evidence")))
        for key, name in (
            (("route_drc_errors", "route", "tritonroute_drc"), "route"),
            (("magic_drc_errors", "magic"), "magic"),
            (("klayout_drc_errors", "klayout"), "klayout"),
            (("xor_difference_count", "xor_difference", "xor"), "xor"),
            (("design_violations", "violations_total"), "design_violations"),
            (("illegal_overlaps",), "illegal_overlaps"),
        ):
            _take(name, _to_int(_get(drc_ev, *key)))
        if _to_int(_get(drc_ev, "violations", "errors", "total_violations")) is not None:
            _take("design_violations", _to_int(_get(drc_ev, "violations", "errors", "total_violations")))
        if drc_ev.get("passed") is True and all(
            v is None for v in (route, magic, klayout, xor, design_viol)
        ):
            route = 0
            magic = 0
        if drc_ev.get("passed") is False:
            return "FAIL", "DRC evidence reports passed=false", {"sources": list(dict.fromkeys(sources)), "observations": {"passed": False}}
    # Log-scraped DRC totals (parse_pnr_summary on LibreLane logs).
    log_route = _to_int(pnr.get("route_drc_errors"))
    if log_route is None and pnr.get("drc_violations") is not None:
        log_route = _to_int(pnr.get("drc_violations"))
    if log_route is not None:
        _take("route", log_route)
        sources.append("log scrape (parse_pnr_summary)")
    log_magic = _to_int(pnr.get("magic_drc_errors"))
    if log_magic is not None:
        _take("magic", log_magic)
    log_klayout = _to_int(pnr.get("klayout_drc_errors"))
    if log_klayout is not None:
        _take("klayout", log_klayout)
    log_xor = _to_int(pnr.get("xor_difference_count"))
    if log_xor is not None:
        _take("xor", log_xor)

    obs.update(
        {
            "route_drc_errors": route,
            "magic_drc_errors": magic,
            "klayout_drc_errors": klayout,
            "xor_difference_count": xor,
            "design_violations": design_viol,
            "illegal_overlaps": illegal,
        }
    )
    unique_sources = list(dict.fromkeys(sources))
    counts = [v for v in (route, magic, klayout, xor, design_viol, illegal) if v is not None]
    if not counts:
        return "MISSING", "no physical DRC evidence (metrics or --drc JSON)", {"sources": unique_sources, "observations": obs}
    positive = [k for k, v in obs.items() if v is not None and v > 0]
    if positive:
        return (
            "FAIL",
            "DRC violations: " + ", ".join(f"{k}={obs[k]}" for k in positive),
            {"sources": unique_sources, "observations": obs},
        )
    # Require at least one signoff DRC engine alongside routing DRC for PASS.
    if route is None:
        return "MISSING", "routing DRC count absent (only auxiliary checks reported)", {"sources": unique_sources, "observations": obs}
    if magic is None and klayout is None and xor is None and design_viol is None:
        return "MISSING", "route DRC=0 but no signoff DRC (Magic/KLayout/XOR) evidence", {"sources": unique_sources, "observations": obs}
    engines = [
        name
        for name, val in (
            ("route", route),
            ("magic", magic),
            ("klayout", klayout),
            ("XOR", xor),
            ("design_violations", design_viol),
            ("illegal_overlap", illegal),
        )
        if val is not None
    ]
    return (
        "PASS",
        "0 DRC violations across reported engines (" + ", ".join(engines) + ")",
        {"sources": unique_sources, "observations": obs},
    )


def _eval_lvs_antenna(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    record = ctx["metrics"]
    lvs = record.get("lvs", {})
    antenna = record.get("antenna", {})
    lvs_ev = ctx["evidence"].get("lvs")
    pnr = ctx["pnr_extra"]
    obs: dict[str, Any] = {}
    sources: list[str] = []
    lvs_errors = _to_int(lvs.get("errors"))
    antenna_count = _to_int(antenna.get("violation_count"))
    if lvs_errors is not None or antenna_count is not None:
        sources.append(str(record.get("source") or "metrics.json"))
    if pnr.get("lvs_errors") is not None:
        val = _to_int(pnr.get("lvs_errors"))
        lvs_errors = val if lvs_errors is None else max(lvs_errors, val)
        sources.append("log scrape (parse_pnr_summary)")
    if pnr.get("antenna_violations") is not None:
        val = _to_int(pnr.get("antenna_violations"))
        antenna_count = val if antenna_count is None else max(antenna_count, val)
        sources.append("log scrape (parse_pnr_summary)")
    if lvs_ev is not None:
        sources.append(str(lvs_ev.get("source", "LVS evidence")))
        ev_lvs = _to_int(_get(lvs_ev, "lvs_errors", "errors", "error_count"))
        if ev_lvs is not None:
            lvs_errors = ev_lvs if lvs_errors is None else max(lvs_errors, ev_lvs)
        ev_ant = _to_int(_get(lvs_ev, "antenna_violations", "antenna", "antenna_errors"))
        if ev_ant is not None:
            antenna_count = ev_ant if antenna_count is None else max(antenna_count, ev_ant)
        if lvs_ev.get("passed") is True and lvs_errors is None:
            lvs_errors = 0
        if lvs_ev.get("passed") is False:
            return "FAIL", "LVS evidence reports passed=false", {"sources": list(dict.fromkeys(sources)), "observations": {"passed": False}}
    obs.update(
        {
            "lvs_errors": lvs_errors,
            "lvs_device_difference": lvs.get("device_difference"),
            "lvs_unmatched_nets": lvs.get("unmatched_nets"),
            "antenna_violations": antenna_count,
            "antenna_violating_nets": antenna.get("violating_nets"),
            "antenna_violating_pins": antenna.get("violating_pins"),
        }
    )
    unique_sources = list(dict.fromkeys(sources))
    if lvs_errors is None and antenna_count is None:
        return "MISSING", "no LVS/antenna evidence", {"sources": unique_sources, "observations": obs}
    if (lvs_errors is not None and lvs_errors > 0) or (
        antenna_count is not None and antenna_count > 0
    ):
        return (
            "FAIL",
            f"LVS/antenna violations: lvs_errors={lvs_errors}, antenna={antenna_count}",
            {"sources": unique_sources, "observations": obs},
        )
    if lvs_errors is None:
        return "MISSING", "antenna clean but no LVS evidence", {"sources": unique_sources, "observations": obs}
    if antenna_count is None:
        return "MISSING", "LVS clean but no antenna evidence", {"sources": unique_sources, "observations": obs}
    return "PASS", "0 LVS errors and 0 antenna violations", {"sources": unique_sources, "observations": obs}


def _eval_pdn_ir_drop(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    record = ctx["metrics"]
    pg = record.get("power_grid", {})
    ev = ctx["evidence"].get("ir_drop")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    worst_drop = _to_float(pg.get("worst_drop_v"))
    violations = _to_int(pg.get("violation_count"))
    disconnected = _to_int(pg.get("disconnected_pin_count"))
    vdd = _to_float(pg.get("inferred_vdd_v"))
    budget_pct = 3.0
    budget_v: float | None = None
    passed_flag: bool | None = None
    applicable: bool | None = None

    if worst_drop is not None or violations is not None:
        sources.append(str(record.get("source") or "metrics.json"))
    if ev is not None:
        sources.append(str(ev.get("source", "IR drop evidence")))
        if ev.get("applicable") is False or ev.get("skipped") is True:
            applicable = False
        worst_ev = _to_float(
            _get(ev, "worst_drop_v", "ir_drop_worst_v", "worst_v", "drop_v", "ir_drop_v")
        )
        if worst_ev is not None:
            worst_drop = worst_ev
        budget_v_ev = _to_float(_get(ev, "budget_v", "ir_budget_v", "max_drop_v"))
        if budget_v_ev is not None:
            budget_v = budget_v_ev
        pct_ev = _to_float(_get(ev, "budget_pct", "ir_budget_pct"))
        if pct_ev is not None:
            budget_pct = pct_ev
        vdd_ev = _to_float(_get(ev, "vdd_v", "supply_voltage_v"))
        if vdd_ev is not None:
            vdd = vdd_ev
        viol_ev = _to_int(_get(ev, "violations", "pg_violations", "power_grid_violations"))
        if viol_ev is not None:
            violations = viol_ev
        disc_ev = _to_int(_get(ev, "disconnected_nodes", "disconnected_pins"))
        if disc_ev is not None:
            disconnected = disc_ev
        passed_flag = ev.get("passed")
        if passed_flag is True and violations is None and worst_drop is None and not ev.get("budget_v"):
            pass  # handled below: explicit pass with no numbers is still evidence

    if applicable is False:
        return "SKIPPED", "IR-drop evidence marks check not applicable", {"sources": list(dict.fromkeys(sources)), "observations": {"applicable": False}}

    if budget_v is None and vdd is not None:
        budget_v = vdd * budget_pct / 100.0

    obs.update(
        {
            "worst_drop_v": worst_drop,
            "vdd_v": vdd,
            "budget_pct": budget_pct,
            "budget_v": budget_v,
            "violation_count": violations,
            "disconnected_pin_count": disconnected,
            "passed_flag": passed_flag,
        }
    )
    unique_sources = list(dict.fromkeys(sources))

    if passed_flag is False:
        return "FAIL", "IR-drop evidence reports passed=false", {"sources": unique_sources, "observations": obs}
    if violations is not None and violations > 0:
        return "FAIL", f"power grid violations: {violations}", {"sources": unique_sources, "observations": obs}
    if disconnected is not None and disconnected > 0:
        return "FAIL", f"disconnected power-grid nodes/pins: {disconnected}", {"sources": unique_sources, "observations": obs}
    if worst_drop is not None and budget_v is not None and worst_drop > budget_v:
        return (
            "FAIL",
            f"IR drop {worst_drop:.6f} V exceeds budget {budget_v:.6f} V ({budget_pct:.2f}% of {vdd} V)",
            {"sources": unique_sources, "observations": obs},
        )
    if worst_drop is not None and budget_v is not None:
        if violations == 0 or violations is None:
            return (
                "PASS",
                f"IR drop {worst_drop:.6f} V <= budget {budget_v:.6f} V, {violations or 0} power-grid violations",
                {"sources": unique_sources, "observations": obs},
            )
        return "MISSING", "IR drop within budget but power-grid violation count missing", {"sources": unique_sources, "observations": obs}
    if passed_flag is True and violations is None:
        return "PASS", "IR-drop evidence reports passed=true", {"sources": unique_sources, "observations": obs}
    if violations == 0 and worst_drop is None:
        return "MISSING", "power-grid violations=0 but no IR-drop voltage measured", {"sources": unique_sources, "observations": obs}
    if worst_drop is not None and budget_v is None:
        return "MISSING", "IR drop reported but nominal VDD/budget unknown (pass --ir-drop budget_v)", {"sources": unique_sources, "observations": obs}
    return "MISSING", "no PDN continuity / IR-drop evidence", {"sources": unique_sources, "observations": obs}


def _eval_dft(ctx: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    ev = ctx["evidence"].get("dft")
    obs: dict[str, Any] = {}
    sources: list[str] = []
    if ev is None:
        return "MISSING", "no DFT/MBIST evidence (--dft JSON)", {"sources": sources, "observations": obs}
    sources.append(str(ev.get("source", "DFT evidence")))
    if ev.get("applicable") is False or ev.get("enabled") is False or ev.get("skipped") is True:
        return "SKIPPED", "block is not DFT-enabled (full-chip/DFT gate not applicable)", {"sources": sources, "observations": {"applicable": False}}
    coverage = _to_float(
        _get(ev, "stuck_at_coverage_pct", "coverage_pct", "fault_coverage_pct", "coverage")
    )
    mbist_passed = _get(ev, "mbist_passed", "mbist_pass", "mbist")
    if isinstance(mbist_passed, dict):
        mbist_passed = mbist_passed.get("passed")
    passed_flag = ev.get("passed")
    obs.update(
        {
            "stuck_at_coverage_pct": coverage,
            "mbist_passed": mbist_passed,
            "passed_flag": passed_flag,
        }
    )
    if passed_flag is False or mbist_passed is False or (coverage is not None and coverage <= 98.0):
        return (
            "FAIL",
            f"DFT/MBIST failure: stuck_at_coverage={coverage}%, mbist_passed={mbist_passed}",
            {"sources": sources, "observations": obs},
        )
    if coverage is None:
        return "MISSING", "DFT evidence lacks stuck-at coverage percentage", {"sources": sources, "observations": obs}
    if mbist_passed is None:
        return "MISSING", "DFT evidence lacks MBIST pass status", {"sources": sources, "observations": obs}
    if coverage > 98.0 and mbist_passed is True:
        return "PASS", f"stuck-at coverage {coverage:.2f}% > 98% and MBIST passed", {"sources": sources, "observations": obs}
    if passed_flag is True and coverage > 98.0:
        return "PASS", f"stuck-at coverage {coverage:.2f}% > 98% and DFT passed", {"sources": sources, "observations": obs}
    return "MISSING", "DFT/MBIST evidence incomplete", {"sources": sources, "observations": obs}


def _eval_skipped(
    number: int, gate_id: str, name: str, default_kind: str
) -> dict[str, Any]:
    return _gate(
        number,
        gate_id,
        name,
        "SKIPPED",
        "explicitly skipped via skip_gates",
        sources=["skip_gates"],
        observations={"skipped": True},
        measurement_kind=default_kind,
    )


# ---------------------------------------------------------------------------
# Public API: evaluate_signoff / render_scorecard_html
# ---------------------------------------------------------------------------


def evaluate_signoff(
    metrics: Any = None,
    *,
    design: str | None = None,
    measurement_kind: str | None = None,
    sta_report: Any = None,
    logs: Any = None,
    run_dir: str | Path | None = None,
    verif: Any = None,
    formal: Any = None,
    lec: Any = None,
    cdc: Any = None,
    cdc_rtl: list[str] | None = None,
    sdf: Any = None,
    ir_drop: Any = None,
    lint: Any = None,
    si: Any = None,
    drc: Any = None,
    lvs: Any = None,
    sdc: Any = None,
    dft: Any = None,
    drv: Any = None,
    skip_gates: list[str] | None = None,
    coverage_target: float = 95.0,
    source_name: str | None = None,
) -> dict[str, Any]:
    """Evaluate the 14-gate commercial signoff scorecard.

    See module docstring for the contract.  Returns a JSON-serializable
    scorecard dict with ``gates`` (14 entries), ``summary``, ``metrics21``,
    and a top-level declared ``measurement_kind``.
    """
    if measurement_kind is not None and measurement_kind not in MEASUREMENT_KINDS:
        raise ValueError(
            f"measurement_kind must be one of {MEASUREMENT_KINDS}, got {measurement_kind!r}"
        )
    if measurement_kind is None and isinstance(metrics, dict):
        declared = metrics.get("measurement_kind")
        if declared is not None and declared not in MEASUREMENT_KINDS:
            raise ValueError(
                f"declared measurement_kind {declared!r} invalid; must be one of {MEASUREMENT_KINDS}"
            )

    scrape = {
        "metrics": None,
        "metrics_path": None,
        "pnr_summary": {},
        "checks": {},
        "sdc": None,
        "sdf_files": 0,
        "sources": [],
    }
    if run_dir is not None:
        scrape = scrape_run_dir(run_dir)
    log_scrape = _scrape_logs(logs)
    merged_pnr: dict[str, Any] = {}
    _merge_non_none(merged_pnr, scrape.get("pnr_summary") or {})
    _merge_non_none(merged_pnr, log_scrape.get("pnr_summary") or {})
    merged_checks: dict[str, Any] = {}
    _merge_non_none(merged_checks, scrape.get("checks") or {})
    _merge_non_none(merged_checks, log_scrape.get("checks") or {})
    scrape["pnr_summary"] = merged_pnr
    scrape["checks"] = merged_checks
    scrape["sources"] = list(scrape.get("sources") or []) + list(log_scrape.get("sources") or [])

    metrics_source = metrics
    if metrics_source is None and scrape.get("metrics") is not None:
        metrics_source = scrape["metrics"]

    if metrics_source is None:
        record = _empty_metrics_record(design, measurement_kind)
    else:
        record = validate_metrics21(
            metrics_source,
            measurement_kind=measurement_kind,
            design=design,
            source_name=source_name or scrape.get("metrics_path"),
        )
        if not record.get("valid", False):
            raise ValueError(
                "invalid METRICS2.1 payload: " + "; ".join(record.get("errors", []))
            )

    sta_parsed: dict[str, Any] | None = None
    if sta_report is not None:
        if isinstance(sta_report, dict):
            sta_parsed = sta_report
        else:
            try:
                sta_parsed = neon_pnr_report.parse_sta_report(_read_text_source(sta_report))
            except Exception:  # noqa: BLE001 - tolerate malformed optional evidence
                sta_parsed = None

    evidence = {
        "lint": _load_json_object(lint, "lint"),
        "cdc": _load_json_object(cdc, "cdc"),
        "sdc": _load_json_object(sdc, "sdc"),
        "verif": _load_json_object(verif, "verif"),
        "formal": _load_json_object(formal, "formal"),
        "lec": _load_json_object(lec, "lec"),
        "drv": _load_json_object(drv, "drv"),
        "si": _load_json_object(si, "si"),
        "sdf": _load_json_object(sdf, "sdf"),
        "drc": _load_json_object(drc, "drc"),
        "lvs": _load_json_object(lvs, "lvs"),
        "ir_drop": _load_json_object(ir_drop, "ir_drop"),
        "dft": _load_json_object(dft, "dft"),
    }
    # Allow an explicit DRV dict through --drc? Keep clean: drv evidence can be
    # supplied by passing {"drv": {...}} inside --drc or metrics.  The --drc
    # dict may also carry max_* fields, consumed by _eval_drc only for DRC.

    default_kind = record["measurement_kind"]
    context = {
        "metrics": record,
        "evidence": evidence,
        "scrape": scrape,
        "pnr_extra": scrape.get("pnr_summary") or {},
        "sta_parsed": sta_parsed,
    }
    eval_fns = {
        "rtl_lint": lambda: _eval_rtl_lint(context),
        "cdc_rdc": lambda: _eval_cdc(context, cdc_rtl),
        "sdc_check_timing": lambda: _eval_sdc(context),
        "functional_coverage": lambda: _eval_functional_coverage(context, coverage_target),
        "formal_sby": lambda: _eval_formal(context),
        "post_route_lec": lambda: _eval_lec(context),
        "mcmm_timing": lambda: _eval_mcmm_timing(context),
        "drv_signoff": lambda: _eval_drv(context),
        "si_crosstalk": lambda: _eval_si(context),
        "sdf_gls": lambda: _eval_sdf_gls(context),
        "physical_drc": lambda: _eval_drc(context),
        "lvs_antenna": lambda: _eval_lvs_antenna(context),
        "pdn_ir_drop": lambda: _eval_pdn_ir_drop(context),
        "dft_mbist": lambda: _eval_dft(context),
    }

    skip_tokens: set[str] = set()
    for token in skip_gates or []:
        skip_tokens.add(str(token).strip().lower())

    gates: list[dict[str, Any]] = []
    evidence_key_by_gate = {
        "rtl_lint": "lint",
        "cdc_rdc": "cdc",
        "sdc_check_timing": "sdc",
        "functional_coverage": "verif",
        "formal_sby": "formal",
        "post_route_lec": "lec",
        "drv_signoff": "drv",
        "si_crosstalk": "si",
        "sdf_gls": "sdf",
        "physical_drc": "drc",
        "lvs_antenna": "lvs",
        "pdn_ir_drop": "ir_drop",
        "dft_mbist": "dft",
    }
    for number, gate_id, gate_name in GATE_SPECS:
        aliases = {gate_id.lower(), str(number), gate_name.lower()}
        if aliases & skip_tokens:
            gates.append(_eval_skipped(number, gate_id, gate_name, default_kind))
            continue
        status, reason, detail = eval_fns[gate_id]()
        gate_kind = default_kind
        ev_key = evidence_key_by_gate.get(gate_id)
        ev_for_kind = evidence.get(ev_key) if ev_key else None
        if isinstance(ev_for_kind, dict):
            gate_kind = _evidence_kind(ev_for_kind, default_kind, f"{ev_key}")
        elif gate_id == "drv_signoff" and isinstance(record.get("drv"), dict):
            declared = record["drv"].get("measurement_kind")
            if isinstance(declared, str):
                gate_kind = _evidence_kind(record["drv"], default_kind, "drv")
        gates.append(
            _gate(
                number,
                gate_id,
                gate_name,
                status,
                reason,
                sources=detail.get("sources", []),
                observations=detail.get("observations", {}),
                measurement_kind=gate_kind,
            )
        )

    counts = {status.lower(): 0 for status in GATE_STATUSES}
    for gate in gates:
        counts[gate["status"].lower()] += 1
    if counts["fail"] > 0:
        overall = "FAIL"
    elif counts["missing"] > 0:
        overall = "INCOMPLETE"
    else:
        overall = "PASS"

    limitations = [
        "Statuses are derived only from the supplied evidence; MISSING gates are "
        "not assumed clean and make the overall status INCOMPLETE.",
        "measurement_kind declares whether numbers are analytical proxies, ML "
        "surrogates, pre-route estimates, or post-route extracted silicon results.",
    ]
    if counts["missing"] > 0:
        limitations.append(
            f"{counts['missing']} gate(s) have no evidence and must be closed before tapeout."
        )

    scorecard: dict[str, Any] = {
        "schema": "SIGNOFF_SCORECARD/v1",
        "design": design or record.get("design"),
        "metrics21": record,
        "measurement_kind": record["measurement_kind"],
        "gates": gates,
        "summary": {
            "total_gates": len(gates),
            "pass": counts["pass"],
            "fail": counts["fail"],
            "skipped": counts["skipped"],
            "missing": counts["missing"],
            "overall": overall,
        },
        "limitations": limitations,
        "sources": {
            "metrics": scrape.get("metrics_path") or record.get("source"),
            "scraped": sorted(set(str(s) for s in scrape.get("sources", []) if s)),
        },
    }
    return scorecard


# ---------------------------------------------------------------------------
# HTML report renderer & console summary
# ---------------------------------------------------------------------------


_STATUS_CLASS = {
    "PASS": "ok",
    "FAIL": "bad",
    "SKIPPED": "muted",
    "MISSING": "warn",
}


def _esc(value: Any) -> str:
    text = html.escape(str(value))
    return text.replace("\n", "<br>")


def _obs_summary(observations: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, value in observations.items():
        if value is None:
            continue
        if isinstance(value, dict):
            if not value:
                continue
            compact = ", ".join(f"{k}={v}" for k, v in list(value.items())[:6])
            if len(value) > 6:
                compact += ", ..."
            parts.append(f"{key}: {{{html.escape(compact)}}}")
        elif isinstance(value, list):
            if not value:
                continue
            parts.append(f"{key}: {html.escape('; '.join(str(v) for v in value[:4]))}")
        else:
            parts.append(f"{key}: {html.escape(str(value))}")
    return "<br>".join(parts) if parts else '<span class="muted">&mdash;</span>'


def render_scorecard_html(scorecard: dict[str, Any]) -> str:
    """Render a self-contained offline HTML signoff scorecard report."""
    summary = scorecard.get("summary", {})
    overall = str(summary.get("overall", "INCOMPLETE"))
    overall_cls = {"PASS": "ok", "FAIL": "bad", "INCOMPLETE": "warn"}.get(overall, "warn")
    kind = str(scorecard.get("measurement_kind", "unknown"))
    metrics21 = scorecard.get("metrics21") or {}
    gates = scorecard.get("gates") or []

    rows: list[str] = []
    for gate in gates:
        status = str(gate.get("status", "MISSING"))
        cls = _STATUS_CLASS.get(status, "warn")
        evidence = gate.get("evidence") or {}
        sources = evidence.get("sources") or []
        observations = evidence.get("observations") or {}
        rows.append(
            "<tr>"
            f"<td>{int(gate.get('number', 0))}</td>"
            f"<td><code>{_esc(gate.get('id', ''))}</code><br><span class=\"muted\">{_esc(gate.get('name', ''))}</span></td>"
            f"<td><span class=\"badge {cls}\">{_esc(status)}</span></td>"
            f"<td>{_esc(gate.get('reason', ''))}</td>"
            f"<td class=\"obs\">{_obs_summary(observations)}"
            + (
                f"<div class=\"muted\">sources: {_esc(', '.join(str(s) for s in sources))}</div>"
                if sources
                else ""
            )
            + "</td>"
            f"<td><span class=\"kind\">{_esc(gate.get('measurement_kind', kind))}</span></td>"
            "</tr>"
        )

    limitations = scorecard.get("limitations") or []
    limitations_html = (
        "<ul>" + "".join(f"<li>{_esc(item)}</li>" for item in limitations) + "</ul>"
        if limitations
        else "<p class=\"muted\">None recorded.</p>"
    )
    safe_json = json.dumps(scorecard, allow_nan=False).translate(
        str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026"})
    )
    design = scorecard.get("design") or "N/A"
    metrics_state = "valid" if metrics21.get("valid") else ("absent" if metrics21.get("present") is False else "invalid")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>NeonSilicon · Signoff Scorecard · {_esc(design)}</title>
<style>
:root {{
  --bg: #0b1117; --panel: #121b24; --panel-alt: #16222e; --edge: #243342;
  --ink: #e6edf3; --muted: #8b9bb0; --mint: #56f0b8;
  --ok-bg: #123629; --ok-fg: #56f0b8; --bad-bg: #3d161b; --bad-fg: #ff7b72;
  --warn-bg: #3a2b10; --warn-fg: #f5b942;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--ink);
  font: 14px/1.5 system-ui, -apple-system, sans-serif; font-variant-numeric: tabular-nums; }}
header {{ background: #070b10; border-bottom: 1px solid var(--edge); }}
.wrap {{ width: min(1280px, 96%); margin: 0 auto; }}
header .wrap {{ display: flex; justify-content: space-between; align-items: center;
  padding: 16px 0; gap: 12px; flex-wrap: wrap; }}
.brand {{ font-size: 20px; font-weight: 700; letter-spacing: -0.4px; }}
.brand span {{ color: var(--mint); }}
.kicker {{ font: 600 11px/1.4 ui-monospace, monospace; text-transform: uppercase;
  letter-spacing: 1px; color: var(--muted); }}
main {{ padding: 24px 0 42px; display: grid; gap: 18px; }}
section.card {{ background: var(--panel); border: 1px solid var(--edge);
  border-radius: 12px; padding: 20px; }}
h2 {{ margin: 0 0 14px; font-size: 16px; letter-spacing: -0.2px; }}
.grid-5 {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }}
.stat {{ background: var(--panel-alt); border: 1px solid var(--edge);
  border-radius: 10px; padding: 14px; }}
.label {{ display: block; font: 600 11px/1.3 ui-monospace, monospace;
  text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); }}
.stat strong {{ display: block; font-size: 22px; margin: 6px 0 4px; }}
.sub, .muted {{ font-size: 12px; color: var(--muted); }}
.badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px;
  font: 700 10px/1.4 ui-monospace, monospace; letter-spacing: 0.5px; }}
.badge.ok {{ background: var(--ok-bg); color: var(--ok-fg); }}
.badge.bad {{ background: var(--bad-bg); color: var(--bad-fg); }}
.badge.warn {{ background: var(--warn-bg); color: var(--warn-fg); }}
.badge.muted {{ background: #1c2834; color: var(--muted); }}
.kind {{ font: 600 11px/1.4 ui-monospace, monospace; color: var(--mint); }}
code {{ font: 12px/1.4 ui-monospace, monospace; color: var(--mint); overflow-wrap: anywhere; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; text-align: left; font-size: 13px; }}
th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--edge); vertical-align: top; }}
th {{ color: var(--muted); font: 600 11px/1.3 ui-monospace, monospace;
  text-transform: uppercase; letter-spacing: 0.7px; }}
td.obs {{ font-size: 12px; color: var(--muted); }}
ul {{ margin: 0; padding-left: 20px; }}
@media (max-width: 900px) {{ .grid-5 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="brand">neon<span>Silicon</span></div>
    <span class="kicker">Unified Commercial Signoff Cockpit &middot; 14-Gate Scorecard</span>
  </div>
</header>
<main class="wrap">
  <section class="card" id="summary">
    <h2>Signoff Summary &mdash; {_esc(design)}</h2>
    <div class="grid-5">
      <div class="stat"><span class="label">Overall</span><strong><span class="badge {overall_cls}">{_esc(overall)}</span></strong><span class="sub">14 commercial gates</span></div>
      <div class="stat"><span class="label">PASS</span><strong>{int(summary.get('pass', 0))}</strong><span class="sub">evidence-backed</span></div>
      <div class="stat"><span class="label">FAIL</span><strong>{int(summary.get('fail', 0))}</strong><span class="sub">violations present</span></div>
      <div class="stat"><span class="label">SKIPPED</span><strong>{int(summary.get('skipped', 0))}</strong><span class="sub">explicitly not applicable</span></div>
      <div class="stat"><span class="label">MISSING</span><strong>{int(summary.get('missing', 0))}</strong><span class="sub">no evidence supplied</span></div>
    </div>
    <p class="sub">Measurement kind: <span class="kind">{_esc(kind)}</span> &middot; METRICS2.1 source: {_esc(metrics21.get('source_format', 'unknown'))} ({_esc(metrics_state)}) &middot; design: {_esc(design)}</p>
  </section>
  <section class="card" id="gates">
    <h2>14-Gate Commercial Signoff Checklist</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>#</th><th>Gate</th><th>Status</th><th>Evidence / Reason</th><th>Observations</th><th>Measurement Kind</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
  </section>
  <section class="card" id="limitations">
    <h2>Honest Limitations</h2>
    {limitations_html}
  </section>
</main>
<script type="application/json" id="scorecard-data">{safe_json}</script>
</body>
</html>
"""


def format_console_summary(scorecard: dict[str, Any]) -> str:
    summary = scorecard.get("summary", {})
    lines = [
        "=== NeonSilicon Commercial Signoff Scorecard ===",
        f"Design: {scorecard.get('design') or 'N/A'} | Overall: {summary.get('overall', 'INCOMPLETE')} | "
        f"measurement_kind: {scorecard.get('measurement_kind')}",
        f"Gates: PASS={summary.get('pass', 0)} FAIL={summary.get('fail', 0)} "
        f"SKIPPED={summary.get('skipped', 0)} MISSING={summary.get('missing', 0)} "
        f"(of {summary.get('total_gates', len(scorecard.get('gates', [])))})",
    ]
    for gate in scorecard.get("gates", []):
        lines.append(
            f"  {int(gate.get('number', 0)):>2} [{gate.get('status')}] "
            f"{gate.get('name')} ({gate.get('id')}): {gate.get('reason')}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="NeonSilicon unified commercial signoff cockpit (14-gate scorecard + METRICS2.1)."
    )
    parser.add_argument("metrics", nargs="?", type=Path, help="Path to metrics.json (LibreLane final/metrics.json or OpenROAD/ad-hoc JSON)")
    parser.add_argument("--metrics", dest="metrics_opt", type=Path, help="Path to metrics.json (same as positional)")
    parser.add_argument("--design", help="Design name (defaults to metrics design field)")
    parser.add_argument("--measurement-kind", choices=MEASUREMENT_KINDS, help="Override declared measurement_kind")
    parser.add_argument("--sta-report", type=Path, help="OpenSTA / LibreLane timing report text file")
    parser.add_argument("--logs", type=Path, nargs="+", help="Log file(s) to scrape with neon_pnr_report parsers")
    parser.add_argument("--run-dir", type=Path, help="LibreLane/OpenROAD run directory (scrapes final/metrics.json, flow.log, checks.rpt)")
    parser.add_argument("--lint", type=Path, help="RTL lint evidence JSON")
    parser.add_argument("--cdc", type=Path, help="Static CDC/RDC evidence JSON (from neon_lint_cdc)")
    parser.add_argument("--cdc-rtl", type=Path, nargs="+", help="RTL paths to try with optional neon_lint_cdc module")
    parser.add_argument("--sdc", type=Path, help="SDC check_timing evidence JSON")
    parser.add_argument("--verif", type=Path, help="Functional + coverage evidence JSON")
    parser.add_argument("--formal", type=Path, help="Formal sby evidence JSON")
    parser.add_argument("--lec", type=Path, help="Post-route LEC evidence JSON")
    parser.add_argument("--si", type=Path, help="SI/crosstalk evidence JSON")
    parser.add_argument("--sdf", type=Path, help="SDF-annotated GLS evidence JSON")
    parser.add_argument("--drc", type=Path, help="Physical DRC evidence JSON")
    parser.add_argument("--drv", type=Path, help="Electrical DRV (max-slew/cap/fanout) evidence JSON")
    parser.add_argument("--lvs", type=Path, help="LVS + antenna evidence JSON")
    parser.add_argument("--ir-drop", dest="ir_drop", type=Path, help="PDN / IR-drop evidence JSON")
    parser.add_argument("--dft", type=Path, help="DFT / MBIST evidence JSON")
    parser.add_argument("--skip-gates", help="Comma-separated gate ids/numbers to mark SKIPPED (e.g. cdc_rdc,dft_mbist)")
    parser.add_argument("--coverage-target", type=float, default=95.0, help="Functional coverage target %% (default 95)")
    parser.add_argument("--fail-on-incomplete", action="store_true", help="Return non-zero exit code for INCOMPLETE status too")
    parser.add_argument("--out-dir", type=Path, default=Path("."), help="Directory for signoff_scorecard.json/signoff_report.html (default cwd)")
    parser.add_argument("--json", dest="json_out", type=Path, help="Explicit scorecard JSON output path")
    parser.add_argument("--html", dest="html_out", type=Path, help="Explicit HTML report output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    metrics_path = args.metrics_opt or args.metrics
    skip_gates = (
        [tok.strip() for tok in args.skip_gates.split(",") if tok.strip()]
        if args.skip_gates
        else None
    )
    try:
        design_name = args.design
        if design_name is None and metrics_path is not None:
            parts = Path(metrics_path).resolve().parts
            if "asic" in parts:
                idx = parts.index("asic")
                if idx + 1 < len(parts):
                    design_name = parts[idx + 1]
        scorecard = evaluate_signoff(
            metrics=metrics_path,
            design=design_name,
            measurement_kind=args.measurement_kind,
            sta_report=args.sta_report,
            logs=args.logs,
            run_dir=args.run_dir,
            verif=args.verif,
            formal=args.formal,
            lec=args.lec,
            cdc=args.cdc,
            cdc_rtl=[str(p) for p in args.cdc_rtl] if args.cdc_rtl else None,
            sdf=args.sdf,
            ir_drop=args.ir_drop,
            lint=args.lint,
            si=args.si,
            drc=args.drc,
            drv=args.drv,
            lvs=args.lvs,
            sdc=args.sdc,
            dft=args.dft,
            skip_gates=skip_gates,
            coverage_target=args.coverage_target,
        )
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        print(f"neon_signoff error: {exc}", file=sys.stderr)
        return 2

    out_json = args.json_out or (args.out_dir / "signoff_scorecard.json")
    out_html = args.html_out or (args.out_dir / "signoff_report.html")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(scorecard, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_scorecard_html(scorecard), encoding="utf-8")

    print(format_console_summary(scorecard))
    print(f"Scorecard JSON: {out_json}")
    print(f"HTML report:    {out_html}")

    overall = scorecard.get("summary", {}).get("overall", "INCOMPLETE")
    if overall == "FAIL":
        return 1
    if overall == "INCOMPLETE" and args.fail_on_incomplete:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
