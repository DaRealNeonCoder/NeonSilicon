#!/usr/bin/env python3
"""Fixed commercial-benchmark regression suite (Part 2, Phase B5).

Tracks a locked 6-design x 4-PDK commercial-benchmark matrix:
  * Arithmetic:   ``mxdot_fma``, ``vec_add_fp32``
  * Control/mem:  ``sdram_ctrl``, ``weight_dma_burst``
  * SoC/tile:     ``gpt_oss_top``, ``mxdot_gemm_tile``
  * Target PDKs:  ``sky130A``, ``gf180mcuD``, ``ihp-sg13g2``, ``asap7``

Design rules (Rule of Iron):
  * Honesty is paramount: only real extracted ``metrics.json`` artifacts
    (LibreLane ``final/metrics.json`` or ASAP7 ``metrics.json``) are ingested
    with ``status: "measured"``.  Design x PDK pairs without a matching
    completed run are recorded as ``status: "unhardened"`` and
    ``measurement_kind: "missing"`` with ``null`` PPA fields — never
    fabricated or extrapolated.
  * Strict identity checks: a run whose ``DESIGN_NAME`` does not match the
    benchmark's ``top_module`` is never attributed to that benchmark (e.g.,
    ``asic/weight_dma`` hardens ``weight_dma``, not ``weight_dma_burst``;
    ``asic/neon_mxdot`` hardens ``tt_um_neon_mxdot``, not standalone
    ``mxdot_fma``).
  * Reuses ``tools/neon_signoff.py`` METRICS2.1 normalization/validation for
    LibreLane payloads.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

try:
    from tools import neon_signoff
except ImportError:  # pragma: no cover - direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools import neon_signoff


SCHEMA_NAME = "NEONSILICON_BENCH_SUITE"
SCHEMA_VERSION = "1.0"
SUITE_NAME = "neonsilicon-commercial-bench-v1"

PDKS: tuple[str, ...] = ("sky130A", "gf180mcuD", "ihp-sg13g2", "asap7")
LIBRELANE_PDKS: tuple[str, ...] = ("sky130A", "gf180mcuD", "ihp-sg13g2")
CATEGORIES: tuple[str, ...] = ("arithmetic", "control_mem", "soc_tile")
ENTRY_STATUSES: tuple[str, ...] = ("measured", "unhardened")
ENTRY_MEASUREMENT_KINDS: tuple[str, ...] = (
    "post_route_extracted",
    "pre_route_estimate",
    "missing",
)

PPA_FIELDS: tuple[str, ...] = (
    "fmax_mhz",
    "setup_ws_ns",
    "setup_wns_ns",
    "setup_tns_ns",
    "hold_ws_ns",
    "hold_wns_ns",
    "core_area_um2",
    "die_area_um2",
    "stdcell_area_um2",
    "instance_count",
    "utilization_pct",
    "wirelength_um",
    "power_total_w",
    "drc_errors",
    "lvs_errors",
    "antenna_violations",
    "max_slew_violations",
    "max_cap_violations",
    "max_fanout_violations",
)

DEFAULT_THRESHOLDS: dict[str, float | int] = {
    "max_wns_regression_ns": 0.0,
    "max_area_increase_pct": 5.0,
    "max_power_increase_pct": 5.0,
    "max_drc_increase": 0,
    "max_lvs_increase": 0,
    "max_antenna_increase": 0,
    "max_drv_increase": 0,
}


@dataclass(frozen=True)
class DesignSpec:
    """Locked benchmark design manifest entry."""

    name: str
    top_module: str
    category: str
    rtl_files: tuple[str, ...]
    asic_dir: str
    asap7_route_dir: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rtl_files"] = list(self.rtl_files)
        return data


BENCHMARK_DESIGNS: tuple[DesignSpec, ...] = (
    DesignSpec(
        name="mxdot_fma",
        top_module="mxdot_fma",
        category="arithmetic",
        rtl_files=("neon_mxdot/rtl/mxdot_fma.sv",),
        asic_dir="asic/mxdot_fma",
        asap7_route_dir="build/route/mxdot_fma",
        notes=(
            "Standalone MXFP4 fused multiply-add unit. Note: asic/neon_mxdot "
            "hardens the full tt_um_neon_mxdot TinyTapeout wrapper (not "
            "standalone mxdot_fma) and is intentionally excluded; "
            "build/route/mxdot_fma is ingested only when METRICS2.1 "
            "metrics.json is present."
        ),
    ),
    DesignSpec(
        name="vec_add_fp32",
        top_module="vec_add_fp32",
        category="arithmetic",
        rtl_files=("rtl/norm/vec_add_fp32.sv",),
        asic_dir="asic/vec_add_fp32",
        asap7_route_dir="build/route/vec_add_fp32",
        notes="Pipelined FP32 vector adder.",
    ),
    DesignSpec(
        name="sdram_ctrl",
        top_module="sdram_ctrl",
        category="control_mem",
        rtl_files=("rtl/mem/sdram_ctrl.sv",),
        asic_dir="asic/sdram_ctrl",
        asap7_route_dir="build/route/sdram_ctrl",
        notes="SDRAM memory controller.",
    ),
    DesignSpec(
        name="weight_dma_burst",
        top_module="weight_dma_burst",
        category="control_mem",
        rtl_files=("rtl/mem/weight_dma_burst.sv",),
        asic_dir="asic/weight_dma_burst",
        asap7_route_dir="build/route/weight_dma_burst",
        notes=(
            "Pipelined multi-outstanding burst weight DMA "
            "(rtl/mem/weight_dma_burst.sv). Note: asic/weight_dma hardens the "
            "legacy single-outstanding weight_dma (rtl/mem/weight_dma.sv) and "
            "is intentionally NOT mapped to weight_dma_burst."
        ),
    ),
    DesignSpec(
        name="gpt_oss_top",
        top_module="gpt_oss_top",
        category="soc_tile",
        rtl_files=(
            "rtl/ctrl/layer_sequencer.sv",
            "rtl/norm/rmsnorm_lut.sv",
            "rtl/attn/rope_yarn.sv",
            "rtl/attn/kv_cache_ring.sv",
            "rtl/attn/online_softmax_sink.sv",
            "rtl/moe/router_top4.sv",
            "rtl/act/swiglu_pwl64.sv",
            "rtl/norm/vec_add_fp32.sv",
            "rtl/top/gpt_oss_top.sv",
        ),
        asic_dir="asic/gpt_oss_top",
        asap7_route_dir="build/route/gpt_oss_top",
        notes=(
            "Full GPT-OSS transformer SoC top. Partial LibreLane runs without "
            "final/metrics.json are treated as unhardened."
        ),
    ),
    DesignSpec(
        name="mxdot_gemm_tile",
        top_module="mxdot_gemm_tile",
        category="soc_tile",
        rtl_files=("rtl/mx/mxdot_gemm_tile.sv",),
        asic_dir="asic/mxdot_gemm_tile",
        asap7_route_dir="build/route/mxdot_gemm_tile",
        notes="32-element MXFP4 GEMM reduction tile.",
    ),
)

DESIGN_BY_NAME: dict[str, DesignSpec] = {d.name: d for d in BENCHMARK_DESIGNS}


# ---------------------------------------------------------------------------
# Small numeric / git / path helpers
# ---------------------------------------------------------------------------


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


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


def _round_opt(value: float | None, digits: int = 6) -> float | None:
    if value is None:
        return None
    return round(float(value), digits)


def _empty_ppa() -> dict[str, None]:
    return {field: None for field in PPA_FIELDS}


def _relpath(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _git_metadata(repo_root: Path) -> tuple[str | None, bool | None]:
    try:
        rev = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        git_rev = rev.stdout.strip() if rev.returncode == 0 and rev.stdout.strip() else None
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        git_dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return git_rev, git_dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _normalize_pdk_name(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    val = raw.strip()
    if not val:
        return None
    lower = val.lower()
    if lower in ("sky130", "sky130a", "sky130hd"):
        return "sky130A"
    if lower in ("gf180", "gf180mcu", "gf180mcud"):
        return "gf180mcuD"
    if lower in ("ihp-sg13g2", "ihp_sg13g2", "sg13g2"):
        return "ihp-sg13g2"
    if lower == "asap7":
        return "asap7"
    return None


def _infer_librelane_pdk(
    payload: dict[str, Any], resolved: dict[str, Any] | None, path: Path
) -> str | None:
    if isinstance(resolved, dict):
        pdk = _normalize_pdk_name(resolved.get("PDK"))
        if pdk:
            return pdk
        scl = str(resolved.get("STD_CELL_LIBRARY", "")).lower()
        if "sky130" in scl:
            return "sky130A"
        if "gf180" in scl:
            return "gf180mcuD"
        if "sg13g2" in scl:
            return "ihp-sg13g2"
    for part in path.parts:
        pdk = _normalize_pdk_name(part)
        if pdk:
            return pdk
    # Corner voltage heuristic as last resort.
    corners = [k.split("__corner:", 1)[1] for k in payload if "__corner:" in k]
    if any("5v00" in c or "4v50" in c or "5v50" in c for c in corners):
        return "gf180mcuD"
    if any("1v80" in c or "1v60" in c or "1v95" in c for c in corners):
        return "sky130A"
    if any("1v20" in c or "1v08" in c or "1v32" in c for c in corners):
        return "ihp-sg13g2"
    return None


# ---------------------------------------------------------------------------
# Metric parsers (LibreLane METRICS2.1 + ASAP7 native OpenROAD METRICS2.1)
# ---------------------------------------------------------------------------


def _parse_librelane_entry(
    spec: DesignSpec,
    pdk: str,
    metrics_path: Path,
    repo_root: Path,
    resolved: dict[str, Any] | None,
) -> dict[str, Any] | None:
    try:
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None

    # Strict identity check: never misattribute a different DESIGN_NAME.
    if isinstance(resolved, dict) and resolved.get("DESIGN_NAME"):
        if str(resolved["DESIGN_NAME"]) != spec.top_module:
            return None

    # LibreLane/OpenSTA legitimately emits Infinity for unused r2r slack keys
    # (e.g. timing__setup_r2r__ws__corner:*) when no r2r path exists in a corner.
    # Strip non-finite floats to None before METRICS2.1 normalization while
    # preserving strict finite-value checks on all extracted PPA fields.
    sanitized = {
        k: (None if isinstance(v, float) and not math.isfinite(v) else v)
        for k, v in raw.items()
    }

    validated = neon_signoff.validate_metrics21(
        sanitized, design=spec.top_module, source_name=_relpath(metrics_path, repo_root)
    )
    if not validated.get("valid"):
        return None

    timing = validated["timing"]
    area = validated["area"]
    # LibreLane also writes final/metrics.json for --to Verilator.Lint.
    # A resolved clock and a clean lint report alone provide no physical PPA.
    if not any((_to_float(area.get(k)) or 0) > 0 for k in
               ("die_area_um2", "core_area_um2", "stdcell_area_um2")):
        return None
    drv = validated["drv"]
    drc = validated["drc"]
    lvs = validated["lvs"]
    antenna = validated["antenna"]
    power = validated["power"]

    clock_period_ns = _to_float(resolved.get("CLOCK_PERIOD")) if isinstance(resolved, dict) else None
    setup_ws_ns = _to_float(timing.get("setup_ws_ns"))
    setup_wns_ns = _to_float(timing.get("setup_wns_ns"))
    if setup_wns_ns is None and setup_ws_ns is not None:
        setup_wns_ns = min(0.0, setup_ws_ns)
    setup_tns_ns = _to_float(timing.get("setup_tns_ns"))
    hold_ws_ns = _to_float(timing.get("hold_ws_ns"))
    hold_wns_ns = _to_float(timing.get("hold_wns_ns"))
    if hold_wns_ns is None and hold_ws_ns is not None:
        hold_wns_ns = min(0.0, hold_ws_ns)

    fmax_mhz: float | None = None
    if clock_period_ns is not None and setup_ws_ns is not None:
        eff_period_ns = clock_period_ns - setup_ws_ns
        if eff_period_ns > 0.0:
            fmax_mhz = round(1000.0 / eff_period_ns, 4)

    wirelength_um = _to_float(raw.get("route__wirelength"))
    if wirelength_um is None:
        wirelength_um = _to_float(raw.get("route__wirelength__estimated"))

    run_dir = metrics_path.parent.parent if metrics_path.parent.name == "final" else metrics_path.parent
    run_tag = run_dir.name
    std_cell_lib = (
        str(resolved["STD_CELL_LIBRARY"])
        if isinstance(resolved, dict) and resolved.get("STD_CELL_LIBRARY")
        else None
    )

    ppa = {
        "fmax_mhz": fmax_mhz,
        "setup_ws_ns": _round_opt(setup_ws_ns),
        "setup_wns_ns": _round_opt(setup_wns_ns),
        "setup_tns_ns": _round_opt(setup_tns_ns),
        "hold_ws_ns": _round_opt(hold_ws_ns),
        "hold_wns_ns": _round_opt(hold_wns_ns),
        "core_area_um2": _round_opt(_to_float(area.get("core_area_um2")), 4),
        "die_area_um2": _round_opt(_to_float(area.get("die_area_um2")), 4),
        "stdcell_area_um2": _round_opt(_to_float(area.get("stdcell_area_um2")), 4),
        "instance_count": _to_int(area.get("cell_count")),
        "utilization_pct": _round_opt(_to_float(area.get("utilization_pct")), 4),
        "wirelength_um": _round_opt(wirelength_um, 4),
        "power_total_w": _round_opt(_to_float(power.get("total_w")), 9),
        "drc_errors": _to_int(drc.get("total_violations")),
        "lvs_errors": _to_int(lvs.get("errors")),
        "antenna_violations": _to_int(antenna.get("violation_count")),
        "max_slew_violations": _to_int(drv.get("max_slew_violations")),
        "max_cap_violations": _to_int(drv.get("max_cap_violations")),
        "max_fanout_violations": _to_int(drv.get("max_fanout_violations")),
    }

    mkind = validated.get("measurement_kind")
    if mkind not in ("post_route_extracted", "pre_route_estimate"):
        mkind = "pre_route_estimate"

    return {
        "design": spec.name,
        "top_module": spec.top_module,
        "category": spec.category,
        "pdk": pdk,
        "status": "measured",
        "measurement_kind": mkind,
        "run_tag": run_tag,
        "metrics_path": _relpath(metrics_path, repo_root),
        "std_cell_library": std_cell_lib,
        "clock_period_ns": clock_period_ns,
        "ppa": ppa,
        "notes": spec.notes,
    }


def _parse_asap7_entry(
    spec: DesignSpec,
    metrics_path: Path,
    repo_root: Path,
) -> dict[str, Any] | None:
    try:
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict) or not raw:
        return None

    mkind = raw.get("measurement_kind")
    if mkind not in ("post_route_extracted", "pre_route_estimate"):
        return None

    # Identify corner prefixes emitted by tools/asap7_metrics.py.
    corners = [
        c
        for c in ("TT", "SS", "FF")
        if any(k.startswith(f"extracted_{c}__") for k in raw)
    ]
    stage_prefixes = [f"extracted_{c}__" for c in corners] or [
        "detailed_route__",
        "global_route__",
        "",
    ]

    def _min_metric_ps_to_ns(suffix: str) -> float | None:
        vals = []
        for pref in stage_prefixes:
            v = _to_float(raw.get(f"{pref}{suffix}"))
            if v is not None:
                vals.append(v / 1000.0)
        return min(vals) if vals else None

    def _max_int_metric(suffix: str) -> int | None:
        vals = []
        for pref in stage_prefixes:
            v = _to_int(raw.get(f"{pref}{suffix}"))
            if v is not None:
                vals.append(v)
        return max(vals) if vals else None

    def _first_float_metric(suffixes: tuple[str, ...]) -> float | None:
        for pref in stage_prefixes:
            for suf in suffixes:
                v = _to_float(raw.get(f"{pref}{suf}"))
                if v is not None:
                    return v
        return None

    setup_ws_ns = _min_metric_ps_to_ns("timing__setup__ws")
    setup_wns_ns = min(0.0, setup_ws_ns) if setup_ws_ns is not None else None
    setup_tns_ns = _min_metric_ps_to_ns("timing__setup__tns")
    hold_ws_ns = _min_metric_ps_to_ns("timing__hold__ws")
    hold_wns_ns = min(0.0, hold_ws_ns) if hold_ws_ns is not None else None

    # Prefer the TT all-path metric. JSON key order must not let a
    # register-only frequency override the value used by the scorecard.
    fmax_mhz: float | None = None
    for pref in ("extracted_TT__", *stage_prefixes):
        for k in sorted(raw):
            if not k.startswith(pref):
                continue
            rest = k[len(pref) :]
            if rest.startswith("timing__reg_to_reg__fmax") or rest.startswith("timing__fmax"):
                fval = _to_float(raw[k])
                if fval is not None and fval > 0.0:
                    fmax_mhz = round(fval / 1e6 if fval > 1e5 else fval, 4)
                    break
        if fmax_mhz is not None:
            break

    die_area = _first_float_metric(("design__die__area",))
    core_area = _first_float_metric(("design__core__area",))
    stdcell_area = _first_float_metric(
        ("design__instance__area__stdcell", "design__instance__area")
    )
    inst_count = _to_int(
        _first_float_metric(
            ("design__instance__count__stdcell", "design__instance__count")
        )
    )
    raw_util = _first_float_metric(
        ("design__instance__utilization__stdcell", "design__instance__utilization")
    )
    util_pct = (
        round(raw_util * 100.0, 4)
        if raw_util is not None and raw_util <= 1.0
        else _round_opt(raw_util, 4)
    )

    wirelength = _to_float(raw.get("detailed_route__route__wirelength"))
    if wirelength is None:
        wirelength = _to_float(raw.get("route__wirelength"))

    drc_errors = _to_int(raw.get("detailed_route__route__drc_errors"))
    if drc_errors is None:
        drc_errors = _to_int(raw.get("route__drc_errors"))

    power_total = _first_float_metric(("power__total",))
    max_slew = _max_int_metric("design__max_slew_violation__count")
    max_cap = _max_int_metric("design__max_cap_violation__count")
    max_fanout = _max_int_metric("design__max_fanout_violation__count")

    # Require at least one recognized PPA metric so garbage JSON is rejected.
    if all(
        v is None
        for v in (setup_ws_ns, fmax_mhz, die_area, core_area, inst_count, drc_errors)
    ):
        return None

    ppa = {
        "fmax_mhz": fmax_mhz,
        "setup_ws_ns": _round_opt(setup_ws_ns),
        "setup_wns_ns": _round_opt(setup_wns_ns),
        "setup_tns_ns": _round_opt(setup_tns_ns),
        "hold_ws_ns": _round_opt(hold_ws_ns),
        "hold_wns_ns": _round_opt(hold_wns_ns),
        "core_area_um2": _round_opt(core_area, 4),
        "die_area_um2": _round_opt(die_area, 4),
        "stdcell_area_um2": _round_opt(stdcell_area, 4),
        "instance_count": inst_count,
        "utilization_pct": util_pct,
        "wirelength_um": _round_opt(wirelength, 4),
        "power_total_w": _round_opt(power_total, 9),
        "drc_errors": drc_errors,
        "lvs_errors": None,
        "antenna_violations": _to_int(raw.get("detailed_route__route__antenna_violation_count")),
        "max_slew_violations": max_slew,
        "max_cap_violations": max_cap,
        "max_fanout_violations": max_fanout,
    }

    return {
        "design": spec.name,
        "top_module": spec.top_module,
        "category": spec.category,
        "pdk": "asap7",
        "status": "measured",
        "measurement_kind": mkind,
        "run_tag": metrics_path.parent.name,
        "metrics_path": _relpath(metrics_path, repo_root),
        "std_cell_library": "asap7sc7p5t_75t",
        "clock_period_ns": None,
        "ppa": ppa,
        "notes": spec.notes,
    }


def _unhardened_entry(spec: DesignSpec, pdk: str) -> dict[str, Any]:
    return {
        "design": spec.name,
        "top_module": spec.top_module,
        "category": spec.category,
        "pdk": pdk,
        "status": "unhardened",
        "measurement_kind": "missing",
        "run_tag": None,
        "metrics_path": None,
        "std_cell_library": None,
        "clock_period_ns": None,
        "ppa": _empty_ppa(),
        "notes": spec.notes,
    }


# ---------------------------------------------------------------------------
# Run discovery & collection
# ---------------------------------------------------------------------------


def _discover_librelane_candidates(
    spec: DesignSpec, repo_root: Path, run_roots: list[Path]
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(p)

    # 1. Standard repo layout: asic/<design>/runs/*/final/metrics.json
    asic_runs = repo_root / spec.asic_dir / "runs"
    if asic_runs.is_dir():
        for m in sorted(asic_runs.glob("*/final/metrics.json")):
            _add(m)

    # 2. Optional extra run roots.
    for root in run_roots:
        for pattern in (
            f"{spec.name}/runs/*/final/metrics.json",
            f"asic/{spec.name}/runs/*/final/metrics.json",
            f"{spec.name}/*/final/metrics.json",
            f"{spec.name}_*/final/metrics.json",
        ):
            for m in sorted(root.glob(pattern)):
                _add(m)
    return candidates


def _discover_asap7_candidates(
    spec: DesignSpec, repo_root: Path, run_roots: list[Path]
) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(p)

    _add(repo_root / spec.asap7_route_dir / "metrics.json")
    for root in run_roots:
        for rel in (
            Path(spec.name) / "metrics.json",
            Path(spec.name) / "asap7" / "metrics.json",
            Path("route") / spec.name / "metrics.json",
            Path("build") / "route" / spec.name / "metrics.json",
        ):
            _add(root / rel)
    return candidates


def _load_resolved_json(metrics_path: Path) -> dict[str, Any] | None:
    run_dir = metrics_path.parent.parent if metrics_path.parent.name == "final" else metrics_path.parent
    resolved_path = run_dir / "resolved.json"
    if resolved_path.is_file():
        try:
            data = json.loads(resolved_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return None


def collect_suite(
    repo_root: str | Path | None = None,
    *,
    run_roots: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Harvest real METRICS2.1 PPA records across the locked 6x4 benchmark matrix."""
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    extra_roots = [Path(r).resolve() for r in (run_roots or [])]

    entries: list[dict[str, Any]] = []
    for spec in BENCHMARK_DESIGNS:
        # Discover LibreLane candidates grouped by PDK.
        ll_by_pdk: dict[str, list[tuple[float, str, Path, dict[str, Any] | None]]] = {
            pdk: [] for pdk in LIBRELANE_PDKS
        }
        for mpath in _discover_librelane_candidates(spec, root, extra_roots):
            try:
                raw = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            resolved = _load_resolved_json(mpath)
            pdk = _infer_librelane_pdk(raw, resolved, mpath)
            if pdk not in ll_by_pdk:
                continue
            try:
                mtime = mpath.stat().st_mtime
            except OSError:
                mtime = 0.0
            run_tag = mpath.parent.parent.name if mpath.parent.name == "final" else mpath.parent.name
            ll_by_pdk[pdk].append((mtime, run_tag, mpath, resolved))

        for pdk in LIBRELANE_PDKS:
            chosen_entry: dict[str, Any] | None = None
            # Prefer runs with recorded identity and clock over metrics-only copies.
            for _mtime, _tag, mpath, resolved in sorted(
                ll_by_pdk[pdk], key=lambda item: (
                    bool(item[3] and item[3].get("DESIGN_NAME") and item[3].get("CLOCK_PERIOD")),
                    item[0], item[1],
                ), reverse=True
            ):
                parsed = _parse_librelane_entry(spec, pdk, mpath, root, resolved)
                if parsed is not None:
                    chosen_entry = parsed
                    break
            entries.append(chosen_entry if chosen_entry is not None else _unhardened_entry(spec, pdk))

        # Discover ASAP7 candidates.
        asap7_candidates: list[tuple[float, str, Path]] = []
        for mpath in _discover_asap7_candidates(spec, root, extra_roots):
            try:
                mtime = mpath.stat().st_mtime
            except OSError:
                mtime = 0.0
            asap7_candidates.append((mtime, mpath.as_posix(), mpath))
        chosen_asap7: dict[str, Any] | None = None
        for _mtime, _tag, mpath in sorted(asap7_candidates, reverse=True):
            parsed = _parse_asap7_entry(spec, mpath, root)
            if parsed is not None:
                chosen_asap7 = parsed
                break
        entries.append(
            chosen_asap7 if chosen_asap7 is not None else _unhardened_entry(spec, "asap7")
        )

    measured = [e for e in entries if e["status"] == "measured"]
    unhardened = [e for e in entries if e["status"] == "unhardened"]

    measured_kinds = {e["measurement_kind"] for e in measured}
    if not measured_kinds:
        suite_kind = "missing"
    elif measured_kinds == {"post_route_extracted"}:
        suite_kind = "post_route_extracted"
    elif measured_kinds == {"pre_route_estimate"}:
        suite_kind = "pre_route_estimate"
    else:
        suite_kind = "mixed"

    by_pdk = {
        pdk: {
            "measured": sum(1 for e in entries if e["pdk"] == pdk and e["status"] == "measured"),
            "unhardened": sum(1 for e in entries if e["pdk"] == pdk and e["status"] == "unhardened"),
        }
        for pdk in PDKS
    }
    by_category = {
        cat: {
            "measured": sum(1 for e in entries if e["category"] == cat and e["status"] == "measured"),
            "unhardened": sum(1 for e in entries if e["category"] == cat and e["status"] == "unhardened"),
        }
        for cat in CATEGORIES
    }

    git_rev, git_dirty = _git_metadata(root)
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "measurement_kind": suite_kind,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_rev": git_rev,
        "git_dirty": git_dirty,
        "pdks": list(PDKS),
        "designs": [d.to_dict() for d in BENCHMARK_DESIGNS],
        "summary": {
            "total_pairs": len(entries),
            "measured_pairs": len(measured),
            "unhardened_pairs": len(unhardened),
            "by_pdk": by_pdk,
            "by_category": by_category,
        },
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_manifest(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Validate the locked 6-design x 4-PDK manifest and RTL file existence."""
    root = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    errors: list[str] = []

    if len(BENCHMARK_DESIGNS) != 6:
        errors.append(f"expected 6 locked designs, found {len(BENCHMARK_DESIGNS)}")
    if len(PDKS) != 4:
        errors.append(f"expected 4 locked PDKs, found {len(PDKS)}")

    seen_names: set[str] = set()
    rtl_checked = 0
    missing_rtl: list[str] = []

    for spec in BENCHMARK_DESIGNS:
        if spec.name in seen_names:
            errors.append(f"duplicate design name: {spec.name}")
        seen_names.add(spec.name)
        if spec.category not in CATEGORIES:
            errors.append(f"{spec.name}: invalid category {spec.category!r}")
        if not spec.rtl_files:
            errors.append(f"{spec.name}: no RTL files declared")
        for rel in spec.rtl_files:
            rtl_checked += 1
            path = root / rel
            if not path.is_file():
                missing_rtl.append(rel)
                errors.append(f"{spec.name}: missing RTL file {rel}")

    return {
        "valid": len(errors) == 0,
        "designs": len(BENCHMARK_DESIGNS),
        "pdks": len(PDKS),
        "matrix_pairs": len(BENCHMARK_DESIGNS) * len(PDKS),
        "rtl_files_checked": rtl_checked,
        "missing_rtl_files": missing_rtl,
        "errors": errors,
    }


def validate_snapshot(snapshot: Any) -> list[str]:
    """Validate a benchmark-suite JSON snapshot for schema & honesty invariants."""
    errors: list[str] = []
    if not isinstance(snapshot, dict):
        return ["snapshot must be a JSON object"]
    if snapshot.get("schema") != SCHEMA_NAME:
        errors.append(f"unexpected schema: {snapshot.get('schema')!r}")
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"unexpected schema_version: {snapshot.get('schema_version')!r}")
    if snapshot.get("suite") != SUITE_NAME:
        errors.append(f"unexpected suite: {snapshot.get('suite')!r}")

    entries = snapshot.get("entries")
    if not isinstance(entries, list):
        errors.append("entries must be a list")
        return errors

    expected_pairs = {(d.name, pdk) for d in BENCHMARK_DESIGNS for pdk in PDKS}
    seen_pairs: set[tuple[str, str]] = set()
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"entry[{idx}] must be an object")
            continue
        pair = (entry.get("design"), entry.get("pdk"))
        if pair in seen_pairs:
            errors.append(f"duplicate entry for {pair}")
        seen_pairs.add(pair)

        status = entry.get("status")
        mkind = entry.get("measurement_kind")
        ppa = entry.get("ppa")
        if status not in ENTRY_STATUSES:
            errors.append(f"{pair}: invalid status {status!r}")
        if mkind not in ENTRY_MEASUREMENT_KINDS:
            errors.append(f"{pair}: invalid measurement_kind {mkind!r}")
        if not isinstance(ppa, dict):
            errors.append(f"{pair}: ppa must be an object")
            continue

        # Honesty invariant: unhardened entries must have measurement_kind=="missing"
        # and all PPA fields must be null (never fabricated).
        if status == "unhardened":
            if mkind != "missing":
                errors.append(
                    f"{pair}: unhardened entry must declare measurement_kind='missing', got {mkind!r}"
                )
            non_null = [k for k in PPA_FIELDS if ppa.get(k) is not None]
            if non_null:
                errors.append(
                    f"{pair}: unhardened entry has non-null PPA fields (fabrication forbidden): {non_null}"
                )
        elif status == "measured":
            if mkind == "missing":
                errors.append(f"{pair}: measured entry cannot have measurement_kind='missing'")
            if not entry.get("metrics_path"):
                errors.append(f"{pair}: measured entry must record metrics_path")
            for k in PPA_FIELDS:
                v = ppa.get(k)
                if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))):
                    errors.append(f"{pair}: non-finite PPA value for {k}: {v!r}")

    missing_pairs = sorted(expected_pairs - seen_pairs)
    extra_pairs = sorted(seen_pairs - expected_pairs)
    if missing_pairs:
        errors.append(f"missing locked matrix pairs: {missing_pairs}")
    if extra_pairs:
        errors.append(f"unexpected extra matrix pairs: {extra_pairs}")
    return errors


# ---------------------------------------------------------------------------
# Comparison & Regression Detection
# ---------------------------------------------------------------------------


def _pct_change(base: float, cur: float) -> float | None:
    if base == 0.0:
        return None if cur == 0.0 else float("inf")
    return 100.0 * (cur - base) / abs(base)


def compare_snapshots(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_wns_regression_ns: float = 0.0,
    max_area_increase_pct: float = 5.0,
    max_power_increase_pct: float = 5.0,
    max_drc_increase: int = 0,
    max_lvs_increase: int = 0,
    max_antenna_increase: int = 0,
    max_drv_increase: int = 0,
    allow_unhardened_regression: bool = False,
) -> dict[str, Any]:
    """Compare current snapshot against baseline and flag PPA/signoff regressions."""
    base_errs = validate_snapshot(baseline)
    if base_errs:
        raise ValueError(f"invalid baseline snapshot: {'; '.join(base_errs)}")
    cur_errs = validate_snapshot(current)
    if cur_errs:
        raise ValueError(f"invalid current snapshot: {'; '.join(cur_errs)}")

    base_map = {(e["design"], e["pdk"]): e for e in baseline["entries"]}
    cur_map = {(e["design"], e["pdk"]): e for e in current["entries"]}

    thresholds = {
        "max_wns_regression_ns": max_wns_regression_ns,
        "max_area_increase_pct": max_area_increase_pct,
        "max_power_increase_pct": max_power_increase_pct,
        "max_drc_increase": max_drc_increase,
        "max_lvs_increase": max_lvs_increase,
        "max_antenna_increase": max_antenna_increase,
        "max_drv_increase": max_drv_increase,
        "allow_unhardened_regression": allow_unhardened_regression,
    }

    rows: list[dict[str, Any]] = []
    regression_count = 0

    for spec in BENCHMARK_DESIGNS:
        for pdk in PDKS:
            key = (spec.name, pdk)
            b = base_map[key]
            c = cur_map[key]
            b_status = b["status"]
            c_status = c["status"]
            reasons: list[str] = []
            deltas: dict[str, Any] = {}

            if b_status == "unhardened" and c_status == "unhardened":
                cmp_status = "unhardened"
            elif b_status == "unhardened" and c_status == "measured":
                cmp_status = "newly_measured"
            elif b_status == "measured" and c_status == "unhardened":
                if allow_unhardened_regression:
                    cmp_status = "unhardened"
                else:
                    cmp_status = "regressed"
                    reasons.append("lost_measurement: was measured in baseline, now unhardened")
            else:
                bp = b["ppa"]
                cp = c["ppa"]

                # 1. Setup & hold WNS regression.
                for field, label in (
                    ("setup_wns_ns", "setup WNS"),
                    ("hold_wns_ns", "hold WNS"),
                ):
                    bv, cv = bp.get(field), cp.get(field)
                    if bv is not None and cv is not None:
                        diff = cv - bv
                        deltas[f"{field}_delta"] = round(diff, 6)
                        if cv < bv - max_wns_regression_ns:
                            reasons.append(
                                f"{label} regressed: {bv:.4f} ns -> {cv:.4f} ns (delta {diff:+.4f} ns)"
                            )

                if bp.get("setup_ws_ns") is not None and cp.get("setup_ws_ns") is not None:
                    deltas["setup_ws_ns_delta"] = round(cp["setup_ws_ns"] - bp["setup_ws_ns"], 6)
                if bp.get("fmax_mhz") is not None and cp.get("fmax_mhz") is not None:
                    deltas["fmax_mhz_delta"] = round(cp["fmax_mhz"] - bp["fmax_mhz"], 4)

                # 2. Area increase %.
                area_field = (
                    "die_area_um2"
                    if bp.get("die_area_um2") is not None and cp.get("die_area_um2") is not None
                    else "core_area_um2"
                )
                ba, ca = bp.get(area_field), cp.get(area_field)
                if ba is not None and ca is not None and ba > 0:
                    pct = _pct_change(ba, ca)
                    if pct is not None:
                        deltas["area_delta_pct"] = round(pct, 4)
                        if pct > max_area_increase_pct:
                            reasons.append(
                                f"{area_field} increased {pct:+.2f}% ({ba:.1f} -> {ca:.1f} um2, limit +{max_area_increase_pct:.2f}%)"
                            )

                # 3. Power increase %.
                bpwr, cpwr = bp.get("power_total_w"), cp.get("power_total_w")
                if bpwr is not None and cpwr is not None and bpwr > 0:
                    pct = _pct_change(bpwr, cpwr)
                    if pct is not None:
                        deltas["power_delta_pct"] = round(pct, 4)
                        if pct > max_power_increase_pct:
                            reasons.append(
                                f"power_total_w increased {pct:+.2f}% ({bpwr:.6f} -> {cpwr:.6f} W, limit +{max_power_increase_pct:.2f}%)"
                            )

                # 4. Signoff violation counts (DRC, LVS, antenna, DRV).
                violation_checks = (
                    ("drc_errors", max_drc_increase, "DRC errors"),
                    ("lvs_errors", max_lvs_increase, "LVS errors"),
                    ("antenna_violations", max_antenna_increase, "antenna violations"),
                    ("max_slew_violations", max_drv_increase, "max-slew violations"),
                    ("max_cap_violations", max_drv_increase, "max-cap violations"),
                    ("max_fanout_violations", max_drv_increase, "max-fanout violations"),
                )
                for field, limit, label in violation_checks:
                    bv, cv = bp.get(field), cp.get(field)
                    if bv is not None and cv is not None:
                        diff = int(cv) - int(bv)
                        deltas[f"{field}_delta"] = diff
                        if diff > limit:
                            reasons.append(
                                f"{label} increased: {bv} -> {cv} (delta {diff:+d}, limit +{limit})"
                            )

                cmp_status = "regressed" if reasons else "pass"

            if cmp_status == "regressed":
                regression_count += 1

            rows.append(
                {
                    "design": spec.name,
                    "category": spec.category,
                    "pdk": pdk,
                    "baseline_status": b_status,
                    "current_status": c_status,
                    "status": cmp_status,
                    "regressed": cmp_status == "regressed",
                    "reasons": reasons,
                    "deltas": deltas,
                    "baseline_ppa": b["ppa"],
                    "current_ppa": c["ppa"],
                }
            )

    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE_NAME,
        "passed": regression_count == 0,
        "regressions": regression_count,
        "compared_measured": sum(
            1
            for r in rows
            if r["baseline_status"] == "measured" and r["current_status"] == "measured"
        ),
        "newly_measured": sum(1 for r in rows if r["status"] == "newly_measured"),
        "unhardened": sum(1 for r in rows if r["status"] == "unhardened"),
        "thresholds": thresholds,
        "baseline_git_rev": baseline.get("git_rev"),
        "current_git_rev": current.get("git_rev"),
        "results": rows,
    }


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def _fmt_num(val: float | int | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:{fmt}}{suffix}"


def format_snapshot_markdown(snapshot: dict[str, Any]) -> str:
    s = snapshot["summary"]
    lines = [
        f"# NeonSilicon Commercial Benchmark Suite ({snapshot['suite']})",
        "",
        f"- **Measured pairs:** {s['measured_pairs']} / {s['total_pairs']} "
        f"({s['unhardened_pairs']} unhardened)",
        f"- **Git rev:** `{snapshot.get('git_rev') or 'unknown'}`",
        f"- **Generated (UTC):** {snapshot.get('generated_utc')}",
        "",
        "| Design | Category | PDK | Status | Kind | Fmax (MHz) | Setup WS (ns) | WNS (ns) | Die Area (um2) | Cells | Power (mW) | DRC | Slew |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for e in snapshot["entries"]:
        p = e["ppa"]
        pwr_mw = p["power_total_w"] * 1000.0 if p["power_total_w"] is not None else None
        lines.append(
            f"| `{e['design']}` | {e['category']} | `{e['pdk']}` | {e['status']} | {e['measurement_kind']} | "
            f"{_fmt_num(p['fmax_mhz'], '.2f')} | {_fmt_num(p['setup_ws_ns'], '.3f')} | "
            f"{_fmt_num(p['setup_wns_ns'], '.3f')} | {_fmt_num(p['die_area_um2'], '.1f')} | "
            f"{_fmt_num(p['instance_count'], 'd')} | {_fmt_num(pwr_mw, '.3f')} | "
            f"{_fmt_num(p['drc_errors'], 'd')} | {_fmt_num(p['max_slew_violations'], 'd')} |"
        )
    return "\n".join(lines)


def format_comparison_markdown(report: dict[str, Any]) -> str:
    verdict = "PASS" if report["passed"] else f"FAIL ({report['regressions']} regression(s))"
    lines = [
        f"# Benchmark Suite Regression Comparison — {verdict}",
        "",
        f"- **Compared measured pairs:** {report['compared_measured']} | "
        f"**Newly measured:** {report['newly_measured']} | "
        f"**Unhardened:** {report['unhardened']}",
        "",
        "| Design | PDK | Status | WNS Δ (ns) | Area Δ (%) | Power Δ (%) | DRC Δ | Slew Δ | Notes |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in report["results"]:
        d = r["deltas"]
        notes = "; ".join(r["reasons"]) if r["reasons"] else "-"
        lines.append(
            f"| `{r['design']}` | `{r['pdk']}` | {r['status']} | "
            f"{_fmt_num(d.get('setup_wns_ns_delta'), '+.4f')} | "
            f"{_fmt_num(d.get('area_delta_pct'), '+.2f', '%')} | "
            f"{_fmt_num(d.get('power_delta_pct'), '+.2f', '%')} | "
            f"{_fmt_num(d.get('drc_errors_delta'), '+d')} | "
            f"{_fmt_num(d.get('max_slew_violations_delta'), '+d')} | {notes} |"
        )
    return "\n".join(lines)


def format_comparison_text(report: dict[str, Any]) -> str:
    verdict = "PASS" if report["passed"] else f"FAIL ({report['regressions']} regression(s))"
    lines = [
        f"Benchmark Suite Comparison: {verdict}",
        f"Compared={report['compared_measured']} NewlyMeasured={report['newly_measured']} Unhardened={report['unhardened']}",
        f"{'Design':18} {'PDK':11} {'Status':14} {'WNS_d(ns)':>10} {'Area_d%':>9} {'Pwr_d%':>9} {'DRC_d':>6} {'Slew_d':>7}",
    ]
    for r in report["results"]:
        d = r["deltas"]
        lines.append(
            f"{r['design']:18} {r['pdk']:11} {r['status']:14} "
            f"{_fmt_num(d.get('setup_wns_ns_delta'), '+.4f'):>10} "
            f"{_fmt_num(d.get('area_delta_pct'), '+.2f', '%'):>9} "
            f"{_fmt_num(d.get('power_delta_pct'), '+.2f', '%'):>9} "
            f"{_fmt_num(d.get('drc_errors_delta'), '+d'):>6} "
            f"{_fmt_num(d.get('max_slew_violations_delta'), '+d'):>7}"
        )
        for reason in r["reasons"]:
            lines.append(f"  REGRESSION [{r['design']} / {r['pdk']}]: {reason}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def export_evidence(snapshot: dict[str, Any], root: Path, destination: Path) -> None:
    """Retain the metrics and run constraints without copying layout databases."""
    for entry in snapshot["entries"]:
        if entry["status"] != "measured":
            continue
        src = root / entry["metrics_path"]
        if entry["pdk"] == "asap7":
            target = destination / "route" / entry["design"] / "metrics.json"
        else:
            run = destination / entry["design"] / entry["run_tag"]
            target = run / "final" / "metrics.json"
            resolved = _load_resolved_json(src)
            if not resolved or resolved.get("DESIGN_NAME") != entry["top_module"]:
                raise ValueError(f"Missing run identity for {src}")
            keys = ("DESIGN_NAME", "PDK", "STD_CELL_LIBRARY", "CLOCK_PERIOD", "SYNTH_PARAMETERS",
                    "SYNTH_STRATEGY", "USE_SLANG", "FP_CORE_UTIL", "PL_TARGET_DENSITY_PCT",
                    "MAX_TRANSITION_CONSTRAINT", "RUN_POST_CTS_RESIZER_TIMING",
                    "RUN_POST_GRT_RESIZER_TIMING", "GRT_RESIZER_SETUP_SLACK_MARGIN")
            run.mkdir(parents=True, exist_ok=True)
            (run / "resolved.json").write_text(json.dumps(
                {k: resolved[k] for k in keys if k in resolved}, indent=2
            ) + "\n", encoding="utf-8")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Native LibreLane files can include Infinity for unused corners.
        raw = json.loads(src.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        target.write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_evidence(snapshot: dict[str, Any], directory: Path) -> list[str]:
    """Reproduce every measured PPA field using only the exported evidence."""
    actual = collect_suite(directory, run_roots=[directory])
    errors = []
    if actual["summary"] != snapshot["summary"]:
        errors.append("Coverage differs from the archived runs")
    by_pair = {(e["design"], e["pdk"]): e for e in actual["entries"]}
    for expected in snapshot["entries"]:
        pair = (expected["design"], expected["pdk"])
        observed = by_pair[pair]
        for key in ("status", "measurement_kind", "run_tag", "clock_period_ns", "std_cell_library", "ppa"):
            if expected[key] != observed[key]:
                errors.append(f"{pair}: {key} differs from archived evidence")
    return errors


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neon_bench_suite.py",
        description="Fixed commercial-benchmark regression suite (6 designs x 4 PDKs).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_collect = sub.add_parser("collect", help="Harvest real METRICS2.1 PPA records into a snapshot JSON.")
    p_collect.add_argument("--repo-root", type=Path, default=None, help="Repository root (default: auto-detect).")
    p_collect.add_argument("--run-root", type=Path, action="append", default=[], help="Extra run root to scan (repeatable).")
    p_collect.add_argument("--output", "-o", type=Path, default=None, help="Write JSON snapshot to path.")
    p_collect.add_argument("--evidence-root", type=Path, help="Export metrics and run constraints here.")
    p_collect.add_argument("--summary", action="store_true", help="Print Markdown summary table to stdout.")

    p_cmp = sub.add_parser("compare", help="Compare current snapshot against a baseline snapshot.")
    p_cmp.add_argument("snapshots", nargs="+", type=Path, help="<current> (with default baseline) or <baseline> <current>.")
    p_cmp.add_argument("--baseline", type=Path, default=None, help="Baseline snapshot path (default: docs/benchmark-suite.json).")
    p_cmp.add_argument("--max-wns-regression-ns", type=float, default=float(DEFAULT_THRESHOLDS["max_wns_regression_ns"]))
    p_cmp.add_argument("--max-area-increase-pct", type=float, default=float(DEFAULT_THRESHOLDS["max_area_increase_pct"]))
    p_cmp.add_argument("--max-power-increase-pct", type=float, default=float(DEFAULT_THRESHOLDS["max_power_increase_pct"]))
    p_cmp.add_argument("--max-drc-increase", type=int, default=int(DEFAULT_THRESHOLDS["max_drc_increase"]))
    p_cmp.add_argument("--max-lvs-increase", type=int, default=int(DEFAULT_THRESHOLDS["max_lvs_increase"]))
    p_cmp.add_argument("--max-antenna-increase", type=int, default=int(DEFAULT_THRESHOLDS["max_antenna_increase"]))
    p_cmp.add_argument("--max-drv-increase", type=int, default=int(DEFAULT_THRESHOLDS["max_drv_increase"]))
    p_cmp.add_argument("--allow-unhardened-regression", action="store_true")
    p_cmp.add_argument("--format", choices=("markdown", "text", "json"), default="markdown")
    p_cmp.add_argument("--output", "-o", type=Path, default=None, help="Optional path to write comparison JSON.")

    p_ver = sub.add_parser("verify", help="Validate locked 6x4 manifest, RTL existence, and optional snapshot.")
    p_ver.add_argument("--repo-root", type=Path, default=None, help="Repository root (default: auto-detect).")
    p_ver.add_argument("--evidence-root", type=Path, help="Re-extract the snapshot from archived metrics.")
    p_ver.add_argument("--snapshot", type=Path, default=None, help="Optional snapshot JSON to validate.")
    p_ver.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "collect":
        snapshot = collect_suite(repo_root=args.repo_root, run_roots=args.run_root)
        if args.evidence_root:
            export_evidence(snapshot, args.repo_root or _default_repo_root(), args.evidence_root)
        payload = json.dumps(snapshot, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
            if args.summary:
                print(format_snapshot_markdown(snapshot))
        else:
            if args.summary:
                print(format_snapshot_markdown(snapshot))
            else:
                sys.stdout.write(payload)
        return 0

    if args.command == "compare":
        if len(args.snapshots) == 2:
            if args.baseline is not None:
                parser.error("cannot specify --baseline together with two positional snapshot paths")
            base_path, cur_path = args.snapshots
        elif len(args.snapshots) == 1:
            base_path = args.baseline or (_default_repo_root() / "docs" / "benchmark-suite.json")
            cur_path = args.snapshots[0]
        else:
            parser.error("expected <current> or <baseline> <current>")

        try:
            baseline = json.loads(base_path.read_text(encoding="utf-8"))
            current = json.loads(cur_path.read_text(encoding="utf-8"))
            report = compare_snapshots(
                baseline,
                current,
                max_wns_regression_ns=args.max_wns_regression_ns,
                max_area_increase_pct=args.max_area_increase_pct,
                max_power_increase_pct=args.max_power_increase_pct,
                max_drc_increase=args.max_drc_increase,
                max_lvs_increase=args.max_lvs_increase,
                max_antenna_increase=args.max_antenna_increase,
                max_drv_increase=args.max_drv_increase,
                allow_unhardened_regression=args.allow_unhardened_regression,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        if args.format == "json":
            sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
        elif args.format == "text":
            print(format_comparison_text(report))
        else:
            print(format_comparison_markdown(report))
        return 0 if report["passed"] else 1

    if args.command == "verify":
        if args.evidence_root and not args.snapshot:
            parser.error("--evidence-root requires --snapshot")
        result = verify_manifest(repo_root=args.repo_root)
        snap_errors: list[str] = []
        if args.snapshot is not None:
            try:
                snap_data = json.loads(args.snapshot.read_text(encoding="utf-8"))
                snap_errors = validate_snapshot(snap_data)
                if args.evidence_root and not snap_errors:
                    snap_errors.extend(verify_evidence(snap_data, args.evidence_root))
            except (OSError, json.JSONDecodeError) as exc:
                snap_errors = [f"failed to read snapshot {args.snapshot}: {exc}"]
            result["snapshot"] = str(args.snapshot)
            result["snapshot_errors"] = snap_errors
            if snap_errors:
                result["valid"] = False
                result["errors"] = list(result["errors"]) + snap_errors

        if args.as_json:
            sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
        else:
            status = "PASS" if result["valid"] else "FAIL"
            print(
                f"Manifest verify: {status} "
                f"({result['designs']} designs x {result['pdks']} PDKs = {result['matrix_pairs']} pairs, "
                f"{result['rtl_files_checked']} RTL files checked)"
            )
            for err in result["errors"]:
                print(f"  ERROR: {err}")
        return 0 if result["valid"] else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
