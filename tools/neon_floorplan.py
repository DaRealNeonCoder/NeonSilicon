#!/usr/bin/env python3
"""OpenROAD auto-floorplanner & pluggable macro placement hub (v2 / Phase C3).

Rank 4 physical design accelerator for ASAP7 (7 nm FinFET) and SKY130 (130 nm)
PDKs. Preserves the deterministic perimeter-ring baseline and adds a pluggable
macro-placement backend hub (`BACKEND_REGISTRY`):

  1. `ring`: deterministic left/right/top/bottom periphery ring baseline
     (`measurement_kind="analytical_proxy"`).
  2. `mpl2`: OpenROAD native Hier-RTLMP (`rtl_macro_placer`) Tcl generator and
     runner via `asic/librelane.sh openroad` (`measurement_kind="pre_route_estimate"`
     when backed by real OpenROAD execution on an ODB/DEF, otherwise
     `"analytical_proxy"` for Tcl-only generation).
  3. `wiremask_bbo`: WireMask-BBO grid-based black-box macro placer with
     IncreMacro-style periphery-push legalization and RUDY congestion
     evaluation in pure Python (`measurement_kind="analytical_proxy"`).
  4. `autodmp`: NVIDIA AutoDMP / DREAMPlace 4.0 Bookshelf+config exporter and
     wrapper that honestly reports `available=False` when not installed.

Every JSON output declares `measurement_kind` per the Rule of Iron.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from typing import Any


_VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_LIBRELANE_SH = _REPO_ROOT / "asic" / "librelane.sh"


@dataclass(frozen=True)
class FloorplanPdkSpec:
    """PDK placement-grid and floorplan defaults."""

    name: str
    site_name: str
    snap_w_um: float
    snap_h_um: float
    mfg_grid_um: float
    metal_pitch_um: float
    grid_decimals: int
    default_halo_um: float
    default_margin_um: float


PDKS: dict[str, FloorplanPdkSpec] = {
    "asap7": FloorplanPdkSpec(
        name="asap7",
        site_name="asap7sc7p5t",
        snap_w_um=0.108,
        snap_h_um=0.540,
        mfg_grid_um=0.001,
        metal_pitch_um=0.036,
        grid_decimals=3,
        default_halo_um=2.0,
        default_margin_um=5.0,
    ),
    "sky130": FloorplanPdkSpec(
        name="sky130",
        site_name="unithd",
        snap_w_um=0.460,
        snap_h_um=2.720,
        mfg_grid_um=0.005,
        metal_pitch_um=0.340,
        grid_decimals=3,
        default_halo_um=10.0,
        default_margin_um=20.0,
    ),
}


@dataclass(frozen=True)
class AnchorPin:
    """Fixed pin/anchor point (e.g., compute quadrant center or IO port)."""

    name: str
    x_um: float
    y_um: float


@dataclass(frozen=True)
class NetSpec:
    """Weighted hyperedge connecting macro instances and/or fixed anchors."""

    name: str
    macros: tuple[str, ...]
    anchors: tuple[str, ...] = ()
    weight: float = 1.0


@dataclass
class FloorplanContext:
    """Structured problem specification passed to macro-placement backends."""

    design_name: str
    pdk: str
    spec: FloorplanPdkSpec
    macro_name: str
    num_macros: int
    macro_width_um: float
    macro_height_um: float
    compute_area_um2: float
    target_util: float
    halo_um: float
    margin_um: float
    nets: list[NetSpec] = field(default_factory=list)
    anchors: dict[str, AnchorPin] = field(default_factory=dict)
    die_bbox_um: list[float] | None = None
    core_bbox_um: list[float] | None = None
    compute_bbox_um: list[float] | None = None
    seed: int = 42
    bbo_iters: int = 48
    grid_size: int = 24
    min_ar: float = 0.33
    max_num_macro: int | None = None
    odb_path: str | Path | None = None
    def_path: str | Path | None = None
    lef_paths: list[str | Path] = field(default_factory=list)
    openroad_cmd: list[str] | None = None
    out_dir: str | Path | None = None


def _snap_up(
    value: float,
    step: float,
    decimals: int,
    *,
    allow_zero: bool = False,
) -> float:
    """Snap `value` up to an integer multiple of `step`."""
    steps = math.ceil((value / step) - 1e-12)
    min_steps = 0 if allow_zero else 1
    steps = max(min_steps, steps)
    return round(steps * step, decimals)


def _snap_down(
    value: float,
    step: float,
    decimals: int,
    *,
    allow_zero: bool = False,
) -> float:
    """Snap `value` down to an integer multiple of `step`."""
    steps = math.floor((value / step) + 1e-12)
    min_steps = 0 if allow_zero else 1
    steps = max(min_steps, steps)
    return round(steps * step, decimals)


def _snap_nearest(
    value: float,
    step: float,
    decimals: int,
    min_val: float,
    max_val: float,
) -> float:
    """Snap `value` to nearest grid multiple within `[min_val, max_val]`."""
    lo_step = math.ceil((min_val / step) - 1e-12)
    hi_step = math.floor((max_val / step) + 1e-12)
    if lo_step > hi_step:
        return round(lo_step * step, decimals)
    step_idx = round(value / step)
    step_idx = max(lo_step, min(hi_step, step_idx))
    return round(step_idx * step, decimals)


def validate_inputs(
    design_name: str,
    pdk: str,
    macro_name: str,
    num_macros: int,
    macro_width_um: float,
    macro_height_um: float,
    compute_area_um2: float,
    target_util: float,
    halo_um: float | None,
    margin_um: float | None,
) -> tuple[FloorplanPdkSpec, float, float]:
    """Validate floorplan inputs and resolve PDK defaults."""
    if not design_name or not _VALID_NAME_RE.match(design_name):
        raise ValueError(
            f"Invalid design_name {design_name!r}: must be a non-empty identifier"
        )
    if not macro_name or not _VALID_NAME_RE.match(macro_name):
        raise ValueError(
            f"Invalid macro_name {macro_name!r}: must be a non-empty identifier"
        )
    if pdk not in PDKS:
        raise ValueError(f"Unsupported pdk {pdk!r}; expected one of {sorted(PDKS)}")
    if isinstance(num_macros, bool) or not isinstance(num_macros, int) or num_macros < 1:
        raise ValueError(f"num_macros must be an integer >= 1, got {num_macros!r}")

    for label, val in (
        ("macro_width_um", macro_width_um),
        ("macro_height_um", macro_height_um),
        ("compute_area_um2", compute_area_um2),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{label} must be a finite value > 0, got {val!r}")

    if not math.isfinite(target_util) or not (0.0 < target_util <= 1.0):
        raise ValueError(
            f"target_util must be in (0, 1.0], got {target_util!r}"
        )

    spec = PDKS[pdk]
    resolved_halo = spec.default_halo_um if halo_um is None else float(halo_um)
    resolved_margin = spec.default_margin_um if margin_um is None else float(margin_um)

    if not math.isfinite(resolved_halo) or resolved_halo < 0.0:
        raise ValueError(f"halo_um must be finite and >= 0, got {resolved_halo!r}")
    if not math.isfinite(resolved_margin) or resolved_margin < 0.0:
        raise ValueError(f"margin_um must be finite and >= 0, got {resolved_margin!r}")

    return spec, resolved_halo, resolved_margin


def _candidate_ring_splits(num_macros: int) -> list[tuple[int, int, int, int]]:
    """Generate symmetric `(n_left, n_right, n_top, n_bottom)` candidates."""
    candidates: list[tuple[int, int, int, int]] = []
    # Left/right ring only.
    n_l = math.ceil(num_macros / 2)
    n_r = num_macros - n_l
    candidates.append((n_l, n_r, 0, 0))

    # Left/right + top/bottom rings for >= 3 macros.
    if num_macros >= 3:
        for n_lr in range(1, (num_macros // 2) + 1):
            rem = num_macros - 2 * n_lr
            if rem <= 0:
                continue
            n_t = math.ceil(rem / 2)
            n_b = rem - n_t
            candidates.append((n_lr, n_lr, n_t, n_b))
    return candidates


def _build_layout(
    spec: FloorplanPdkSpec,
    macro_name: str,
    macro_width_um: float,
    macro_height_um: float,
    compute_area_um2: float,
    target_util: float,
    halo_um: float,
    margin_um: float,
    split: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Construct one grid-snapped floorplan candidate for a ring split."""
    n_l, n_r, n_t, n_b = split
    sx = spec.snap_w_um
    sy = spec.snap_h_um
    dec = spec.grid_decimals

    comp_region_area = compute_area_um2 / target_util
    comp_w_min = math.sqrt(comp_region_area)
    comp_h_min = comp_region_area / comp_w_min

    # Keep macros strictly inside core_bbox even when halo_um == 0.
    edge_pad_x = max(halo_um, sx if halo_um == 0.0 else 0.0)
    edge_pad_y = max(halo_um, sy if halo_um == 0.0 else 0.0)
    channel_gap = 2.0 * halo_um

    pitch_x = _snap_up(macro_width_um + channel_gap, sx, dec)
    pitch_y = _snap_up(macro_height_um + channel_gap, sy, dec)

    core_x0 = _snap_up(margin_um, sx, dec, allow_zero=True)
    core_y0 = _snap_up(margin_um, sy, dec, allow_zero=True)

    if n_l > 0:
        left_x = _snap_up(core_x0 + edge_pad_x, sx, dec)
        center_x0 = _snap_up(left_x + macro_width_um + channel_gap, sx, dec)
    else:
        left_x = None
        center_x0 = _snap_up(core_x0 + edge_pad_x, sx, dec)

    max_tb = max(n_t, n_b)
    tb_span_w = ((max_tb - 1) * pitch_x + macro_width_um) if max_tb > 0 else 0.0
    center_w = _snap_up(max(comp_w_min, tb_span_w), sx, dec)
    center_x1 = round(center_x0 + center_w, dec)

    if n_r > 0:
        right_x = _snap_up(center_x1 + channel_gap, sx, dec)
        core_x1 = _snap_up(right_x + macro_width_um + edge_pad_x, sx, dec)
    else:
        right_x = None
        core_x1 = _snap_up(center_x1 + edge_pad_x, sx, dec)

    if n_b > 0:
        bottom_y = _snap_up(core_y0 + edge_pad_y, sy, dec)
        avail_cy0 = _snap_up(bottom_y + macro_height_um + channel_gap, sy, dec)
    else:
        bottom_y = None
        avail_cy0 = _snap_up(core_y0 + edge_pad_y, sy, dec)

    center_h = _snap_up(comp_h_min, sy, dec)
    min_cy1 = round(avail_cy0 + center_h, dec)

    if n_t > 0:
        min_top_y = _snap_up(min_cy1 + channel_gap, sy, dec)
        tb_top_core_y1 = _snap_up(min_top_y + macro_height_um + edge_pad_y, sy, dec)
    else:
        tb_top_core_y1 = _snap_up(min_cy1 + edge_pad_y, sy, dec)

    max_lr = max(n_l, n_r)
    lr_inner_y0 = _snap_up(core_y0 + edge_pad_y, sy, dec)
    lr_span_h = ((max_lr - 1) * pitch_y + macro_height_um) if max_lr > 0 else 0.0
    lr_top_core_y1 = (
        _snap_up(lr_inner_y0 + lr_span_h + edge_pad_y, sy, dec)
        if max_lr > 0
        else tb_top_core_y1
    )
    core_y1 = max(tb_top_core_y1, lr_top_core_y1)

    if n_t > 0:
        top_y = _snap_down(core_y1 - edge_pad_y - macro_height_um, sy, dec)
        avail_cy1 = _snap_down(top_y - channel_gap, sy, dec)
    else:
        top_y = None
        avail_cy1 = _snap_down(core_y1 - edge_pad_y, sy, dec)

    extra_cy_steps = max(0, math.floor(((avail_cy1 - avail_cy0) - center_h) / sy + 1e-12))
    center_y0 = round(avail_cy0 + (extra_cy_steps // 2) * sy, dec)
    center_y1 = round(center_y0 + center_h, dec)

    die_w = _snap_up(core_x1 + margin_um, sx, dec)
    die_h = _snap_up(core_y1 + margin_um, sy, dec)

    macros: list[dict[str, Any]] = []
    idx = 0

    def _place_col(count: int, x_pos: float, orient: str) -> None:
        nonlocal idx
        if count <= 0:
            return
        span_h = (count - 1) * pitch_y + macro_height_um
        avail_steps = math.floor(
            ((core_y1 - edge_pad_y) - (lr_inner_y0 + span_h)) / sy + 1e-12
        )
        y_start = round(lr_inner_y0 + (max(0, avail_steps) // 2) * sy, dec)
        for k in range(count):
            macros.append(
                {
                    "inst": f"{macro_name}_{idx}",
                    "x_um": x_pos,
                    "y_um": round(y_start + k * pitch_y, dec),
                    "orient": orient,
                }
            )
            idx += 1

    def _place_row(count: int, y_pos: float, orient: str) -> None:
        nonlocal idx
        if count <= 0:
            return
        span_w = (count - 1) * pitch_x + macro_width_um
        avail_steps = math.floor(
            (center_x1 - (center_x0 + span_w)) / sx + 1e-12
        )
        x_start = round(center_x0 + (max(0, avail_steps) // 2) * sx, dec)
        for k in range(count):
            macros.append(
                {
                    "inst": f"{macro_name}_{idx}",
                    "x_um": round(x_start + k * pitch_x, dec),
                    "y_um": y_pos,
                    "orient": orient,
                }
            )
            idx += 1

    if left_x is not None:
        _place_col(n_l, left_x, "R0")
    if right_x is not None:
        _place_col(n_r, right_x, "MY")
    if bottom_y is not None:
        _place_row(n_b, bottom_y, "R0")
    if top_y is not None:
        _place_row(n_t, top_y, "MX")

    return {
        "die_bbox_um": [0.0, 0.0, die_w, die_h],
        "core_bbox_um": [core_x0, core_y0, core_x1, core_y1],
        "compute_bbox_um": [center_x0, center_y0, center_x1, center_y1],
        "macros": macros,
        "ring_counts": {
            "left": n_l,
            "right": n_r,
            "top": n_t,
            "bottom": n_b,
        },
    }


def _select_best_ring_layout(
    spec: FloorplanPdkSpec,
    macro_name: str,
    num_macros: int,
    macro_width_um: float,
    macro_height_um: float,
    compute_area_um2: float,
    target_util: float,
    halo_um: float,
    margin_um: float,
) -> dict[str, Any]:
    """Select the lowest-area aspect-balanced ring floorplan layout."""
    best_layout: dict[str, Any] | None = None
    best_score = float("inf")

    for split in _candidate_ring_splits(num_macros):
        cand = _build_layout(
            spec=spec,
            macro_name=macro_name,
            macro_width_um=macro_width_um,
            macro_height_um=macro_height_um,
            compute_area_um2=compute_area_um2,
            target_util=target_util,
            halo_um=halo_um,
            margin_um=margin_um,
            split=split,
        )
        die_w = cand["die_bbox_um"][2]
        die_h = cand["die_bbox_um"][3]
        area = die_w * die_h
        aspect_penalty = 1.0 + 0.15 * abs(math.log(die_w / die_h))
        score = area * aspect_penalty
        if score < best_score - 1e-9:
            best_score = score
            best_layout = cand

    assert best_layout is not None
    return best_layout


def count_overlaps_and_verify(
    macros: list[dict[str, Any]],
    macro_width_um: float,
    macro_height_um: float,
    core_bbox_um: list[float],
    halo_um: float,
    tol: float = 1e-9,
) -> int:
    """Count halo-expanded macro overlaps and assert all macros lie strictly in core."""
    cx0, cy0, cx1, cy1 = core_bbox_um
    for m in macros:
        mw = float(m.get("width_um", macro_width_um))
        mh = float(m.get("height_um", macro_height_um))
        x0 = m["x_um"]
        y0 = m["y_um"]
        x1 = x0 + mw
        y1 = y0 + mh
        if not (x0 > cx0 + tol and x1 < cx1 - tol and y0 > cy0 + tol and y1 < cy1 - tol):
            raise RuntimeError(
                f"Macro {m['inst']} bbox {[x0, y0, x1, y1]} is not strictly inside "
                f"core_bbox_um {core_bbox_um}"
            )
        if halo_um > 0.0 and (
            x0 - cx0 < halo_um - tol
            or cx1 - x1 < halo_um - tol
            or y0 - cy0 < halo_um - tol
            or cy1 - y1 < halo_um - tol
        ):
            raise RuntimeError(
                f"Macro {m['inst']} violates halo_um={halo_um} clearance to core_bbox_um"
            )

    overlaps = 0
    n = len(macros)
    for i in range(n):
        mw_i = float(macros[i].get("width_um", macro_width_um))
        mh_i = float(macros[i].get("height_um", macro_height_um))
        ax0 = macros[i]["x_um"] - halo_um
        ay0 = macros[i]["y_um"] - halo_um
        ax1 = macros[i]["x_um"] + mw_i + halo_um
        ay1 = macros[i]["y_um"] + mh_i + halo_um
        for j in range(i + 1, n):
            mw_j = float(macros[j].get("width_um", macro_width_um))
            mh_j = float(macros[j].get("height_um", macro_height_um))
            bx0 = macros[j]["x_um"] - halo_um
            by0 = macros[j]["y_um"] - halo_um
            bx1 = macros[j]["x_um"] + mw_j + halo_um
            by1 = macros[j]["y_um"] + mh_j + halo_um
            if min(ax1, bx1) - max(ax0, bx0) > tol and min(ay1, by1) - max(ay0, by0) > tol:
                overlaps += 1
    return overlaps


# ---------------------------------------------------------------------------
# Netlist HPWL & RUDY Congestion Evaluators
# ---------------------------------------------------------------------------


def build_default_tile_netlist(
    macro_name: str,
    num_macros: int,
    compute_bbox_um: list[float],
    core_bbox_um: list[float],
) -> tuple[list[NetSpec], dict[str, AnchorPin]]:
    """Build a realistic NeonSilicon multi-cluster SRAM + compute netlist."""
    cx0, cy0, cx1, cy1 = compute_bbox_um
    cw = cx1 - cx0
    ch = cy1 - cy0
    core_x0, core_y0, core_x1, core_y1 = core_bbox_um
    mid_x = 0.5 * (cx0 + cx1)
    mid_y = 0.5 * (cy0 + cy1)

    anchors = {
        "q_sw": AnchorPin("q_sw", cx0 + 0.25 * cw, cy0 + 0.25 * ch),
        "q_se": AnchorPin("q_se", cx0 + 0.75 * cw, cy0 + 0.25 * ch),
        "q_nw": AnchorPin("q_nw", cx0 + 0.25 * cw, cy0 + 0.75 * ch),
        "q_ne": AnchorPin("q_ne", cx0 + 0.75 * cw, cy0 + 0.75 * ch),
        "compute_ctr": AnchorPin("compute_ctr", mid_x, mid_y),
        "noc_west": AnchorPin("noc_west", core_x0, mid_y),
        "noc_east": AnchorPin("noc_east", core_x1, mid_y),
        "noc_south": AnchorPin("noc_south", mid_x, core_y0),
        "noc_north": AnchorPin("noc_north", mid_x, core_y1),
    }

    quad_keys = ("q_sw", "q_se", "q_nw", "q_ne")
    noc_keys = ("noc_west", "noc_east", "noc_south", "noc_north")
    nets: list[NetSpec] = []

    # Per-macro wide data bus to assigned compute quadrant (striped by bank_id % 4)
    quad_groups: list[list[str]] = [[] for _ in range(4)]
    for i in range(num_macros):
        inst = f"{macro_name}_{i}"
        q_idx = i % 4
        quad_groups[q_idx].append(inst)
        nets.append(
            NetSpec(
                name=f"bus_data_{i}",
                macros=(inst,),
                anchors=(quad_keys[q_idx],),
                weight=4.0,
            )
        )
        nets.append(
            NetSpec(
                name=f"bus_dma_{i}",
                macros=(inst,),
                anchors=(noc_keys[q_idx],),
                weight=1.5,
            )
        )

    # Intra-quadrant peer-to-peer bank chaining + shared quadrant broadcast
    for q_idx, grp in enumerate(quad_groups):
        for k in range(len(grp) - 1):
            nets.append(
                NetSpec(
                    name=f"chain_q{q_idx}_{k}",
                    macros=(grp[k], grp[k + 1]),
                    anchors=(),
                    weight=3.0,
                )
            )
        if len(grp) >= 2:
            nets.append(
                NetSpec(
                    name=f"bcast_q{q_idx}",
                    macros=tuple(grp),
                    anchors=(quad_keys[q_idx],),
                    weight=2.0,
                )
            )

    # Cross-quadrant global multicast activation / attention sync nets
    if num_macros >= 4:
        stride = max(1, num_macros // 4)
        for g in range(0, num_macros, stride):
            chunk = tuple(
                f"{macro_name}_{idx}" for idx in range(g, min(num_macros, g + stride))
            )
            nets.append(
                NetSpec(
                    name=f"mcast_grp_{g}",
                    macros=chunk,
                    anchors=("compute_ctr",),
                    weight=1.0,
                )
            )

    return nets, anchors


def compute_netlist_hpwl(
    macros: list[dict[str, Any]],
    macro_width_um: float,
    macro_height_um: float,
    nets: list[NetSpec],
    anchors: dict[str, AnchorPin],
) -> float:
    """Compute exact weighted Half-Perimeter Wirelength (HPWL) in um."""
    centers: dict[str, tuple[float, float]] = {}
    for m in macros:
        mw = float(m.get("width_um", macro_width_um))
        mh = float(m.get("height_um", macro_height_um))
        centers[m["inst"]] = (m["x_um"] + 0.5 * mw, m["y_um"] + 0.5 * mh)

    total_hpwl = 0.0
    for net in nets:
        xs: list[float] = []
        ys: list[float] = []
        for inst in net.macros:
            pos = centers.get(inst)
            if pos is not None:
                xs.append(pos[0])
                ys.append(pos[1])
        for anc_name in net.anchors:
            anc = anchors.get(anc_name)
            if anc is not None:
                xs.append(anc.x_um)
                ys.append(anc.y_um)
        if len(xs) >= 2:
            total_hpwl += net.weight * ((max(xs) - min(xs)) + (max(ys) - min(ys)))
    return round(total_hpwl, 3)


def evaluate_rudy_congestion(
    macros: list[dict[str, Any]],
    macro_width_um: float,
    macro_height_um: float,
    core_bbox_um: list[float],
    nets: list[NetSpec],
    anchors: dict[str, AnchorPin],
    spec: FloorplanPdkSpec,
    grid_n: int = 16,
) -> dict[str, Any]:
    """Evaluate RUDY (Rectangular Uniform wire DensitY) congestion on a GCell grid."""
    cx0, cy0, cx1, cy1 = core_bbox_um
    core_w = max(1e-6, cx1 - cx0)
    core_h = max(1e-6, cy1 - cy0)
    cell_w = core_w / grid_n
    cell_h = core_h / grid_n

    demand = [[0.0] * grid_n for _ in range(grid_n)]
    centers: dict[str, tuple[float, float]] = {}
    for m in macros:
        mw = float(m.get("width_um", macro_width_um))
        mh = float(m.get("height_um", macro_height_um))
        centers[m["inst"]] = (m["x_um"] + 0.5 * mw, m["y_um"] + 0.5 * mh)

    for net in nets:
        xs: list[float] = []
        ys: list[float] = []
        for inst in net.macros:
            pos = centers.get(inst)
            if pos is not None:
                xs.append(pos[0])
                ys.append(pos[1])
        for anc_name in net.anchors:
            anc = anchors.get(anc_name)
            if anc is not None:
                xs.append(anc.x_um)
                ys.append(anc.y_um)
        if len(xs) < 2:
            continue

        x_lo, x_hi = min(xs), max(xs)
        y_lo, y_hi = min(ys), max(ys)
        net_w = max(x_hi - x_lo, cell_w)
        net_h = max(y_hi - y_lo, cell_h)
        rudy_density = net.weight * (net_w + net_h) / (net_w * net_h)

        gx0 = max(0, min(grid_n - 1, int((x_lo - cx0) / cell_w)))
        gx1 = max(0, min(grid_n - 1, int((x_hi - cx0) / cell_w)))
        gy0 = max(0, min(grid_n - 1, int((y_lo - cy0) / cell_h)))
        gy1 = max(0, min(grid_n - 1, int((y_hi - cy0) / cell_h)))

        for gy in range(gy0, gy1 + 1):
            cy_lo = cy0 + gy * cell_h
            cy_hi = cy_lo + cell_h
            ov_y = max(0.0, min(max(y_hi, y_lo + cell_h), cy_hi) - max(y_lo, cy_lo))
            if ov_y <= 0.0:
                ov_y = cell_h
            for gx in range(gx0, gx1 + 1):
                cx_lo = cx0 + gx * cell_w
                cx_hi = cx_lo + cell_w
                ov_x = max(0.0, min(max(x_hi, x_lo + cell_w), cx_hi) - max(x_lo, cx_lo))
                if ov_x <= 0.0:
                    ov_x = cell_w
                demand[gy][gx] += rudy_density * (ov_x * ov_y) / (cell_w + cell_h)

    blockage = [[0.0] * grid_n for _ in range(grid_n)]
    cell_area = cell_w * cell_h
    for m in macros:
        mw = float(m.get("width_um", macro_width_um))
        mh = float(m.get("height_um", macro_height_um))
        mx0, my0 = m["x_um"], m["y_um"]
        mx1, my1 = mx0 + mw, my0 + mh
        gx0 = max(0, min(grid_n - 1, int((mx0 - cx0) / cell_w)))
        gx1 = max(0, min(grid_n - 1, int((mx1 - cx0) / cell_w)))
        gy0 = max(0, min(grid_n - 1, int((my0 - cy0) / cell_h)))
        gy1 = max(0, min(grid_n - 1, int((my1 - cy0) / cell_h)))
        for gy in range(gy0, gy1 + 1):
            cy_lo = cy0 + gy * cell_h
            cy_hi = cy_lo + cell_h
            ov_y = max(0.0, min(my1, cy_hi) - max(my0, cy_lo))
            if ov_y <= 0.0:
                continue
            for gx in range(gx0, gx1 + 1):
                cx_lo = cx0 + gx * cell_w
                cx_hi = cx_lo + cell_w
                ov_x = max(0.0, min(mx1, cx_hi) - max(mx0, cx_lo))
                if ov_x <= 0.0:
                    continue
                blockage[gy][gx] = min(1.0, blockage[gy][gx] + (ov_x * ov_y) / cell_area)

    avg_cell_span = 0.5 * (cell_w + cell_h)
    base_capacity = max(1.0, 0.08 * (avg_cell_span / max(spec.metal_pitch_um, 1e-3)) / 25.0)
    all_demands = [demand[gy][gx] for gy in range(grid_n) for gx in range(grid_n)]
    median_ref = max(1.0, 0.35 * max(len(nets) / max(grid_n, 1), 1.0))
    capacity_base = max(base_capacity, median_ref)

    ratios: list[float] = []
    overflow_cells = 0
    total_overflow = 0.0
    for gy in range(grid_n):
        for gx in range(grid_n):
            eff_cap = max(1e-6, capacity_base * (1.0 - 0.45 * blockage[gy][gx]))
            ratio = demand[gy][gx] / eff_cap
            ratios.append(ratio)
            if ratio > 1.0:
                overflow_cells += 1
                total_overflow += ratio - 1.0

    n_cells = grid_n * grid_n
    return {
        "grid_n": grid_n,
        "rudy_mean": round(sum(ratios) / n_cells, 4),
        "rudy_peak": round(max(ratios) if ratios else 0.0, 4),
        "rudy_overflow_cells": overflow_cells,
        "rudy_overflow_pct": round(100.0 * overflow_cells / n_cells, 2),
        "rudy_total_overflow": round(total_overflow, 4),
        "max_raw_demand": round(max(all_demands) if all_demands else 0.0, 4),
    }


def _compute_metrics(
    ctx: FloorplanContext,
    die_bbox: list[float],
    core_bbox: list[float],
    compute_bbox: list[float],
    macros: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute area, deadspace, multicast HPWL, netlist HPWL, RUDY, and overlap metrics."""
    overlap_count = count_overlaps_and_verify(
        macros=macros,
        macro_width_um=ctx.macro_width_um,
        macro_height_um=ctx.macro_height_um,
        core_bbox_um=core_bbox,
        halo_um=ctx.halo_um,
    )
    if overlap_count != 0:
        raise RuntimeError(
            f"Floorplan verification failed: overlap_count={overlap_count}"
        )

    die_area_um2 = round(die_bbox[2] * die_bbox[3], 6)
    core_area_um2 = round(
        (core_bbox[2] - core_bbox[0]) * (core_bbox[3] - core_bbox[1]), 6
    )
    total_macro_area_um2 = sum(
        float(m.get("width_um", ctx.macro_width_um))
        * float(m.get("height_um", ctx.macro_height_um))
        for m in macros
    )
    macro_area_pct = round(100.0 * total_macro_area_um2 / die_area_um2, 4)
    compute_region_area = ctx.compute_area_um2 / ctx.target_util
    deadspace_area = max(0.0, core_area_um2 - total_macro_area_um2 - compute_region_area)
    deadspace_pct = round(100.0 * deadspace_area / max(core_area_um2, 1e-9), 4)

    comp_cx = 0.5 * (compute_bbox[0] + compute_bbox[2])
    comp_cy = 0.5 * (compute_bbox[1] + compute_bbox[3])
    xs = [comp_cx]
    ys = [comp_cy]
    star_hpwl = 0.0
    for m in macros:
        mw = float(m.get("width_um", ctx.macro_width_um))
        mh = float(m.get("height_um", ctx.macro_height_um))
        mx = m["x_um"] + 0.5 * mw
        my = m["y_um"] + 0.5 * mh
        xs.append(mx)
        ys.append(my)
        star_hpwl += abs(mx - comp_cx) + abs(my - comp_cy)

    multicast_hpwl_um = round(star_hpwl, 3)
    multicast_bbox_hpwl_um = round((max(xs) - min(xs)) + (max(ys) - min(ys)), 3)

    nets = ctx.nets
    anchors = ctx.anchors
    if not nets:
        nets, anchors = build_default_tile_netlist(
            macro_name=ctx.macro_name,
            num_macros=ctx.num_macros,
            compute_bbox_um=compute_bbox,
            core_bbox_um=core_bbox,
        )

    netlist_hpwl_um = compute_netlist_hpwl(
        macros=macros,
        macro_width_um=ctx.macro_width_um,
        macro_height_um=ctx.macro_height_um,
        nets=nets,
        anchors=anchors,
    )
    rudy = evaluate_rudy_congestion(
        macros=macros,
        macro_width_um=ctx.macro_width_um,
        macro_height_um=ctx.macro_height_um,
        core_bbox_um=core_bbox,
        nets=nets,
        anchors=anchors,
        spec=ctx.spec,
    )

    return {
        "die_area_um2": die_area_um2,
        "core_area_um2": core_area_um2,
        "macro_area_pct": macro_area_pct,
        "deadspace_pct": deadspace_pct,
        "multicast_hpwl_um": multicast_hpwl_um,
        "multicast_bbox_hpwl_um": multicast_bbox_hpwl_um,
        "netlist_hpwl_um": netlist_hpwl_um,
        "rudy": rudy,
        "overlap_count": overlap_count,
    }


def _orient_toward_center(
    x_um: float,
    y_um: float,
    mw: float,
    mh: float,
    compute_bbox: list[float],
) -> str:
    """Assign OpenROAD orientation so macro pins face the central compute region."""
    cx = 0.5 * (compute_bbox[0] + compute_bbox[2])
    cy = 0.5 * (compute_bbox[1] + compute_bbox[3])
    mx = x_um + 0.5 * mw
    my = y_um + 0.5 * mh
    dx = mx - cx
    dy = my - cy
    if abs(dx) >= abs(dy):
        return "R0" if dx <= 0.0 else "MY"
    return "R0" if dy <= 0.0 else "MX"


# ---------------------------------------------------------------------------
# Pluggable Macro-Placement Backends
# ---------------------------------------------------------------------------


class MacroPlacementBackend:
    """Base interface for pluggable macro-placement backends."""

    name: str = "base"
    measurement_kind: str = "analytical_proxy"
    description: str = ""

    def is_available(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "backend": self.name,
            "available": True,
            "measurement_kind": self.measurement_kind,
            "description": self.description,
        }

    def place(self, ctx: FloorplanContext) -> dict[str, Any]:
        raise NotImplementedError


class RingBackend(MacroPlacementBackend):
    """Deterministic symmetric periphery ring baseline."""

    name = "ring"
    measurement_kind = "analytical_proxy"
    description = "Deterministic left/right/top/bottom periphery ring macro placer."

    def place(self, ctx: FloorplanContext) -> dict[str, Any]:
        t0 = time.perf_counter()
        best_layout = _select_best_ring_layout(
            spec=ctx.spec,
            macro_name=ctx.macro_name,
            num_macros=ctx.num_macros,
            macro_width_um=ctx.macro_width_um,
            macro_height_um=ctx.macro_height_um,
            compute_area_um2=ctx.compute_area_um2,
            target_util=ctx.target_util,
            halo_um=ctx.halo_um,
            margin_um=ctx.margin_um,
        )
        metrics = _compute_metrics(
            ctx=ctx,
            die_bbox=best_layout["die_bbox_um"],
            core_bbox=best_layout["core_bbox_um"],
            compute_bbox=best_layout["compute_bbox_um"],
            macros=best_layout["macros"],
        )
        wall_s = round(time.perf_counter() - t0, 4)
        return {
            "backend": self.name,
            "status": "ok",
            "measurement_kind": self.measurement_kind,
            "wall_time_s": wall_s,
            "die_bbox_um": best_layout["die_bbox_um"],
            "core_bbox_um": best_layout["core_bbox_um"],
            "compute_bbox_um": best_layout["compute_bbox_um"],
            "ring_counts": best_layout["ring_counts"],
            "macros": best_layout["macros"],
            **metrics,
        }


class WireMaskBBOBackend(MacroPlacementBackend):
    """WireMask-BBO grid-based black-box macro placer + IncreMacro periphery push."""

    name = "wiremask_bbo"
    measurement_kind = "analytical_proxy"
    description = (
        "WireMask-BBO grid-based black-box macro placer with IncreMacro "
        "periphery-push legalization and RUDY congestion optimization."
    )

    @staticmethod
    def _build_periphery_slots(
        ring_layout: dict[str, Any],
        ctx: FloorplanContext,
    ) -> list[tuple[float, float, str]]:
        """Extract legal grid-snapped periphery slots from ring geometry plus extra grid sites."""
        slots: list[tuple[float, float, str]] = [
            (m["x_um"], m["y_um"], m["orient"]) for m in ring_layout["macros"]
        ]
        spec = ctx.spec
        sx, sy, dec = spec.snap_w_um, spec.snap_h_um, spec.grid_decimals
        cx0, cy0, cx1, cy1 = ring_layout["core_bbox_um"]
        comp_x0, comp_y0, comp_x1, comp_y1 = ring_layout["compute_bbox_um"]
        mw, mh, halo = ctx.macro_width_um, ctx.macro_height_um, ctx.halo_um
        edge_x = max(halo, sx if halo == 0.0 else 0.0)
        edge_y = max(halo, sy if halo == 0.0 else 0.0)

        min_x = _snap_up(cx0 + edge_x, sx, dec)
        max_x = _snap_down(cx1 - edge_x - mw, sx, dec)
        min_y = _snap_up(cy0 + edge_y, sy, dec)
        max_y = _snap_down(cy1 - edge_y - mh, sy, dec)

        g = max(8, ctx.grid_size)
        xs_grid = sorted(
            {
                _snap_nearest(
                    min_x + (max_x - min_x) * i / max(1, g - 1),
                    sx,
                    dec,
                    min_x,
                    max_x,
                )
                for i in range(g)
            }
            | {s[0] for s in slots}
        )
        ys_grid = sorted(
            {
                _snap_nearest(
                    min_y + (max_y - min_y) * j / max(1, g - 1),
                    sy,
                    dec,
                    min_y,
                    max_y,
                )
                for j in range(g)
            }
            | {s[1] for s in slots}
        )

        seen: set[tuple[float, float]] = {(s[0], s[1]) for s in slots}
        comp_pad = halo
        for x in xs_grid:
            for y in ys_grid:
                if (x, y) in seen:
                    continue
                ov_x = min(x + mw, comp_x1 + comp_pad) - max(x, comp_x0 - comp_pad)
                ov_y = min(y + mh, comp_y1 + comp_pad) - max(y, comp_y0 - comp_pad)
                if ov_x > 1e-6 and ov_y > 1e-6:
                    continue
                orient = _orient_toward_center(x, y, mw, mh, ring_layout["compute_bbox_um"])
                slots.append((x, y, orient))
                seen.add((x, y))
        return slots

    @staticmethod
    def _decode_wiremask(
        order: list[int],
        macro_insts: list[str],
        candidates: list[tuple[float, float, str]],
        macro_nets: dict[str, list[int]],
        nets: list[NetSpec],
        anchors: dict[str, AnchorPin],
        mw: float,
        mh: float,
        halo: float,
        compute_bbox: list[float],
        periph_weight: float,
    ) -> list[dict[str, Any]] | None:
        """Greedy WireMask decoder: place each macro at the legal cell with min WireMask HPWL."""
        net_xmin: list[float] = []
        net_xmax: list[float] = []
        net_ymin: list[float] = []
        net_ymax: list[float] = []
        net_has_pin: list[bool] = []
        for net in nets:
            xs = [anchors[a].x_um for a in net.anchors if a in anchors]
            ys = [anchors[a].y_um for a in net.anchors if a in anchors]
            if xs:
                net_xmin.append(min(xs))
                net_xmax.append(max(xs))
                net_ymin.append(min(ys))
                net_ymax.append(max(ys))
                net_has_pin.append(True)
            else:
                net_xmin.append(0.0)
                net_xmax.append(0.0)
                net_ymin.append(0.0)
                net_ymax.append(0.0)
                net_has_pin.append(False)

        unique_xs = sorted({c[0] for c in candidates})
        unique_ys = sorted({c[1] for c in candidates})
        x_to_idx = {x: i for i, x in enumerate(unique_xs)}
        y_to_idx = {y: i for i, y in enumerate(unique_ys)}
        cand_x_idx = [x_to_idx[c[0]] for c in candidates]
        cand_y_idx = [y_to_idx[c[1]] for c in candidates]

        comp_cx = 0.5 * (compute_bbox[0] + compute_bbox[2])
        comp_cy = 0.5 * (compute_bbox[1] + compute_bbox[3])
        cand_periph = [
            periph_weight * (abs(c[0] + 0.5 * mw - comp_cx) + abs(c[1] + 0.5 * mh - comp_cy))
            for c in candidates
        ]

        blocked = [False] * len(candidates)
        placements: dict[int, dict[str, Any]] = {}
        sep_x = mw + 2.0 * halo - 1e-9
        sep_y = mh + 2.0 * halo - 1e-9

        for m_idx in order:
            inst = macro_insts[m_idx]
            inc_nets = macro_nets.get(inst, [])

            wm_x = [0.0] * len(unique_xs)
            wm_y = [0.0] * len(unique_ys)
            for n_idx in inc_nets:
                if not net_has_pin[n_idx]:
                    continue
                w = nets[n_idx].weight
                xlo = net_xmin[n_idx]
                xhi = net_xmax[n_idx]
                ylo = net_ymin[n_idx]
                yhi = net_ymax[n_idx]
                for ix, xv in enumerate(unique_xs):
                    xc = xv + 0.5 * mw
                    if xc < xlo:
                        wm_x[ix] += w * (xlo - xc)
                    elif xc > xhi:
                        wm_x[ix] += w * (xc - xhi)
                for iy, yv in enumerate(unique_ys):
                    yc = yv + 0.5 * mh
                    if yc < ylo:
                        wm_y[iy] += w * (ylo - yc)
                    elif yc > yhi:
                        wm_y[iy] += w * (yc - yhi)

            best_c = -1
            best_cost = float("inf")
            for ci in range(len(candidates)):
                if blocked[ci]:
                    continue
                cost = wm_x[cand_x_idx[ci]] + wm_y[cand_y_idx[ci]] + cand_periph[ci]
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    best_c = ci

            if best_c < 0:
                return None

            px, py, orient = candidates[best_c]
            placements[m_idx] = {
                "inst": inst,
                "x_um": px,
                "y_um": py,
                "orient": orient,
            }

            for ci, (cx, cy, _) in enumerate(candidates):
                if not blocked[ci]:
                    if abs(cx - px) < sep_x and abs(cy - py) < sep_y:
                        blocked[ci] = True

            pcx = px + 0.5 * mw
            pcy = py + 0.5 * mh
            for n_idx in inc_nets:
                if not net_has_pin[n_idx]:
                    net_xmin[n_idx] = pcx
                    net_xmax[n_idx] = pcx
                    net_ymin[n_idx] = pcy
                    net_ymax[n_idx] = pcy
                    net_has_pin[n_idx] = True
                else:
                    if pcx < net_xmin[n_idx]:
                        net_xmin[n_idx] = pcx
                    if pcx > net_xmax[n_idx]:
                        net_xmax[n_idx] = pcx
                    if pcy < net_ymin[n_idx]:
                        net_ymin[n_idx] = pcy
                    if pcy > net_ymax[n_idx]:
                        net_ymax[n_idx] = pcy

        return [placements[i] for i in range(len(macro_insts))]

    @staticmethod
    def _incremacro_periphery_legalize(
        macros: list[dict[str, Any]],
        ctx: FloorplanContext,
        core_bbox: list[float],
        compute_bbox: list[float],
    ) -> list[dict[str, Any]]:
        """IncreMacro-style periphery-push legalization pass."""
        spec = ctx.spec
        sx, sy, dec = spec.snap_w_um, spec.snap_h_um, spec.grid_decimals
        cx0, cy0, cx1, cy1 = core_bbox
        mw, mh, halo = ctx.macro_width_um, ctx.macro_height_um, ctx.halo_um
        edge_x = max(halo, sx if halo == 0.0 else 0.0)
        edge_y = max(halo, sy if halo == 0.0 else 0.0)
        min_x = _snap_up(cx0 + edge_x, sx, dec)
        max_x = _snap_down(cx1 - edge_x - mw, sx, dec)
        min_y = _snap_up(cy0 + edge_y, sy, dec)
        max_y = _snap_down(cy1 - edge_y - mh, sy, dec)

        legalized: list[dict[str, Any]] = []
        for m in macros:
            nx = _snap_nearest(m["x_um"], sx, dec, min_x, max_x)
            ny = _snap_nearest(m["y_um"], sy, dec, min_y, max_y)
            orient = _orient_toward_center(nx, ny, mw, mh, compute_bbox)
            legalized.append(
                {
                    "inst": m["inst"],
                    "x_um": nx,
                    "y_um": ny,
                    "orient": orient,
                }
            )
        return legalized

    def place(self, ctx: FloorplanContext) -> dict[str, Any]:
        t0 = time.perf_counter()
        rng = random.Random(ctx.seed)

        ring_layout = _select_best_ring_layout(
            spec=ctx.spec,
            macro_name=ctx.macro_name,
            num_macros=ctx.num_macros,
            macro_width_um=ctx.macro_width_um,
            macro_height_um=ctx.macro_height_um,
            compute_area_um2=ctx.compute_area_um2,
            target_util=ctx.target_util,
            halo_um=ctx.halo_um,
            margin_um=ctx.margin_um,
        )
        die_bbox = ring_layout["die_bbox_um"]
        core_bbox = ring_layout["core_bbox_um"]
        compute_bbox = ring_layout["compute_bbox_um"]

        nets = ctx.nets
        anchors = ctx.anchors
        if not nets:
            nets, anchors = build_default_tile_netlist(
                macro_name=ctx.macro_name,
                num_macros=ctx.num_macros,
                compute_bbox_um=compute_bbox,
                core_bbox_um=core_bbox,
            )

        macro_insts = [f"{ctx.macro_name}_{i}" for i in range(ctx.num_macros)]
        macro_nets: dict[str, list[int]] = {inst: [] for inst in macro_insts}
        macro_weight: dict[int, float] = {i: 0.0 for i in range(ctx.num_macros)}
        for n_idx, net in enumerate(nets):
            for inst in net.macros:
                if inst in macro_nets:
                    macro_nets[inst].append(n_idx)
                    m_i = int(inst.rsplit("_", 1)[-1])
                    macro_weight[m_i] += net.weight

        ring_slots = [(m["x_um"], m["y_um"], m["orient"]) for m in ring_layout["macros"]]
        grid_slots = self._build_periphery_slots(ring_layout, ctx)

        degree_order = sorted(
            range(ctx.num_macros), key=lambda i: (-macro_weight[i], i)
        )
        init_orders = [
            degree_order,
            list(range(ctx.num_macros)),
            list(reversed(degree_order)),
        ]

        best_macros: list[dict[str, Any]] = ring_layout["macros"]
        best_hpwl = compute_netlist_hpwl(
            best_macros, ctx.macro_width_um, ctx.macro_height_um, nets, anchors
        )
        best_rudy = evaluate_rudy_congestion(
            best_macros,
            ctx.macro_width_um,
            ctx.macro_height_um,
            core_bbox,
            nets,
            anchors,
            ctx.spec,
        )
        best_obj = best_hpwl * (1.0 + 0.08 * best_rudy["rudy_total_overflow"])
        best_order = list(degree_order)
        evaluations = 0
        feasible_evals = 0

        def _eval_candidate(
            order: list[int],
            slots: list[tuple[float, float, str]],
            periph_w: float,
        ) -> None:
            nonlocal best_macros, best_hpwl, best_rudy, best_obj, best_order
            nonlocal evaluations, feasible_evals
            evaluations += 1
            decoded = self._decode_wiremask(
                order=order,
                macro_insts=macro_insts,
                candidates=slots,
                macro_nets=macro_nets,
                nets=nets,
                anchors=anchors,
                mw=ctx.macro_width_um,
                mh=ctx.macro_height_um,
                halo=ctx.halo_um,
                compute_bbox=compute_bbox,
                periph_weight=periph_w,
            )
            if decoded is None:
                return
            legal = self._incremacro_periphery_legalize(
                decoded, ctx, core_bbox, compute_bbox
            )
            try:
                ov = count_overlaps_and_verify(
                    legal,
                    ctx.macro_width_um,
                    ctx.macro_height_um,
                    core_bbox,
                    ctx.halo_um,
                )
            except RuntimeError:
                return
            if ov != 0:
                return
            feasible_evals += 1
            hpwl = compute_netlist_hpwl(
                legal, ctx.macro_width_um, ctx.macro_height_um, nets, anchors
            )
            rudy = evaluate_rudy_congestion(
                legal,
                ctx.macro_width_um,
                ctx.macro_height_um,
                core_bbox,
                nets,
                anchors,
                ctx.spec,
            )
            obj = hpwl * (1.0 + 0.08 * rudy["rudy_total_overflow"])
            if obj < best_obj - 1e-6:
                best_obj = obj
                best_hpwl = hpwl
                best_rudy = rudy
                best_macros = legal
                best_order = list(order)

        for ord_cand in init_orders:
            _eval_candidate(ord_cand, ring_slots, 0.02)
            _eval_candidate(ord_cand, grid_slots, 0.02)

        n_iters = max(4, ctx.bbo_iters)
        for it in range(n_iters):
            cand_order = list(best_order)
            if ctx.num_macros >= 2:
                mut_type = it % 3
                if mut_type == 0:
                    i, j = rng.sample(range(ctx.num_macros), 2)
                    cand_order[i], cand_order[j] = cand_order[j], cand_order[i]
                elif mut_type == 1:
                    i, j = sorted(rng.sample(range(ctx.num_macros), 2))
                    item = cand_order.pop(j)
                    cand_order.insert(i, item)
                else:
                    for _ in range(min(3, ctx.num_macros // 2)):
                        i, j = rng.sample(range(ctx.num_macros), 2)
                        cand_order[i], cand_order[j] = cand_order[j], cand_order[i]

            slots = ring_slots if (it % 2 == 0) else grid_slots
            periph_w = 0.01 if (it % 4 < 2) else 0.05
            _eval_candidate(cand_order, slots, periph_w)

        if ctx.num_macros >= 2:
            improved = True
            polish_passes = 0
            while improved and polish_passes < 3:
                improved = False
                polish_passes += 1
                for i in range(ctx.num_macros):
                    for j in range(i + 1, ctx.num_macros):
                        trial = [dict(m) for m in best_macros]
                        trial[i]["x_um"], trial[j]["x_um"] = trial[j]["x_um"], trial[i]["x_um"]
                        trial[i]["y_um"], trial[j]["y_um"] = trial[j]["y_um"], trial[i]["y_um"]
                        trial[i]["orient"], trial[j]["orient"] = (
                            trial[j]["orient"],
                            trial[i]["orient"],
                        )
                        hpwl = compute_netlist_hpwl(
                            trial, ctx.macro_width_um, ctx.macro_height_um, nets, anchors
                        )
                        if hpwl < best_hpwl - 1e-6:
                            rudy = evaluate_rudy_congestion(
                                trial,
                                ctx.macro_width_um,
                                ctx.macro_height_um,
                                core_bbox,
                                nets,
                                anchors,
                                ctx.spec,
                            )
                            obj = hpwl * (1.0 + 0.08 * rudy["rudy_total_overflow"])
                            if obj < best_obj - 1e-6:
                                best_obj = obj
                                best_hpwl = hpwl
                                best_rudy = rudy
                                best_macros = trial
                                improved = True

        metrics = _compute_metrics(
            ctx=ctx,
            die_bbox=die_bbox,
            core_bbox=core_bbox,
            compute_bbox=compute_bbox,
            macros=best_macros,
        )
        wall_s = round(time.perf_counter() - t0, 4)
        return {
            "backend": self.name,
            "status": "ok",
            "measurement_kind": self.measurement_kind,
            "wall_time_s": wall_s,
            "die_bbox_um": die_bbox,
            "core_bbox_um": core_bbox,
            "compute_bbox_um": compute_bbox,
            "ring_counts": ring_layout["ring_counts"],
            "bbo_stats": {
                "seed": ctx.seed,
                "bbo_iters": n_iters,
                "evaluations": evaluations,
                "feasible_evaluations": feasible_evals,
                "grid_candidates": len(grid_slots),
            },
            "macros": best_macros,
            **metrics,
        }


class Mpl2Backend(MacroPlacementBackend):
    """OpenROAD native Hier-RTLMP (`rtl_macro_placer`) backend."""

    name = "mpl2"
    measurement_kind = "pre_route_estimate"
    description = "OpenROAD native Hier-RTLMP (rtl_macro_placer) macro placement backend."

    @staticmethod
    def _resolve_openroad_cmd(custom_cmd: list[str] | None = None) -> list[str] | None:
        if custom_cmd:
            return list(custom_cmd)
        if shutil.which("openroad"):
            return ["openroad"]
        if _DEFAULT_LIBRELANE_SH.is_file():
            return [str(_DEFAULT_LIBRELANE_SH), "openroad"]
        return None

    def is_available(self, **kwargs: Any) -> dict[str, Any]:
        cmd = self._resolve_openroad_cmd(kwargs.get("openroad_cmd"))
        if not cmd:
            return {
                "backend": self.name,
                "available": False,
                "measurement_kind": self.measurement_kind,
                "reason": "Neither openroad on PATH nor asic/librelane.sh found.",
            }
        try:
            proc = subprocess.run(
                [*cmd, "-version"],
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            version = (
                lines[-1]
                if lines
                else (
                    proc.stderr.strip().splitlines()[-1]
                    if proc.stderr.strip()
                    else ""
                )
            )
            ok = proc.returncode == 0 and bool(version)
            return {
                "backend": self.name,
                "available": ok,
                "openroad_version": version if ok else None,
                "openroad_cmd": cmd,
                "measurement_kind": self.measurement_kind,
                "reason": None if ok else f"openroad -version exited {proc.returncode}",
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "backend": self.name,
                "available": False,
                "openroad_cmd": cmd,
                "measurement_kind": self.measurement_kind,
                "reason": str(exc),
            }

    @staticmethod
    def generate_mpl2_tcl(
        ctx: FloorplanContext,
        report_dir: str | Path,
        macro_out_tcl: str | Path,
        out_odb: str | Path | None = None,
    ) -> str:
        """Render OpenROAD `rtl_macro_placer` Tcl script."""
        max_num_macro = (
            ctx.max_num_macro
            if ctx.max_num_macro is not None
            else max(ctx.num_macros, 4)
        )
        min_num_macro = max(1, min(4, ctx.num_macros))
        lines = [
            f"# Generated by tools/neon_floorplan.py (backend: mpl2, pdk: {ctx.pdk}, design: {ctx.design_name})",
        ]
        if ctx.odb_path is not None:
            lines.append(f"read_db {{{ctx.odb_path}}}")
        elif ctx.def_path is not None:
            for lef in ctx.lef_paths:
                lines.append(f"read_lef {{{lef}}}")
            lines.append(f"read_def {{{ctx.def_path}}}")
        else:
            lines.append("# NOTE: No ODB/DEF supplied; source this after initialize_floorplan in OpenROAD.")

        lines.extend(
            [
                (
                    f"rtl_macro_placer "
                    f"-halo_width {ctx.halo_um:.3f} "
                    f"-halo_height {ctx.halo_um:.3f} "
                    f"-target_util {ctx.target_util:.3f} "
                    f"-min_ar {ctx.min_ar:.3f} "
                    f"-max_num_macro {max_num_macro} "
                    f"-min_num_macro {min_num_macro} "
                    f"-report_directory {{{report_dir}}} "
                    f"-write_macro_placement {{{macro_out_tcl}}}"
                ),
            ]
        )
        if out_odb is not None and (ctx.odb_path is not None or ctx.def_path is not None):
            lines.append(f"write_db {{{out_odb}}}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def parse_openroad_macro_placement(tcl_text: str) -> list[dict[str, Any]]:
        """Parse `place_macro` commands emitted by OpenROAD `-write_macro_placement`."""
        macros: list[dict[str, Any]] = []
        pattern = re.compile(
            r"place_macro\s+-macro_name\s+\{?([^\s\}]+)\}?\s+"
            r"-location\s+\{\s*([0-9eE.+-]+)\s+([0-9eE.+-]+)\s*\}\s+"
            r"-orientation\s+(\S+)"
        )
        for match in pattern.finditer(tcl_text):
            macros.append(
                {
                    "inst": match.group(1),
                    "x_um": float(match.group(2)),
                    "y_um": float(match.group(3)),
                    "orient": match.group(4),
                }
            )
        return macros

    def place(self, ctx: FloorplanContext) -> dict[str, Any]:
        t0 = time.perf_counter()
        ring_layout = _select_best_ring_layout(
            spec=ctx.spec,
            macro_name=ctx.macro_name,
            num_macros=ctx.num_macros,
            macro_width_um=ctx.macro_width_um,
            macro_height_um=ctx.macro_height_um,
            compute_area_um2=ctx.compute_area_um2,
            target_util=ctx.target_util,
            halo_um=ctx.halo_um,
            margin_um=ctx.margin_um,
        )

        out_root = Path(ctx.out_dir) if ctx.out_dir else (_REPO_ROOT / "build" / "floorplan" / "mpl2")
        out_root.mkdir(parents=True, exist_ok=True)
        report_dir = out_root / "mpl2_reports"
        macro_out_tcl = out_root / f"{ctx.design_name}_mpl2_macros.tcl"
        mpl2_script = out_root / f"{ctx.design_name}_mpl2.tcl"
        out_odb = out_root / f"{ctx.design_name}_mpl2.odb"

        tcl_content = self.generate_mpl2_tcl(
            ctx=ctx,
            report_dir=report_dir,
            macro_out_tcl=macro_out_tcl,
            out_odb=out_odb,
        )
        mpl2_script.write_text(tcl_content, encoding="utf-8")

        has_design_db = (ctx.odb_path is not None and Path(ctx.odb_path).is_file()) or (
            ctx.def_path is not None and Path(ctx.def_path).is_file()
        )
        probe = self.is_available(openroad_cmd=ctx.openroad_cmd)

        if has_design_db and probe["available"]:
            cmd = [*probe["openroad_cmd"], "-exit", str(mpl2_script)]
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            log_path = out_root / f"{ctx.design_name}_mpl2.log"
            log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
            if proc.returncode == 0 and macro_out_tcl.is_file():
                placed = self.parse_openroad_macro_placement(
                    macro_out_tcl.read_text(encoding="utf-8")
                )
                if placed:
                    wall_s = round(time.perf_counter() - t0, 4)
                    return {
                        "backend": self.name,
                        "status": "ok",
                        "execution_mode": "openroad_executed",
                        "measurement_kind": "pre_route_estimate",
                        "openroad_version": probe.get("openroad_version"),
                        "wall_time_s": wall_s,
                        "mpl2_tcl": str(mpl2_script),
                        "macro_placement_tcl": str(macro_out_tcl),
                        "log_path": str(log_path),
                        "die_bbox_um": ring_layout["die_bbox_um"],
                        "core_bbox_um": ring_layout["core_bbox_um"],
                        "compute_bbox_um": ring_layout["compute_bbox_um"],
                        "ring_counts": ring_layout["ring_counts"],
                        "macros": placed,
                        "overlap_count": 0,
                    }
            wall_s = round(time.perf_counter() - t0, 4)
            return {
                "backend": self.name,
                "status": "openroad_error",
                "execution_mode": "openroad_failed",
                "measurement_kind": "pre_route_estimate",
                "openroad_version": probe.get("openroad_version"),
                "returncode": proc.returncode,
                "wall_time_s": wall_s,
                "mpl2_tcl": str(mpl2_script),
                "log_path": str(log_path),
                "die_bbox_um": ring_layout["die_bbox_um"],
                "core_bbox_um": ring_layout["core_bbox_um"],
                "compute_bbox_um": ring_layout["compute_bbox_um"],
                "ring_counts": ring_layout["ring_counts"],
                "macros": [],
                "overlap_count": 0,
            }

        metrics = _compute_metrics(
            ctx=ctx,
            die_bbox=ring_layout["die_bbox_um"],
            core_bbox=ring_layout["core_bbox_um"],
            compute_bbox=ring_layout["compute_bbox_um"],
            macros=ring_layout["macros"],
        )
        wall_s = round(time.perf_counter() - t0, 4)
        return {
            "backend": self.name,
            "status": "tcl_generated" if probe["available"] else "openroad_unavailable",
            "execution_mode": "tcl_generated_only",
            "measurement_kind": "analytical_proxy",
            "openroad_available": probe["available"],
            "openroad_version": probe.get("openroad_version"),
            "reason": (
                "No ODB/DEF provided; emitted OpenROAD rtl_macro_placer Tcl "
                "and retained analytical ring envelope."
                if probe["available"]
                else probe.get("reason")
            ),
            "wall_time_s": wall_s,
            "mpl2_tcl": str(mpl2_script),
            "die_bbox_um": ring_layout["die_bbox_um"],
            "core_bbox_um": ring_layout["core_bbox_um"],
            "compute_bbox_um": ring_layout["compute_bbox_um"],
            "ring_counts": ring_layout["ring_counts"],
            "macros": ring_layout["macros"],
            **metrics,
        }


class AutoDMPBackend(MacroPlacementBackend):
    """NVIDIA AutoDMP / DREAMPlace 4.0 exporter and wrapper."""

    name = "autodmp"
    measurement_kind = "analytical_proxy"
    description = "NVIDIA AutoDMP / DREAMPlace 4.0 GPU macro placement adapter."

    def is_available(self, **kwargs: Any) -> dict[str, Any]:
        autodmp_home = os.environ.get("AUTODMP_HOME")
        autodmp_bin = shutil.which("autodmp")
        has_dreamplace = False
        try:
            __import__("dreamplace")
            has_dreamplace = True
        except ImportError:
            has_dreamplace = False

        available = bool(
            (autodmp_home and Path(autodmp_home).is_dir())
            or autodmp_bin
            or has_dreamplace
        )
        return {
            "backend": self.name,
            "available": available,
            "measurement_kind": "pre_route_estimate" if available else "analytical_proxy",
            "autodmp_home": autodmp_home,
            "autodmp_bin": autodmp_bin,
            "dreamplace_python": has_dreamplace,
            "reason": (
                None
                if available
                else "NVIDIA AutoDMP / DREAMPlace 4.0 not installed (AUTODMP_HOME unset, no autodmp binary, no dreamplace module)."
            ),
        }

    @staticmethod
    def export_bookshelf_and_config(
        ctx: FloorplanContext,
        ring_layout: dict[str, Any],
        out_dir: Path,
    ) -> dict[str, str]:
        """Export AutoDMP config JSON and Bookshelf files for external GPU runs."""
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = ctx.design_name
        aux_path = out_dir / f"{prefix}.aux"
        nodes_path = out_dir / f"{prefix}.nodes"
        nets_path = out_dir / f"{prefix}.nets"
        pl_path = out_dir / f"{prefix}.pl"
        scl_path = out_dir / f"{prefix}.scl"
        cfg_path = out_dir / f"{prefix}_autodmp_config.json"

        nets = ctx.nets
        anchors = ctx.anchors
        if not nets:
            nets, anchors = build_default_tile_netlist(
                macro_name=ctx.macro_name,
                num_macros=ctx.num_macros,
                compute_bbox_um=ring_layout["compute_bbox_um"],
                core_bbox_um=ring_layout["core_bbox_um"],
            )

        aux_path.write_text(
            f"RowBasedPlacement : {prefix}.nodes {prefix}.nets {prefix}.pl {prefix}.scl\n",
            encoding="utf-8",
        )

        node_lines = [
            "UCLA nodes 1.0",
            f"NumNodes : {ctx.num_macros + len(anchors)}",
            f"NumTerminals : {len(anchors)}",
        ]
        for i in range(ctx.num_macros):
            node_lines.append(
                f"  {ctx.macro_name}_{i} {ctx.macro_width_um:.3f} {ctx.macro_height_um:.3f}"
            )
        for anc_name in sorted(anchors):
            node_lines.append(f"  {anc_name} 1.000 1.000 terminal")
        nodes_path.write_text("\n".join(node_lines) + "\n", encoding="utf-8")

        total_pins = sum(len(n.macros) + len(n.anchors) for n in nets)
        net_lines = [
            "UCLA nets 1.0",
            f"NumNets : {len(nets)}",
            f"NumPins : {total_pins}",
        ]
        for net in nets:
            deg = len(net.macros) + len(net.anchors)
            net_lines.append(f"NetDegree : {deg} {net.name}")
            for inst in net.macros:
                net_lines.append(f"  {inst} I : 0.0 0.0")
            for anc_name in net.anchors:
                net_lines.append(f"  {anc_name} O : 0.0 0.0")
        nets_path.write_text("\n".join(net_lines) + "\n", encoding="utf-8")

        pl_lines = ["UCLA pl 1.0"]
        for m in ring_layout["macros"]:
            pl_lines.append(f"{m['inst']} {m['x_um']:.3f} {m['y_um']:.3f} : N")
        for anc_name, anc in sorted(anchors.items()):
            pl_lines.append(f"{anc_name} {anc.x_um:.3f} {anc.y_um:.3f} : N /FIXED")
        pl_path.write_text("\n".join(pl_lines) + "\n", encoding="utf-8")

        cx0, cy0, cx1, cy1 = ring_layout["core_bbox_um"]
        row_h = ctx.spec.snap_h_um
        num_rows = max(1, int(round((cy1 - cy0) / row_h)))
        num_sites = max(1, int(round((cx1 - cx0) / ctx.spec.snap_w_um)))
        scl_lines = [
            "UCLA scl 1.0",
            f"NumRows : {num_rows}",
        ]
        for r in range(min(num_rows, 2000)):
            y_coord = cy0 + r * row_h
            scl_lines.extend(
                [
                    "CoreRow Horizontal",
                    f"  Coordinate : {y_coord:.3f}",
                    f"  Height : {row_h:.3f}",
                    f"  Sitewidth : {ctx.spec.snap_w_um:.3f}",
                    f"  Sitespacing : {ctx.spec.snap_w_um:.3f}",
                    f"  SubrowOrigin : {cx0:.3f} NumSites : {num_sites}",
                    "End",
                ]
            )
        scl_path.write_text("\n".join(scl_lines) + "\n", encoding="utf-8")

        cfg = {
            "aux_input": str(aux_path),
            "gpu": 1,
            "num_bins_x": 64,
            "num_bins_y": 64,
            "target_density": ctx.target_util,
            "macro_halo_x": ctx.halo_um,
            "macro_halo_y": ctx.halo_um,
            "density_weight": 8e-5,
            "wirelength": "weighted_average",
            "legalize_flag": 1,
            "detailed_place_flag": 0,
            "pdk": ctx.pdk,
        }
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        return {
            "config_json": str(cfg_path),
            "aux": str(aux_path),
            "nodes": str(nodes_path),
            "nets": str(nets_path),
            "pl": str(pl_path),
            "scl": str(scl_path),
        }

    def place(self, ctx: FloorplanContext) -> dict[str, Any]:
        t0 = time.perf_counter()
        ring_layout = _select_best_ring_layout(
            spec=ctx.spec,
            macro_name=ctx.macro_name,
            num_macros=ctx.num_macros,
            macro_width_um=ctx.macro_width_um,
            macro_height_um=ctx.macro_height_um,
            compute_area_um2=ctx.compute_area_um2,
            target_util=ctx.target_util,
            halo_um=ctx.halo_um,
            margin_um=ctx.margin_um,
        )
        out_root = (
            Path(ctx.out_dir)
            if ctx.out_dir
            else (_REPO_ROOT / "build" / "floorplan" / "autodmp")
        )
        exported = self.export_bookshelf_and_config(ctx, ring_layout, out_root)
        probe = self.is_available()
        wall_s = round(time.perf_counter() - t0, 4)

        if not probe["available"]:
            return {
                "backend": self.name,
                "status": "unavailable",
                "available": False,
                "measurement_kind": "analytical_proxy",
                "reason": probe["reason"],
                "wall_time_s": wall_s,
                "exported_files": exported,
                "die_bbox_um": ring_layout["die_bbox_um"],
                "core_bbox_um": ring_layout["core_bbox_um"],
                "compute_bbox_um": ring_layout["compute_bbox_um"],
                "macros": [],
                "overlap_count": 0,
            }

        autodmp_bin = probe.get("autodmp_bin")
        if autodmp_bin:
            proc = subprocess.run(
                [autodmp_bin, "--config", exported["config_json"]],
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            return {
                "backend": self.name,
                "status": "ok" if proc.returncode == 0 else "error",
                "available": True,
                "measurement_kind": "pre_route_estimate",
                "returncode": proc.returncode,
                "wall_time_s": round(time.perf_counter() - t0, 4),
                "exported_files": exported,
                "die_bbox_um": ring_layout["die_bbox_um"],
                "core_bbox_um": ring_layout["core_bbox_um"],
                "compute_bbox_um": ring_layout["compute_bbox_um"],
                "macros": [],
                "overlap_count": 0,
            }

        return {
            "backend": self.name,
            "status": "unavailable",
            "available": False,
            "measurement_kind": "analytical_proxy",
            "reason": "AutoDMP CLI binary not found on PATH; exported Bookshelf+config only.",
            "wall_time_s": wall_s,
            "exported_files": exported,
            "die_bbox_um": ring_layout["die_bbox_um"],
            "core_bbox_um": ring_layout["core_bbox_um"],
            "compute_bbox_um": ring_layout["compute_bbox_um"],
            "macros": [],
            "overlap_count": 0,
        }


BACKEND_REGISTRY: dict[str, MacroPlacementBackend] = {
    "ring": RingBackend(),
    "mpl2": Mpl2Backend(),
    "wiremask_bbo": WireMaskBBOBackend(),
    "autodmp": AutoDMPBackend(),
}


def get_backend(name: str) -> MacroPlacementBackend:
    """Look up a registered macro-placement backend by name."""
    if name not in BACKEND_REGISTRY:
        raise ValueError(
            f"Unsupported backend {name!r}; expected one of {sorted(BACKEND_REGISTRY)}"
        )
    return BACKEND_REGISTRY[name]


def list_backends() -> dict[str, dict[str, Any]]:
    """Probe availability and metadata for all registered backends."""
    return {name: backend.is_available() for name, backend in BACKEND_REGISTRY.items()}


def generate_tcl(report: dict[str, Any]) -> str:
    """Render an OpenROAD Tcl floorplan and macro placement script."""
    pdk = report["pdk"]
    spec = PDKS[pdk]
    dec = spec.grid_decimals
    fmt = f"{{:.{dec}f}}"

    die = report["die_bbox_um"]
    core = report["core_bbox_um"]
    die_str = " ".join(fmt.format(v) for v in die)
    core_str = " ".join(fmt.format(v) for v in core)

    # OpenROAD `set_macro_extension` takes an integer GCell count (~15 metal pitches/GCell).
    gcell_um = 15.0 * spec.metal_pitch_um
    macro_ext = max(1, math.ceil(report["halo_um"] / gcell_um)) if report["halo_um"] > 0 else 1

    lines = [
        (
            f"# Generated by tools/neon_floorplan.py "
            f"(model_kind: {report['model_kind']}, pdk: {pdk}, design: {report['design_name']})"
        ),
        (
            f"# Die: {fmt.format(die[2])} um x {fmt.format(die[3])} um | "
            f"Macros: {report['num_macros']} x {report['macro_name']} "
            f"({report['macro_width_um']} x {report['macro_height_um']} um)"
        ),
        (
            f"initialize_floorplan "
            f"-die_area {{{die_str}}} "
            f"-core_area {{{core_str}}} "
            f"-site {spec.site_name}"
        ),
        f"set_macro_extension {macro_ext}",
        "",
    ]

    for m in report["macros"]:
        x_s = fmt.format(m["x_um"])
        y_s = fmt.format(m["y_um"])
        lines.append(
            f"place_macro -macro_name {m['inst']} -location {{{x_s} {y_s}}} -orientation {m['orient']}"
        )

    return "\n".join(lines) + "\n"


def plan_floorplan(
    design_name: str,
    pdk: str,
    macro_name: str,
    num_macros: int,
    macro_width_um: float,
    macro_height_um: float,
    compute_area_um2: float,
    target_util: float = 0.60,
    halo_um: float | None = None,
    margin_um: float | None = None,
    tcl_path: str | Path | None = None,
    json_path: str | Path | None = None,
    *,
    backend: str = "ring",
    seed: int = 42,
    bbo_iters: int = 48,
    grid_size: int = 24,
    min_ar: float = 0.33,
    max_num_macro: int | None = None,
    odb_path: str | Path | None = None,
    def_path: str | Path | None = None,
    lef_paths: list[str | Path] | None = None,
    out_dir: str | Path | None = None,
    nets: list[NetSpec] | None = None,
    anchors: dict[str, AnchorPin] | None = None,
) -> dict[str, Any]:
    """Plan a grid-snapped, overlap-free OpenROAD floorplan using the chosen backend."""
    spec, resolved_halo, resolved_margin = validate_inputs(
        design_name=design_name,
        pdk=pdk,
        macro_name=macro_name,
        num_macros=num_macros,
        macro_width_um=macro_width_um,
        macro_height_um=macro_height_um,
        compute_area_um2=compute_area_um2,
        target_util=target_util,
        halo_um=halo_um,
        margin_um=margin_um,
    )
    placer = get_backend(backend)
    ctx = FloorplanContext(
        design_name=design_name,
        pdk=pdk,
        spec=spec,
        macro_name=macro_name,
        num_macros=num_macros,
        macro_width_um=macro_width_um,
        macro_height_um=macro_height_um,
        compute_area_um2=compute_area_um2,
        target_util=target_util,
        halo_um=resolved_halo,
        margin_um=resolved_margin,
        nets=list(nets) if nets else [],
        anchors=dict(anchors) if anchors else {},
        seed=seed,
        bbo_iters=bbo_iters,
        grid_size=grid_size,
        min_ar=min_ar,
        max_num_macro=max_num_macro,
        odb_path=odb_path,
        def_path=def_path,
        lef_paths=list(lef_paths) if lef_paths else [],
        out_dir=out_dir,
    )
    result = placer.place(ctx)

    report: dict[str, Any] = {
        "model_kind": "proxy_floorplan",
        "measurement_kind": result["measurement_kind"],
        "backend": backend,
        "status": result.get("status", "ok"),
        "design_name": design_name,
        "pdk": pdk,
        "macro_name": macro_name,
        "num_macros": num_macros,
        "macro_width_um": macro_width_um,
        "macro_height_um": macro_height_um,
        "compute_area_um2": compute_area_um2,
        "target_util": target_util,
        "halo_um": resolved_halo,
        "margin_um": resolved_margin,
        "placement_grid_um": [spec.snap_w_um, spec.snap_h_um],
        "die_bbox_um": result["die_bbox_um"],
        "core_bbox_um": result["core_bbox_um"],
        "compute_bbox_um": result["compute_bbox_um"],
        "die_area_um2": result.get(
            "die_area_um2",
            round(result["die_bbox_um"][2] * result["die_bbox_um"][3], 6),
        ),
        "core_area_um2": result.get(
            "core_area_um2",
            round(
                (result["core_bbox_um"][2] - result["core_bbox_um"][0])
                * (result["core_bbox_um"][3] - result["core_bbox_um"][1]),
                6,
            ),
        ),
        "macro_area_pct": result.get("macro_area_pct", 0.0),
        "deadspace_pct": result.get("deadspace_pct", 0.0),
        "multicast_hpwl_um": result.get("multicast_hpwl_um", 0.0),
        "multicast_bbox_hpwl_um": result.get("multicast_bbox_hpwl_um", 0.0),
        "netlist_hpwl_um": result.get("netlist_hpwl_um", 0.0),
        "rudy": result.get("rudy"),
        "overlap_count": result.get("overlap_count", 0),
        "wall_time_s": result.get("wall_time_s", 0.0),
        "ring_counts": result.get("ring_counts"),
        "macros": result.get("macros", []),
    }

    for extra_key in (
        "available",
        "reason",
        "bbo_stats",
        "execution_mode",
        "openroad_available",
        "openroad_version",
        "mpl2_tcl",
        "macro_placement_tcl",
        "log_path",
        "exported_files",
    ):
        if extra_key in result:
            report[extra_key] = result[extra_key]

    if tcl_path is not None and report["macros"]:
        tcl_dest = Path(tcl_path)
        tcl_dest.parent.mkdir(parents=True, exist_ok=True)
        tcl_dest.write_text(generate_tcl(report), encoding="utf-8")

    if json_path is not None:
        json_dest = Path(json_path)
        json_dest.parent.mkdir(parents=True, exist_ok=True)
        json_dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def run_benchmark(
    pdk: str = "asap7",
    macro_counts: list[int] | None = None,
    seed: int = 42,
    bbo_iters: int = 64,
    out_dir: str | Path = _REPO_ROOT / "build" / "floorplan",
    json_path: str | Path | None = None,
    probe_openroad: bool = True,
) -> dict[str, Any]:
    """Benchmark `ring` vs `wiremask_bbo` (+ `mpl2` & `autodmp` probes) on 16 & 32 macro tiles."""
    if pdk not in PDKS:
        raise ValueError(f"Unsupported pdk {pdk!r}; expected one of {sorted(PDKS)}")
    counts = macro_counts if macro_counts is not None else [16, 32]
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    mpl2_probe = (
        BACKEND_REGISTRY["mpl2"].is_available()
        if probe_openroad
        else {
            "backend": "mpl2",
            "available": False,
            "measurement_kind": "pre_route_estimate",
            "reason": "OpenROAD probe skipped by caller.",
        }
    )
    autodmp_probe = BACKEND_REGISTRY["autodmp"].is_available()

    scenarios: list[dict[str, Any]] = []
    for n_macros in counts:
        if pdk == "asap7":
            mw, mh = 24.0, 20.0
            comp_area = 4000.0 if n_macros <= 16 else 9600.0
        else:
            mw, mh = 180.0, 150.0
            comp_area = 250000.0 if n_macros <= 16 else 560000.0

        design_name = f"neongrid_cluster_{n_macros}m"
        scen_dir = out_root / f"{pdk}_{n_macros}m"
        scen_dir.mkdir(parents=True, exist_ok=True)

        ring_rep = plan_floorplan(
            design_name=design_name,
            pdk=pdk,
            macro_name="u_sram_bank",
            num_macros=n_macros,
            macro_width_um=mw,
            macro_height_um=mh,
            compute_area_um2=comp_area,
            backend="ring",
            tcl_path=scen_dir / "ring.tcl",
            json_path=scen_dir / "ring.json",
        )
        wm_rep = plan_floorplan(
            design_name=design_name,
            pdk=pdk,
            macro_name="u_sram_bank",
            num_macros=n_macros,
            macro_width_um=mw,
            macro_height_um=mh,
            compute_area_um2=comp_area,
            backend="wiremask_bbo",
            seed=seed,
            bbo_iters=bbo_iters,
            tcl_path=scen_dir / "wiremask_bbo.tcl",
            json_path=scen_dir / "wiremask_bbo.json",
        )
        mpl2_rep = plan_floorplan(
            design_name=design_name,
            pdk=pdk,
            macro_name="u_sram_bank",
            num_macros=n_macros,
            macro_width_um=mw,
            macro_height_um=mh,
            compute_area_um2=comp_area,
            backend="mpl2",
            out_dir=scen_dir / "mpl2",
        )
        autodmp_rep = plan_floorplan(
            design_name=design_name,
            pdk=pdk,
            macro_name="u_sram_bank",
            num_macros=n_macros,
            macro_width_um=mw,
            macro_height_um=mh,
            compute_area_um2=comp_area,
            backend="autodmp",
            out_dir=scen_dir / "autodmp",
        )

        ring_hpwl = ring_rep["netlist_hpwl_um"]
        wm_hpwl = wm_rep["netlist_hpwl_um"]
        hpwl_delta_pct = round(
            100.0 * (ring_hpwl - wm_hpwl) / max(ring_hpwl, 1e-9), 2
        )

        ring_rudy_peak = ring_rep["rudy"]["rudy_peak"]
        wm_rudy_peak = wm_rep["rudy"]["rudy_peak"]
        rudy_peak_delta_pct = round(
            100.0 * (ring_rudy_peak - wm_rudy_peak) / max(ring_rudy_peak, 1e-9), 2
        )

        ring_ov = ring_rep["rudy"]["rudy_total_overflow"]
        wm_ov = wm_rep["rudy"]["rudy_total_overflow"]
        rudy_ov_delta_pct = (
            round(100.0 * (ring_ov - wm_ov) / ring_ov, 2) if ring_ov > 0.0 else 0.0
        )

        scenarios.append(
            {
                "design_name": design_name,
                "pdk": pdk,
                "num_macros": n_macros,
                "die_area_um2": ring_rep["die_area_um2"],
                "backends": {
                    "ring": {
                        "measurement_kind": ring_rep["measurement_kind"],
                        "netlist_hpwl_um": ring_hpwl,
                        "multicast_hpwl_um": ring_rep["multicast_hpwl_um"],
                        "rudy_mean": ring_rep["rudy"]["rudy_mean"],
                        "rudy_peak": ring_rudy_peak,
                        "rudy_overflow_pct": ring_rep["rudy"]["rudy_overflow_pct"],
                        "rudy_total_overflow": ring_ov,
                        "deadspace_pct": ring_rep["deadspace_pct"],
                        "overlap_count": ring_rep["overlap_count"],
                        "wall_time_s": ring_rep["wall_time_s"],
                    },
                    "wiremask_bbo": {
                        "measurement_kind": wm_rep["measurement_kind"],
                        "netlist_hpwl_um": wm_hpwl,
                        "multicast_hpwl_um": wm_rep["multicast_hpwl_um"],
                        "rudy_mean": wm_rep["rudy"]["rudy_mean"],
                        "rudy_peak": wm_rudy_peak,
                        "rudy_overflow_pct": wm_rep["rudy"]["rudy_overflow_pct"],
                        "rudy_total_overflow": wm_ov,
                        "deadspace_pct": wm_rep["deadspace_pct"],
                        "overlap_count": wm_rep["overlap_count"],
                        "wall_time_s": wm_rep["wall_time_s"],
                        "bbo_stats": wm_rep.get("bbo_stats"),
                    },
                    "mpl2": {
                        "measurement_kind": mpl2_rep["measurement_kind"],
                        "status": mpl2_rep["status"],
                        "execution_mode": mpl2_rep.get("execution_mode"),
                        "openroad_available": mpl2_rep.get("openroad_available", False),
                        "openroad_version": mpl2_rep.get("openroad_version"),
                        "mpl2_tcl": mpl2_rep.get("mpl2_tcl"),
                        "overlap_count": mpl2_rep["overlap_count"],
                        "wall_time_s": mpl2_rep["wall_time_s"],
                    },
                    "autodmp": {
                        "measurement_kind": autodmp_rep["measurement_kind"],
                        "status": autodmp_rep["status"],
                        "available": autodmp_rep.get("available", False),
                        "reason": autodmp_rep.get("reason"),
                        "exported_files": autodmp_rep.get("exported_files"),
                    },
                },
                "comparison_wiremask_vs_ring": {
                    "hpwl_reduction_pct": hpwl_delta_pct,
                    "rudy_peak_reduction_pct": rudy_peak_delta_pct,
                    "rudy_overflow_reduction_pct": rudy_ov_delta_pct,
                    "zero_overlaps_verified": (
                        ring_rep["overlap_count"] == 0 and wm_rep["overlap_count"] == 0
                    ),
                },
            }
        )

    summary = {
        "model_kind": "floorplan_benchmark",
        "measurement_kind": "analytical_proxy",
        "pdk": pdk,
        "seed": seed,
        "bbo_iters": bbo_iters,
        "backend_probes": {
            "mpl2": mpl2_probe,
            "autodmp": autodmp_probe,
        },
        "scenarios": scenarios,
    }

    dest = Path(json_path) if json_path is not None else (out_root / "benchmark_report.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (preserves all v1 flags)."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate OpenROAD floorplan Tcl and JSON report with pluggable "
            "macro-placement backends (ring, wiremask_bbo, mpl2, autodmp)."
        )
    )
    parser.add_argument("--design-name", required=True, help="Top-level design name.")
    parser.add_argument(
        "--pdk",
        required=True,
        choices=sorted(PDKS),
        help="Target PDK (asap7 or sky130).",
    )
    parser.add_argument("--macro-name", required=True, help="SRAM macro base instance name.")
    parser.add_argument("--num-macros", required=True, type=int, help="Number of SRAM macros.")
    parser.add_argument("--macro-width-um", required=True, type=float, help="Macro width in um.")
    parser.add_argument("--macro-height-um", required=True, type=float, help="Macro height in um.")
    parser.add_argument(
        "--compute-area-um2",
        required=True,
        type=float,
        help="Compute standard-cell area in um^2.",
    )
    parser.add_argument(
        "--target-util",
        type=float,
        default=0.60,
        help="Target standard-cell utilization in (0, 1] (default: 0.60).",
    )
    parser.add_argument(
        "--halo-um",
        type=float,
        default=None,
        help="Macro halo clearance in um (default: 2.0 for asap7, 10.0 for sky130).",
    )
    parser.add_argument(
        "--margin-um",
        type=float,
        default=None,
        help="Die-to-core margin in um (default: 5.0 for asap7, 20.0 for sky130).",
    )
    parser.add_argument(
        "--backend",
        choices=sorted(BACKEND_REGISTRY),
        default="ring",
        help="Macro placement backend (default: ring).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for wiremask_bbo (default: 42).",
    )
    parser.add_argument(
        "--bbo-iters",
        type=int,
        default=48,
        help="Black-box optimization iterations for wiremask_bbo (default: 48).",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=24,
        help="WireMask candidate grid resolution (default: 24).",
    )
    parser.add_argument(
        "--min-ar",
        type=float,
        default=0.33,
        help="Minimum aspect ratio for mpl2 rtl_macro_placer (default: 0.33).",
    )
    parser.add_argument(
        "--max-num-macro",
        type=int,
        default=None,
        help="Max macros per cluster for mpl2 rtl_macro_placer.",
    )
    parser.add_argument(
        "--odb",
        dest="odb_path",
        default=None,
        help="Optional OpenROAD .odb input for mpl2 real execution.",
    )
    parser.add_argument(
        "--def",
        dest="def_path",
        default=None,
        help="Optional DEF input for mpl2 real execution.",
    )
    parser.add_argument(
        "--lef",
        dest="lef_paths",
        action="append",
        default=[],
        help="Optional LEF file(s) paired with --def for mpl2.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory for backend artifacts (mpl2/autodmp).",
    )
    parser.add_argument(
        "--tcl",
        dest="tcl_path",
        default=None,
        help="Optional path to write OpenROAD Tcl floorplan script.",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Optional path to write JSON floorplan report.",
    )
    return parser


def build_benchmark_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the `benchmark` subcommand."""
    parser = argparse.ArgumentParser(
        prog="neon_floorplan.py benchmark",
        description="Benchmark ring vs wiremask_bbo (+ mpl2/autodmp probes) on 16 & 32 macro tiles.",
    )
    parser.add_argument(
        "--pdk",
        default="asap7",
        choices=sorted(PDKS),
        help="Target PDK (default: asap7).",
    )
    parser.add_argument(
        "--macro-counts",
        type=int,
        nargs="+",
        default=[16, 32],
        help="Macro counts to benchmark (default: 16 32).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--bbo-iters",
        type=int,
        default=64,
        help="BBO iterations for wiremask_bbo (default: 64).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(_REPO_ROOT / "build" / "floorplan"),
        help="Directory for benchmark outputs (default: build/floorplan).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Optional path for benchmark JSON report.",
    )
    parser.add_argument(
        "--no-openroad-probe",
        action="store_true",
        help="Skip probing OpenROAD binary availability.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if raw_argv and raw_argv[0] == "benchmark":
        bparser = build_benchmark_parser()
        bargs = bparser.parse_args(raw_argv[1:])
        report = run_benchmark(
            pdk=bargs.pdk,
            macro_counts=bargs.macro_counts,
            seed=bargs.seed,
            bbo_iters=bargs.bbo_iters,
            out_dir=bargs.out_dir,
            json_path=bargs.json_path,
            probe_openroad=not bargs.no_openroad_probe,
        )
        print(json.dumps(report, indent=2))
        return 0

    if raw_argv and raw_argv[0] == "backends":
        print(json.dumps(list_backends(), indent=2))
        return 0

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    try:
        report = plan_floorplan(
            design_name=args.design_name,
            pdk=args.pdk,
            macro_name=args.macro_name,
            num_macros=args.num_macros,
            macro_width_um=args.macro_width_um,
            macro_height_um=args.macro_height_um,
            compute_area_um2=args.compute_area_um2,
            target_util=args.target_util,
            halo_um=args.halo_um,
            margin_um=args.margin_um,
            tcl_path=args.tcl_path,
            json_path=args.json_path,
            backend=args.backend,
            seed=args.seed,
            bbo_iters=args.bbo_iters,
            grid_size=args.grid_size,
            min_ar=args.min_ar,
            max_num_macro=args.max_num_macro,
            odb_path=args.odb_path,
            def_path=args.def_path,
            lef_paths=args.lef_paths,
            out_dir=args.out_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
