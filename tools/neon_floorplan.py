#!/usr/bin/env python3
"""OpenROAD auto-floorplanner & SRAM macro placement generator.

Rank 4 physical design accelerator for ASAP7 (7 nm FinFET) and SKY130 (130 nm)
proxy PDKs. Computes grid-snapped die/core bounding boxes, places SRAM macros
symmetrically on left/right (and top/bottom when needed) perimeter rings around
the central compute standard-cell region with full halo clearance, verifies zero
overlaps, estimates multicast star HPWL wirelength, and emits an OpenROAD Tcl
floorplan script plus a structured JSON report.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


_VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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
        x0 = m["x_um"]
        y0 = m["y_um"]
        x1 = x0 + macro_width_um
        y1 = y0 + macro_height_um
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
        ax0 = macros[i]["x_um"] - halo_um
        ay0 = macros[i]["y_um"] - halo_um
        ax1 = macros[i]["x_um"] + macro_width_um + halo_um
        ay1 = macros[i]["y_um"] + macro_height_um + halo_um
        for j in range(i + 1, n):
            bx0 = macros[j]["x_um"] - halo_um
            by0 = macros[j]["y_um"] - halo_um
            bx1 = macros[j]["x_um"] + macro_width_um + halo_um
            by1 = macros[j]["y_um"] + macro_height_um + halo_um
            if min(ax1, bx1) - max(ax0, bx0) > tol and min(ay1, by1) - max(ay0, by0) > tol:
                overlaps += 1
    return overlaps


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
) -> dict[str, Any]:
    """Plan a grid-snapped, overlap-free OpenROAD floorplan with ring SRAM macros."""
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
            halo_um=resolved_halo,
            margin_um=resolved_margin,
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

    macros = best_layout["macros"]
    die_bbox = best_layout["die_bbox_um"]
    core_bbox = best_layout["core_bbox_um"]
    compute_bbox = best_layout["compute_bbox_um"]

    overlap_count = count_overlaps_and_verify(
        macros=macros,
        macro_width_um=macro_width_um,
        macro_height_um=macro_height_um,
        core_bbox_um=core_bbox,
        halo_um=resolved_halo,
    )
    if overlap_count != 0:
        raise RuntimeError(
            f"Floorplan verification failed: overlap_count={overlap_count}"
        )

    die_area_um2 = round(die_bbox[2] * die_bbox[3], 6)
    core_area_um2 = round(
        (core_bbox[2] - core_bbox[0]) * (core_bbox[3] - core_bbox[1]), 6
    )
    total_macro_area_um2 = num_macros * macro_width_um * macro_height_um
    macro_area_pct = round(100.0 * total_macro_area_um2 / die_area_um2, 4)

    comp_cx = 0.5 * (compute_bbox[0] + compute_bbox[2])
    comp_cy = 0.5 * (compute_bbox[1] + compute_bbox[3])
    xs = [comp_cx]
    ys = [comp_cy]
    star_hpwl = 0.0
    for m in macros:
        mx = m["x_um"] + 0.5 * macro_width_um
        my = m["y_um"] + 0.5 * macro_height_um
        xs.append(mx)
        ys.append(my)
        star_hpwl += abs(mx - comp_cx) + abs(my - comp_cy)

    multicast_hpwl_um = round(star_hpwl, 3)
    multicast_bbox_hpwl_um = round((max(xs) - min(xs)) + (max(ys) - min(ys)), 3)

    report: dict[str, Any] = {
        "model_kind": "proxy_floorplan",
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
        "die_bbox_um": die_bbox,
        "core_bbox_um": core_bbox,
        "compute_bbox_um": compute_bbox,
        "die_area_um2": die_area_um2,
        "core_area_um2": core_area_um2,
        "macro_area_pct": macro_area_pct,
        "multicast_hpwl_um": multicast_hpwl_um,
        "multicast_bbox_hpwl_um": multicast_bbox_hpwl_um,
        "overlap_count": overlap_count,
        "ring_counts": best_layout["ring_counts"],
        "macros": macros,
    }

    if tcl_path is not None:
        tcl_dest = Path(tcl_path)
        tcl_dest.parent.mkdir(parents=True, exist_ok=True)
        tcl_dest.write_text(generate_tcl(report), encoding="utf-8")

    if json_path is not None:
        json_dest = Path(json_path)
        json_dest.parent.mkdir(parents=True, exist_ok=True)
        json_dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Generate OpenROAD floorplan Tcl and JSON report with ring SRAM macro placement."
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


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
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
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
