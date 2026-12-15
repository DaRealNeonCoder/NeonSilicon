"""bsg_fakeram-style proxy SRAM macro generator for OpenROAD / LibreLane.

Generates calibrated LEF 5.8, Liberty NLDM (.lib), and synthesizable
SystemVerilog (.sv) blackbox/simulation views for NeonGrid weight and KV
SRAM banks on ASAP7 (7 nm FinFET) and Sky130 (130 nm) proxy PDKs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


_VALID_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class PdkSpec:
    """Calibrated proxy PDK physical, grid, and electrical parameters."""

    name: str
    node_nm: int
    vdd_v: float
    bitcell_area_um2: float
    array_efficiency: float
    metal_pitch_um: float
    mfg_grid_um: float
    site_w_um: float
    site_h_um: float
    snap_w_um: float
    snap_h_um: float
    grid_decimals: int
    periph_base_area_um2: float
    periph_per_col_um2: float
    t_base_ps: float
    t_sqrt_bits_ps: float
    setup_base_ps: float
    setup_access_frac: float
    hold_base_ps: float
    hold_access_frac: float
    e_base_pj: float
    e_row_sqrt_pj: float
    e_col_pj: float
    e_array_pj: float
    write_energy_ratio: float
    leakage_per_bit_uw: float
    leakage_base_uw: float
    pin_cap_ff: float
    max_cap_ff: float
    min_cap_ff: float
    default_slew_ps: float
    hor_pin_layer: str
    ver_pin_layer: str
    pg_layer: str
    obs_low_layers: tuple[str, ...]
    pin_width_um: float
    pin_length_um: float
    pin_pitch_x_um: float
    pin_pitch_y_um: float
    lib_time_unit: str
    lib_time_scale_from_ps: float
    lib_cap_unit: tuple[int, str]
    lib_cap_scale_from_ff: float
    lib_leakage_unit: str
    lib_leakage_scale_from_uw: float
    lib_energy_scale_from_pj: float
    lib_slew_indices_ps: tuple[float, float, float]
    lib_load_indices_ff: tuple[float, float, float]


PDKS: dict[str, PdkSpec] = {
    "asap7": PdkSpec(
        name="asap7",
        node_nm=7,
        vdd_v=0.70,
        bitcell_area_um2=0.027,
        array_efficiency=0.68,
        metal_pitch_um=0.036,
        mfg_grid_um=0.001,
        site_w_um=0.054,
        site_h_um=0.270,
        snap_w_um=0.108,
        snap_h_um=0.540,
        grid_decimals=3,
        periph_base_area_um2=2.0,
        periph_per_col_um2=0.08,
        t_base_ps=120.0,
        t_sqrt_bits_ps=1.15,
        setup_base_ps=45.0,
        setup_access_frac=0.10,
        hold_base_ps=25.0,
        hold_access_frac=0.02,
        e_base_pj=0.15,
        e_row_sqrt_pj=0.015,
        e_col_pj=0.008,
        e_array_pj=0.0009,
        write_energy_ratio=1.35,
        leakage_per_bit_uw=0.0012,
        leakage_base_uw=2.5,
        pin_cap_ff=1.2,
        max_cap_ff=20.0,
        min_cap_ff=0.5,
        default_slew_ps=150.0,
        hor_pin_layer="M4",
        ver_pin_layer="M5",
        pg_layer="M6",
        obs_low_layers=("M1", "M2", "M3"),
        pin_width_um=0.024,
        pin_length_um=0.100,
        pin_pitch_x_um=0.096,
        pin_pitch_y_um=0.096,
        lib_time_unit="1ps",
        lib_time_scale_from_ps=1.0,
        lib_cap_unit=(1, "ff"),
        lib_cap_scale_from_ff=1.0,
        lib_leakage_unit="1pW",
        lib_leakage_scale_from_uw=1e6,
        lib_energy_scale_from_pj=1e3,
        lib_slew_indices_ps=(5.0, 20.0, 80.0),
        lib_load_indices_ff=(1.0, 5.0, 20.0),
    ),
    "sky130": PdkSpec(
        name="sky130",
        node_nm=130,
        vdd_v=1.80,
        bitcell_area_um2=2.10,
        array_efficiency=0.62,
        metal_pitch_um=0.34,
        mfg_grid_um=0.005,
        site_w_um=0.460,
        site_h_um=2.720,
        snap_w_um=0.460,
        snap_h_um=2.720,
        grid_decimals=3,
        periph_base_area_um2=150.0,
        periph_per_col_um2=5.0,
        t_base_ps=650.0,
        t_sqrt_bits_ps=7.50,
        setup_base_ps=180.0,
        setup_access_frac=0.12,
        hold_base_ps=80.0,
        hold_access_frac=0.02,
        e_base_pj=3.5,
        e_row_sqrt_pj=0.35,
        e_col_pj=0.18,
        e_array_pj=0.020,
        write_energy_ratio=1.35,
        leakage_per_bit_uw=0.0010,
        leakage_base_uw=1.5,
        pin_cap_ff=10.0,
        max_cap_ff=200.0,
        min_cap_ff=2.0,
        default_slew_ps=500.0,
        hor_pin_layer="met3",
        ver_pin_layer="met4",
        pg_layer="met5",
        obs_low_layers=("li1", "met1", "met2"),
        pin_width_um=0.300,
        pin_length_um=1.000,
        pin_pitch_x_um=1.840,
        pin_pitch_y_um=1.360,
        lib_time_unit="1ns",
        lib_time_scale_from_ps=1e-3,
        lib_cap_unit=(1, "pf"),
        lib_cap_scale_from_ff=1e-3,
        lib_leakage_unit="1mW",
        lib_leakage_scale_from_uw=1e-3,
        lib_energy_scale_from_pj=1.0,
        lib_slew_indices_ps=(10.0, 50.0, 200.0),
        lib_load_indices_ff=(5.0, 25.0, 100.0),
    ),
}


@dataclass(frozen=True)
class SramMetrics:
    """Computed physical and electrical proxy summary for an SRAM macro."""

    macro_name: str
    pdk: str
    model_kind: str
    depth: int
    width: int
    ports: int
    addr_bits: int
    capacity_kib: float
    width_um: float
    height_um: float
    area_um2: float
    access_time_ps: float
    setup_time_ps: float
    hold_time_ps: float
    read_energy_pj: float
    write_energy_pj: float
    leakage_uw: float
    max_freq_ghz: float
    vdd_v: float
    bitcell_area_um2: float
    array_efficiency: float
    metal_pitch_um: float
    mfg_grid_um: float
    snap_w_um: float
    snap_h_um: float

    def to_summary_dict(self) -> dict[str, Any]:
        """Return the public JSON summary dictionary."""
        return asdict(self)


def validate_params(name: str, depth: int, width: int, pdk: str, ports: int) -> None:
    """Validate macro generator inputs."""
    if not name or not _VALID_NAME_RE.match(name):
        raise ValueError(
            f"Invalid macro name {name!r}: must be a non-empty Verilog identifier"
        )
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if pdk not in PDKS:
        raise ValueError(f"Unsupported PDK {pdk!r}; expected one of {sorted(PDKS)}")
    if ports not in (1, 2):
        raise ValueError(f"ports must be 1 or 2, got {ports}")


def _snap_up(value: float, step: float, decimals: int) -> float:
    """Snap `value` up to the nearest integer multiple of `step`."""
    steps = math.ceil((value / step) - 1e-12)
    steps = max(1, steps)
    return round(steps * step, decimals)


def _snap_grid(value: float, grid: float, decimals: int) -> float:
    """Snap `value` to the nearest PDK manufacturing grid point."""
    steps = round(value / grid)
    return round(steps * grid, decimals)


def compute_metrics(
    name: str,
    depth: int,
    width: int,
    pdk: str,
    ports: int = 1,
) -> SramMetrics:
    """Compute calibrated proxy physical, timing, and power metrics."""
    validate_params(name, depth, width, pdk, ports)
    spec = PDKS[pdk]

    addr_bits = max(1, (depth - 1).bit_length())
    total_bits = depth * width
    capacity_kib = round(total_bits / 8192.0, 6)

    # Dual-port (2RW) macros pay bitcell, wordline, and sense-amp overheads.
    port_area_factor = 1.0 if ports == 1 else 1.40
    port_timing_factor = 1.0 if ports == 1 else 1.12
    port_energy_factor = 1.0 if ports == 1 else 1.25
    port_leakage_factor = 1.0 if ports == 1 else 1.35

    array_area = (
        total_bits * spec.bitcell_area_um2 * port_area_factor
    ) / spec.array_efficiency
    periph_area = (
        spec.periph_base_area_um2 + spec.periph_per_col_um2 * width * ports
    )
    raw_area = array_area + periph_area

    # Target ~1.15 aspect ratio while guaranteeing space for all edge pins.
    aspect = 1.15
    raw_w = math.sqrt(raw_area * aspect)
    raw_h = raw_area / raw_w

    tb_pins = 3 + addr_bits
    lr_pins = width * ports
    min_w_pins = (tb_pins + 4) * spec.pin_pitch_x_um
    min_h_pins = (lr_pins + 4) * spec.pin_pitch_y_um

    width_um = _snap_up(max(raw_w, min_w_pins), spec.snap_w_um, spec.grid_decimals)
    height_um = _snap_up(max(raw_h, min_h_pins), spec.snap_h_um, spec.grid_decimals)
    area_um2 = round(width_um * height_um, 6)

    sqrt_bits = math.sqrt(total_bits)
    sqrt_depth = math.sqrt(depth)

    access_time_ps = round(
        (spec.t_base_ps + spec.t_sqrt_bits_ps * sqrt_bits) * port_timing_factor, 3
    )
    setup_time_ps = round(
        spec.setup_base_ps + spec.setup_access_frac * access_time_ps, 3
    )
    hold_time_ps = round(
        spec.hold_base_ps + spec.hold_access_frac * access_time_ps, 3
    )
    min_period_ps = 1.20 * (access_time_ps + setup_time_ps)
    max_freq_ghz = round(1000.0 / min_period_ps, 4)

    read_energy_pj = round(
        (
            spec.e_base_pj
            + spec.e_row_sqrt_pj * sqrt_depth
            + spec.e_col_pj * width
            + spec.e_array_pj * width * sqrt_depth
        )
        * port_energy_factor,
        4,
    )
    write_energy_pj = round(read_energy_pj * spec.write_energy_ratio, 4)
    leakage_uw = round(
        (total_bits * spec.leakage_per_bit_uw + spec.leakage_base_uw)
        * port_leakage_factor,
        4,
    )

    return SramMetrics(
        macro_name=name,
        pdk=pdk,
        model_kind="proxy_fakeram",
        depth=depth,
        width=width,
        ports=ports,
        addr_bits=addr_bits,
        capacity_kib=capacity_kib,
        width_um=width_um,
        height_um=height_um,
        area_um2=area_um2,
        access_time_ps=access_time_ps,
        setup_time_ps=setup_time_ps,
        hold_time_ps=hold_time_ps,
        read_energy_pj=read_energy_pj,
        write_energy_pj=write_energy_pj,
        leakage_uw=leakage_uw,
        max_freq_ghz=max_freq_ghz,
        vdd_v=spec.vdd_v,
        bitcell_area_um2=spec.bitcell_area_um2,
        array_efficiency=spec.array_efficiency,
        metal_pitch_um=spec.metal_pitch_um,
        mfg_grid_um=spec.mfg_grid_um,
        snap_w_um=spec.snap_w_um,
        snap_h_um=spec.snap_h_um,
    )


def _port_signal_lists(metrics: SramMetrics) -> tuple[
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
    list[tuple[str, str]],
]:
    """Return (bottom, top, left, right) pin lists as `(pin_name, direction)`."""
    bottom: list[tuple[str, str]] = [
        ("clk", "INPUT"),
        ("ce_in", "INPUT"),
        ("we_in", "INPUT"),
    ]
    bottom.extend((f"addr_in[{i}]", "INPUT") for i in range(metrics.addr_bits))

    top: list[tuple[str, str]] = []
    left: list[tuple[str, str]] = [
        (f"wd_in[{i}]", "INPUT") for i in range(metrics.width)
    ]
    right: list[tuple[str, str]] = [
        (f"rd_out[{i}]", "OUTPUT") for i in range(metrics.width)
    ]

    if metrics.ports == 2:
        top.extend([
            ("clk_b", "INPUT"),
            ("ce_b_in", "INPUT"),
            ("we_b_in", "INPUT"),
        ])
        top.extend((f"addr_b_in[{i}]", "INPUT") for i in range(metrics.addr_bits))
        left.extend((f"wd_b_in[{i}]", "INPUT") for i in range(metrics.width))
        right.extend((f"rd_b_out[{i}]", "OUTPUT") for i in range(metrics.width))

    return bottom, top, left, right


def _distribute_coords(
    count: int,
    span: float,
    margin: float,
    min_step: float,
    grid: float,
    decimals: int,
) -> list[float]:
    """Evenly distribute `count` pin centers along `[margin, span - margin]`."""
    if count <= 0:
        return []
    usable = max(0.0, span - 2.0 * margin)
    if count == 1:
        return [_snap_grid(0.5 * span, grid, decimals)]
    step = max(min_step, usable / (count - 1))
    total = step * (count - 1)
    start = max(margin, 0.5 * (span - total))
    return [_snap_grid(start + i * step, grid, decimals) for i in range(count)]


def _format_lef_pin(
    pin_name: str,
    direction: str,
    use: str,
    layer: str,
    rect: tuple[float, float, float, float],
    decimals: int,
    shape: str | None = None,
) -> list[str]:
    """Format a single LEF PIN block."""
    fmt = f"{{:.{decimals}f}}"
    x0, y0, x1, y1 = (fmt.format(v) for v in rect)
    lines = [
        f"  PIN {pin_name}",
        f"    DIRECTION {direction} ;",
        f"    USE {use} ;",
    ]
    if shape is not None:
        lines.append(f"    SHAPE {shape} ;")
    lines.extend([
        "    PORT",
        f"      LAYER {layer} ;",
        f"        RECT {x0} {y0} {x1} {y1} ;",
        "    END",
        f"  END {pin_name}",
    ])
    return lines


def generate_lef(metrics: SramMetrics) -> str:
    """Generate an OpenROAD-compatible LEF 5.8 macro definition."""
    spec = PDKS[metrics.pdk]
    dec = spec.grid_decimals
    fmt = f"{{:.{dec}f}}"
    w_um = metrics.width_um
    h_um = metrics.height_um
    grid = spec.mfg_grid_um
    half_pw = _snap_grid(0.5 * spec.pin_width_um, grid, dec)
    half_pw = max(grid, half_pw)
    pin_len = _snap_grid(min(spec.pin_length_um, 0.25 * min(w_um, h_um)), grid, dec)
    pin_len = max(2.0 * grid, pin_len)

    lines = [
        f"# Generated by tools/neon_sram_macro.py (model_kind: {metrics.model_kind}, pdk: {metrics.pdk})",
        "VERSION 5.8 ;",
        'BUSBITCHARS "[]" ;',
        'DIVIDERCHAR "/" ;',
        "UNITS",
        "  DATABASE MICRONS 1000 ;",
        "END UNITS",
        "",
        f"MACRO {metrics.macro_name}",
        "  CLASS BLOCK ;",
        f"  FOREIGN {metrics.macro_name} 0.000 0.000 ;",
        "  ORIGIN 0.000 0.000 ;",
        f"  SIZE {fmt.format(w_um)} BY {fmt.format(h_um)} ;",
        "  SYMMETRY X Y R90 ;",
    ]

    bottom, top, left, right = _port_signal_lists(metrics)

    margin_x = _snap_grid(2.0 * spec.pin_pitch_x_um, grid, dec)
    margin_y = _snap_grid(2.0 * spec.pin_pitch_y_um, grid, dec)

    for (name, direction), cx in zip(
        bottom,
        _distribute_coords(len(bottom), w_um, margin_x, spec.pin_pitch_x_um, grid, dec),
    ):
        rect = (
            _snap_grid(cx - half_pw, grid, dec),
            0.0,
            _snap_grid(cx + half_pw, grid, dec),
            pin_len,
        )
        lines.extend(
            _format_lef_pin(name, direction, "SIGNAL", spec.ver_pin_layer, rect, dec)
        )

    for (name, direction), cx in zip(
        top,
        _distribute_coords(len(top), w_um, margin_x, spec.pin_pitch_x_um, grid, dec),
    ):
        rect = (
            _snap_grid(cx - half_pw, grid, dec),
            _snap_grid(h_um - pin_len, grid, dec),
            _snap_grid(cx + half_pw, grid, dec),
            h_um,
        )
        lines.extend(
            _format_lef_pin(name, direction, "SIGNAL", spec.ver_pin_layer, rect, dec)
        )

    for (name, direction), cy in zip(
        left,
        _distribute_coords(len(left), h_um, margin_y, spec.pin_pitch_y_um, grid, dec),
    ):
        rect = (
            0.0,
            _snap_grid(cy - half_pw, grid, dec),
            pin_len,
            _snap_grid(cy + half_pw, grid, dec),
        )
        lines.extend(
            _format_lef_pin(name, direction, "SIGNAL", spec.hor_pin_layer, rect, dec)
        )

    for (name, direction), cy in zip(
        right,
        _distribute_coords(len(right), h_um, margin_y, spec.pin_pitch_y_um, grid, dec),
    ):
        rect = (
            _snap_grid(w_um - pin_len, grid, dec),
            _snap_grid(cy - half_pw, grid, dec),
            w_um,
            _snap_grid(cy + half_pw, grid, dec),
        )
        lines.extend(
            _format_lef_pin(name, direction, "SIGNAL", spec.hor_pin_layer, rect, dec)
        )

    # Power and ground stripes on top macro PG layer.
    pg_half_h = _snap_grid(max(spec.pin_width_um, min(0.03 * h_um, 1.0)), grid, dec)
    vdd_cy = _snap_grid(0.30 * h_um, grid, dec)
    vss_cy = _snap_grid(0.70 * h_um, grid, dec)
    vdd_rect = (
        0.0,
        _snap_grid(vdd_cy - pg_half_h, grid, dec),
        w_um,
        _snap_grid(vdd_cy + pg_half_h, grid, dec),
    )
    vss_rect = (
        0.0,
        _snap_grid(vss_cy - pg_half_h, grid, dec),
        w_um,
        _snap_grid(vss_cy + pg_half_h, grid, dec),
    )
    lines.extend(
        _format_lef_pin("VDD", "INOUT", "POWER", spec.pg_layer, vdd_rect, dec, shape="ABUTMENT")
    )
    lines.extend(
        _format_lef_pin("VSS", "INOUT", "GROUND", spec.pg_layer, vss_rect, dec, shape="ABUTMENT")
    )

    # Metal routing blockages (OBS).
    lines.append("  OBS")
    low_inset = _snap_grid(max(grid, spec.metal_pitch_um), grid, dec)
    if w_um > 2.0 * low_inset and h_um > 2.0 * low_inset:
        lx0, ly0 = fmt.format(low_inset), fmt.format(low_inset)
        lx1 = fmt.format(_snap_grid(w_um - low_inset, grid, dec))
        ly1 = fmt.format(_snap_grid(h_um - low_inset, grid, dec))
        for layer in spec.obs_low_layers:
            lines.append(f"    LAYER {layer} ;")
            lines.append(f"      RECT {lx0} {ly0} {lx1} {ly1} ;")

    pin_clear = _snap_grid(pin_len + 2.0 * spec.metal_pitch_um, grid, dec)
    if w_um > 2.0 * pin_clear and h_um > 2.0 * pin_clear:
        px0, py0 = fmt.format(pin_clear), fmt.format(pin_clear)
        px1 = fmt.format(_snap_grid(w_um - pin_clear, grid, dec))
        py1 = fmt.format(_snap_grid(h_um - pin_clear, grid, dec))
        for layer in (spec.hor_pin_layer, spec.ver_pin_layer):
            lines.append(f"    LAYER {layer} ;")
            lines.append(f"      RECT {px0} {py0} {px1} {py1} ;")
    lines.append("  END")

    lines.extend([
        f"END {metrics.macro_name}",
        "END LIBRARY",
        "",
    ])
    return "\n".join(lines)


def _fmt_lut_3x3(vals: tuple[tuple[float, float, float], ...], indent: str) -> list[str]:
    """Format a 3x3 NLDM Liberty lookup table."""
    rows = [", ".join(f"{v:.4f}" for v in row) for row in vals]
    return [
        f'{indent}values("{rows[0]}", \\',
        f'{indent}       "{rows[1]}", \\',
        f'{indent}       "{rows[2]}");',
    ]


def _setup_hold_pin_timing(
    clk_pin: str,
    setup_val: float,
    hold_val: float,
    indent: str,
) -> list[str]:
    """Emit setup_rising and hold_rising timing blocks relative to `clk_pin`."""
    s_grid = ((setup_val, setup_val, setup_val),) * 3
    h_grid = ((hold_val, hold_val, hold_val),) * 3
    lines = [
        f"{indent}timing() {{",
        f"{indent}  timing_type : setup_rising;",
        f'{indent}  related_pin : "{clk_pin}";',
        f"{indent}  rise_constraint(CONSTRAINT_TABLE) {{",
        *_fmt_lut_3x3(s_grid, f"{indent}    "),
        f"{indent}  }}",
        f"{indent}  fall_constraint(CONSTRAINT_TABLE) {{",
        *_fmt_lut_3x3(s_grid, f"{indent}    "),
        f"{indent}  }}",
        f"{indent}}}",
        f"{indent}timing() {{",
        f"{indent}  timing_type : hold_rising;",
        f'{indent}  related_pin : "{clk_pin}";',
        f"{indent}  rise_constraint(CONSTRAINT_TABLE) {{",
        *_fmt_lut_3x3(h_grid, f"{indent}    "),
        f"{indent}  }}",
        f"{indent}  fall_constraint(CONSTRAINT_TABLE) {{",
        *_fmt_lut_3x3(h_grid, f"{indent}    "),
        f"{indent}  }}",
        f"{indent}}}",
    ]
    return lines


def _emit_port_lib_pins(
    metrics: SramMetrics,
    suffix: str,
    clk_name: str,
    ce_name: str,
    we_name: str,
    addr_name: str,
    wd_name: str,
    rd_name: str,
) -> list[str]:
    """Emit Liberty pin/bus definitions for one SRAM port."""
    spec = PDKS[metrics.pdk]
    t_scale = spec.lib_time_scale_from_ps
    c_scale = spec.lib_cap_scale_from_ff
    e_scale = spec.lib_energy_scale_from_pj

    pin_cap = spec.pin_cap_ff * c_scale
    max_cap = spec.max_cap_ff * c_scale
    min_cap = spec.min_cap_ff * c_scale
    max_slew = spec.default_slew_ps * t_scale

    setup_val = metrics.setup_time_ps * t_scale
    hold_val = metrics.hold_time_ps * t_scale
    t_acc = metrics.access_time_ps * t_scale
    t_min_pw = 0.5 * (1000.0 / metrics.max_freq_ghz) * t_scale
    t_min_per = (1000.0 / metrics.max_freq_ghz) * t_scale

    # Delay scales slightly with input slew and output load across 3x3 LUT.
    slew_ratios = (0.0, 0.03, 0.08)
    load_ratios = (0.0, 0.06, 0.16)
    delay_lut = tuple(
        tuple(t_acc * (1.0 + sr + lr) for lr in load_ratios)
        for sr in slew_ratios
    )
    trans_base = max(0.08 * t_acc, 5.0 * t_scale)
    trans_lut = tuple(
        tuple(trans_base * (1.0 + 0.25 * i + 0.60 * j) for j in range(3))
        for i in range(3)
    )

    read_e = metrics.read_energy_pj * e_scale
    write_e = metrics.write_energy_pj * e_scale
    idle_e = 0.05 * read_e

    addr_hi = metrics.addr_bits - 1
    data_hi = metrics.width - 1

    lines = [
        f"    pin ({clk_name}) {{",
        "      clock : true;",
        "      direction : input;",
        f"      capacitance : {pin_cap:.6f};",
        f"      max_transition : {max_slew:.4f};",
        "      internal_power() {",
        f'        when : "{ce_name} & !{we_name}";',
        "        rise_power(scalar) {",
        f'          values("{read_e:.6f}");',
        "        }",
        "        fall_power(scalar) {",
        f'          values("{read_e:.6f}");',
        "        }",
        "      }",
        "      internal_power() {",
        f'        when : "{ce_name} & {we_name}";',
        "        rise_power(scalar) {",
        f'          values("{write_e:.6f}");',
        "        }",
        "        fall_power(scalar) {",
        f'          values("{write_e:.6f}");',
        "        }",
        "      }",
        "      internal_power() {",
        f'        when : "!{ce_name}";',
        "        rise_power(scalar) {",
        f'          values("{idle_e:.6f}");',
        "        }",
        "        fall_power(scalar) {",
        f'          values("{idle_e:.6f}");',
        "        }",
        "      }",
        "      timing() {",
        '        timing_type : "min_pulse_width";',
        f'        related_pin : "{clk_name}";',
        "        rise_constraint(scalar) {",
        f'          values("{t_min_pw:.4f}");',
        "        }",
        "        fall_constraint(scalar) {",
        f'          values("{t_min_pw:.4f}");',
        "        }",
        "      }",
        "      timing() {",
        '        timing_type : "minimum_period";',
        f'        related_pin : "{clk_name}";',
        "        rise_constraint(scalar) {",
        f'          values("{t_min_per:.4f}");',
        "        }",
        "        fall_constraint(scalar) {",
        f'          values("{t_min_per:.4f}");',
        "        }",
        "      }",
        "    }",
    ]

    for ctrl_pin in (ce_name, we_name):
        lines.extend([
            f"    pin ({ctrl_pin}) {{",
            "      direction : input;",
            f"      capacitance : {pin_cap:.6f};",
            f"      max_transition : {max_slew:.4f};",
            *_setup_hold_pin_timing(clk_name, setup_val, hold_val, "      "),
            "    }",
        ])

    lines.extend([
        f"    bus ({addr_name}) {{",
        f"      bus_type : addr_bus{suffix};",
        "      direction : input;",
        f"      capacitance : {pin_cap:.6f};",
        f"      max_transition : {max_slew:.4f};",
        f"      pin ({addr_name}[{addr_hi}:0]) {{",
        *_setup_hold_pin_timing(clk_name, setup_val, hold_val, "        "),
        "      }",
        "    }",
        f"    bus ({wd_name}) {{",
        f"      bus_type : data_bus{suffix};",
        "      direction : input;",
        f"      capacitance : {pin_cap:.6f};",
        f"      max_transition : {max_slew:.4f};",
        "      memory_write() {",
        f"        address : {addr_name};",
        f"        clocked_on : {clk_name};",
        "      }",
        f"      pin ({wd_name}[{data_hi}:0]) {{",
        *_setup_hold_pin_timing(clk_name, setup_val, hold_val, "        "),
        "      }",
        "    }",
        f"    bus ({rd_name}) {{",
        f"      bus_type : data_bus{suffix};",
        "      direction : output;",
        f"      max_capacitance : {max_cap:.6f};",
        f"      min_capacitance : {min_cap:.6f};",
        "      memory_read() {",
        f"        address : {addr_name};",
        "      }",
        f"      pin ({rd_name}[{data_hi}:0]) {{",
        "        timing() {",
        "          timing_sense : non_unate;",
        f'          related_pin : "{clk_name}";',
        "          timing_type : rising_edge;",
        "          cell_rise(CELL_TABLE) {",
        *_fmt_lut_3x3(delay_lut, "            "),
        "          }",
        "          cell_fall(CELL_TABLE) {",
        *_fmt_lut_3x3(delay_lut, "            "),
        "          }",
        "          rise_transition(CELL_TABLE) {",
        *_fmt_lut_3x3(trans_lut, "            "),
        "          }",
        "          fall_transition(CELL_TABLE) {",
        *_fmt_lut_3x3(trans_lut, "            "),
        "          }",
        "        }",
        "      }",
        "    }",
    ])
    return lines


def generate_lib(metrics: SramMetrics) -> str:
    """Generate an OpenROAD / OpenSTA-compatible Liberty NLDM (.lib) model."""
    spec = PDKS[metrics.pdk]
    t_scale = spec.lib_time_scale_from_ps
    c_scale = spec.lib_cap_scale_from_ff
    leakage_val = metrics.leakage_uw * spec.lib_leakage_scale_from_uw

    slew_idx = ", ".join(f"{v * t_scale:.5g}" for v in spec.lib_slew_indices_ps)
    load_idx = ", ".join(f"{v * c_scale:.5g}" for v in spec.lib_load_indices_ff)
    max_slew = spec.default_slew_ps * t_scale
    pin_cap = spec.pin_cap_ff * c_scale

    addr_hi = metrics.addr_bits - 1
    data_hi = metrics.width - 1

    lines = [
        f"/* Generated by tools/neon_sram_macro.py (model_kind: {metrics.model_kind}, pdk: {metrics.pdk}) */",
        f"library ({metrics.macro_name}_lib) {{",
        "  technology (cmos);",
        "  delay_model : table_lookup;",
        f'  time_unit : "{spec.lib_time_unit}";',
        '  voltage_unit : "1V";',
        '  current_unit : "1mA";',
        '  pulling_resistance_unit : "1kohm";',
        f"  capacitive_load_unit ({spec.lib_cap_unit[0]}, {spec.lib_cap_unit[1]});",
        f'  leakage_power_unit : "{spec.lib_leakage_unit}";',
        f"  nom_process : 1.0;",
        f"  nom_temperature : 25.0;",
        f"  nom_voltage : {spec.vdd_v};",
        "  operating_conditions(TYP) {",
        "    process : 1.0;",
        "    temperature : 25.0;",
        f"    voltage : {spec.vdd_v};",
        "  }",
        "  default_operating_conditions : TYP;",
        "  input_threshold_pct_fall : 50.0;",
        "  output_threshold_pct_fall : 50.0;",
        "  input_threshold_pct_rise : 50.0;",
        "  output_threshold_pct_rise : 50.0;",
        "  slew_lower_threshold_pct_fall : 10.0;",
        "  slew_upper_threshold_pct_fall : 90.0;",
        "  slew_lower_threshold_pct_rise : 10.0;",
        "  slew_upper_threshold_pct_rise : 90.0;",
        f"  default_cell_leakage_power : {leakage_val:.6f};",
        "  default_fanout_load : 1.0;",
        f"  default_max_transition : {max_slew:.4f};",
        f"  default_input_pin_cap : {pin_cap:.6f};",
        "  default_output_pin_cap : 0.0;",
        f"  voltage_map (VDD, {spec.vdd_v});",
        "  voltage_map (VSS, 0.0);",
        "",
        "  lu_table_template(CELL_TABLE) {",
        "    variable_1 : input_net_transition;",
        "    variable_2 : total_output_net_capacitance;",
        f'    index_1("{slew_idx}");',
        f'    index_2("{load_idx}");',
        "  }",
        "  lu_table_template(CONSTRAINT_TABLE) {",
        "    variable_1 : related_pin_transition;",
        "    variable_2 : constrained_pin_transition;",
        f'    index_1("{slew_idx}");',
        f'    index_2("{slew_idx}");',
        "  }",
        "",
        "  type (addr_bus) {",
        "    base_type : array;",
        "    data_type : bit;",
        f"    bit_width : {metrics.addr_bits};",
        f"    bit_from : {addr_hi};",
        "    bit_to : 0;",
        "    downto : true;",
        "  }",
        "  type (data_bus) {",
        "    base_type : array;",
        "    data_type : bit;",
        f"    bit_width : {metrics.width};",
        f"    bit_from : {data_hi};",
        "    bit_to : 0;",
        "    downto : true;",
        "  }",
        "",
        f"  cell ({metrics.macro_name}) {{",
        f"    area : {metrics.area_um2:.6f};",
        "    dont_use : true;",
        "    dont_touch : true;",
        "    interface_timing : true;",
        "    memory() {",
        "      type : ram;",
        f"      address_width : {metrics.addr_bits};",
        f"      word_width : {metrics.width};",
        "    }",
        "    pg_pin(VDD) {",
        "      voltage_name : VDD;",
        "      pg_type : primary_power;",
        "    }",
        "    pg_pin(VSS) {",
        "      voltage_name : VSS;",
        "      pg_type : primary_ground;",
        "    }",
        f"    cell_leakage_power : {leakage_val:.6f};",
        "    leakage_power() {",
        f"      value : {leakage_val:.6f};",
        "    }",
    ]

    lines.extend(
        _emit_port_lib_pins(
            metrics,
            suffix="",
            clk_name="clk",
            ce_name="ce_in",
            we_name="we_in",
            addr_name="addr_in",
            wd_name="wd_in",
            rd_name="rd_out",
        )
    )
    if metrics.ports == 2:
        lines.extend(
            _emit_port_lib_pins(
                metrics,
                suffix="",
                clk_name="clk_b",
                ce_name="ce_b_in",
                we_name="we_b_in",
                addr_name="addr_b_in",
                wd_name="wd_b_in",
                rd_name="rd_b_out",
            )
        )

    lines.extend(["  }", "}", ""])
    return "\n".join(lines)


def generate_sv(metrics: SramMetrics) -> str:
    """Generate a synthesizable SystemVerilog blackbox/simulation stub."""
    port_decls = [
        "    input  logic              clk,",
        "    input  logic              ce_in,",
        "    input  logic              we_in,",
        "    input  logic [ADDR_W-1:0] addr_in,",
        "    input  logic [WIDTH-1:0]  wd_in,",
        "    output logic [WIDTH-1:0]  rd_out",
    ]
    if metrics.ports == 2:
        port_decls[-1] += ","
        port_decls.extend([
            "    input  logic              clk_b,",
            "    input  logic              ce_b_in,",
            "    input  logic              we_b_in,",
            "    input  logic [ADDR_W-1:0] addr_b_in,",
            "    input  logic [WIDTH-1:0]  wd_b_in,",
            "    output logic [WIDTH-1:0]  rd_b_out",
        ])

    always_kw = "always_ff" if metrics.ports == 1 else "always"
    lines = [
        f"// Generated by tools/neon_sram_macro.py (model_kind: {metrics.model_kind}, pdk: {metrics.pdk})",
        "`timescale 1ns/1ps",
        "`default_nettype none",
        "",
        f"module {metrics.macro_name} #(",
        f"    parameter int DEPTH  = {metrics.depth},",
        f"    parameter int WIDTH  = {metrics.width},",
        f"    parameter int ADDR_W = {metrics.addr_bits}",
        ") (",
        *port_decls,
        ");",
        "    logic [WIDTH-1:0] mem [0:DEPTH-1];",
        "",
        f"    {always_kw} @(posedge clk) begin",
        "        if (ce_in) begin",
        "            if (we_in) begin",
        "                mem[addr_in] <= wd_in;",
        "            end else begin",
        "                rd_out <= mem[addr_in];",
        "            end",
        "        end",
        "    end",
    ]

    if metrics.ports == 2:
        lines.extend([
            "",
            "    always @(posedge clk_b) begin",
            "        if (ce_b_in) begin",
            "            if (we_b_in) begin",
            "                mem[addr_b_in] <= wd_b_in;",
            "            end else begin",
            "                rd_b_out <= mem[addr_b_in];",
            "            end",
            "        end",
            "    end",
        ])

    lines.extend([
        "endmodule",
        "`default_nettype wire",
        "",
    ])
    return "\n".join(lines)


def generate_macro(
    name: str,
    depth: int,
    width: int,
    pdk: str,
    ports: int = 1,
    out_dir: str | Path = ".",
) -> dict[str, Any]:
    """Compute metrics and emit `.lef`, `.lib`, and `.sv` into `out_dir`."""
    metrics = compute_metrics(name=name, depth=depth, width=width, pdk=pdk, ports=ports)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    lef_path = dest / f"{name}.lef"
    lib_path = dest / f"{name}.lib"
    sv_path = dest / f"{name}.sv"

    lef_path.write_text(generate_lef(metrics), encoding="utf-8")
    lib_path.write_text(generate_lib(metrics), encoding="utf-8")
    sv_path.write_text(generate_sv(metrics), encoding="utf-8")

    summary = metrics.to_summary_dict()
    summary["files"] = {
        "lef": str(lef_path),
        "lib": str(lib_path),
        "sv": str(sv_path),
    }
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Generate proxy OpenROAD/LibreLane SRAM macro (.lef/.lib/.sv) and summary JSON."
    )
    parser.add_argument("--name", required=True, help="Macro/module name.")
    parser.add_argument("--depth", required=True, type=int, help="Number of SRAM words.")
    parser.add_argument("--width", required=True, type=int, help="Word width in bits.")
    parser.add_argument(
        "--pdk",
        required=True,
        choices=sorted(PDKS),
        help="Target proxy PDK (asap7 or sky130).",
    )
    parser.add_argument(
        "--ports",
        type=int,
        choices=(1, 2),
        default=1,
        help="Number of synchronous RW ports (1 or 2; default: 1).",
    )
    parser.add_argument(
        "--out-dir",
        default=".",
        help="Output directory for .lef, .lib, and .sv files (default: .).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Optional path to write JSON summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = generate_macro(
            name=args.name,
            depth=args.depth,
            width=args.width,
            pdk=args.pdk,
            ports=args.ports,
            out_dir=args.out_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))

    payload = json.dumps(summary, indent=2)
    if args.json_path is not None:
        json_dest = Path(args.json_path)
        json_dest.parent.mkdir(parents=True, exist_ok=True)
        json_dest.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
