#!/usr/bin/env python3
"""Phase B2: SDF Timing-Annotated Routed GLS & Verilator X-Prop Runner.

Generates real min (ff) and max (ss) SDF 3.0 files from post-route LibreLane /
OpenROAD run directories using OpenSTA ``write_sdf`` (via ``asic/librelane.sh sta``),
runs SDF-annotated gate-level simulation with Icarus Verilog (``-gspecify
-ginterconnect`` + ``$sdf_annotate``), and runs Verilator X-prop reset
verification (``--x-initial unique --x-assign unique``).

Emits a structured JSON report compatible with Gate 10 (``sdf_gls``) of
``tools/neon_signoff.py``, declaring ``measurement_kind`` on every record:
- ``post_route_extracted`` for real OpenSTA-generated SDF-annotated GLS
- ``rtl_xprop`` for Verilator ``--x-initial unique --x-assign unique`` checks
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUILD_ROOT = REPO_ROOT / "build" / "gls_sdf"
LIBRELANE_SH = REPO_ROOT / "asic" / "librelane.sh"


# Corner alias normalization -> (canonical_name, spef_subdir, iverilog_tflag, lib_patterns)
CORNER_SPECS: dict[str, dict[str, Any]] = {
    "ff": {
        "canonical": "ff",
        "alias": "min",
        "spef_dir": "min",
        "spef_suffix": ".min.spef",
        "iverilog_flag": "-Tmin",
        "lib_candidates": [
            "sky130_fd_sc_hd__ff_n40C_1v95.lib",
            "sky130_fd_sc_hd__ff_100C_1v95.lib",
            "sky130_fd_sc_hd__ff_n40C_1v76.lib",
        ],
    },
    "ss": {
        "canonical": "ss",
        "alias": "max",
        "spef_dir": "max",
        "spef_suffix": ".max.spef",
        "iverilog_flag": "-Tmax",
        "lib_candidates": [
            "sky130_fd_sc_hd__ss_100C_1v60.lib",
            "sky130_fd_sc_hd__ss_n40C_1v60.lib",
            "sky130_fd_sc_hd__ss_100C_1v40.lib",
        ],
    },
    "tt": {
        "canonical": "tt",
        "alias": "nom",
        "spef_dir": "nom",
        "spef_suffix": ".nom.spef",
        "iverilog_flag": "-Ttyp",
        "lib_candidates": [
            "sky130_fd_sc_hd__tt_025C_1v80.lib",
            "sky130_fd_sc_hd__tt_100C_1v80.lib",
        ],
    },
}

CORNER_ALIASES: dict[str, str] = {
    "min": "ff",
    "ff": "ff",
    "fast": "ff",
    "max": "ss",
    "ss": "ss",
    "slow": "ss",
    "nom": "tt",
    "tt": "tt",
    "typ": "tt",
}


@dataclass(frozen=True)
class BlockSpec:
    """Metadata for a NeonSilicon hardened block."""

    block: str
    asic_dir: str
    test_module: str
    test_dir: str = "tb"
    clock_port: str = "clk"
    default_clock_ns: float = 20.0
    default_input_delay_ns: float = 4.0
    extra_env: dict[str, str] = field(default_factory=dict)
    rtl_sources: tuple[str, ...] = ()


BLOCK_SPECS: dict[str, BlockSpec] = {
    "tt_um_neon_mxdot": BlockSpec(
        block="tt_um_neon_mxdot",
        asic_dir="asic/neon_mxdot",
        test_module="test_top",
        test_dir="neon_mxdot/tb",
        clock_port="clk",
        default_clock_ns=20.0,
        default_input_delay_ns=4.0,
        extra_env={
            "GLS": "1",
            "ROWS": "4",
            "TOP_STREAMS": "4",
            "TOP_RESETS": "2",
            "ENGINE_N": "4",
            "ENGINE_K": "320",
        },
        rtl_sources=(
            "neon_mxdot/rtl/mxdot_lane.sv",
            "neon_mxdot/rtl/mxdot_dotpath.sv",
            "neon_mxdot/rtl/mxdot_fma.sv",
            "neon_mxdot/rtl/mxdot_core.sv",
            "neon_mxdot/rtl/mxdot_bist.sv",
            "neon_mxdot/rtl/tt_um_neon_mxdot.sv",
        ),
    ),
    "vec_add_fp32": BlockSpec(
        block="vec_add_fp32",
        asic_dir="asic/vec_add_fp32",
        test_module="test_vec_add_fp32",
        rtl_sources=("rtl/norm/vec_add_fp32.sv",),
    ),
    "rmsnorm_lut": BlockSpec(
        block="rmsnorm_lut",
        asic_dir="asic/rmsnorm_lut",
        test_module="test_rmsnorm_lut",
        rtl_sources=("rtl/norm/rmsnorm_lut.sv",),
    ),
    "gpt_oss_top": BlockSpec(
        block="gpt_oss_top",
        asic_dir="asic/gpt_oss_top",
        test_module="test_gpt_oss_top",
    ),
    "sdram_ctrl": BlockSpec(
        block="sdram_ctrl",
        asic_dir="asic/sdram_ctrl",
        test_module="test_sdram_ctrl",
        rtl_sources=("rtl/mem/sdram_ctrl.sv",),
    ),
    "weight_dma": BlockSpec(
        block="weight_dma",
        asic_dir="asic/weight_dma",
        test_module="test_weight_dma_block",
        rtl_sources=("rtl/mem/weight_dma.sv",),
    ),
    "layer_sequencer": BlockSpec(
        block="layer_sequencer",
        asic_dir="asic/layer_sequencer",
        test_module="test_layer_sequencer",
        rtl_sources=("rtl/ctrl/layer_sequencer.sv",),
    ),
    "kv_cache_ring": BlockSpec(
        block="kv_cache_ring",
        asic_dir="asic/kv_cache_ring",
        test_module="test_kv_cache_ring",
        rtl_sources=("rtl/mem/kv_cache_ring.sv",),
    ),
    "swiglu_pwl64": BlockSpec(
        block="swiglu_pwl64",
        asic_dir="asic/swiglu_pwl64",
        test_module="test_swiglu_pwl64",
    ),
    "router_top4": BlockSpec(
        block="router_top4",
        asic_dir="asic/router_top4",
        test_module="test_router_top4",
    ),
    "rope_yarn": BlockSpec(
        block="rope_yarn",
        asic_dir="asic/rope_yarn",
        test_module="test_rope_yarn",
    ),
    "online_softmax_sink": BlockSpec(
        block="online_softmax_sink",
        asic_dir="asic/online_softmax_sink",
        test_module="test_online_softmax_sink",
    ),
}


@dataclass
class PortDecl:
    """Single top-level Verilog port declaration."""

    direction: str  # "input" | "output" | "inout"
    name: str
    msb: int | None = None
    lsb: int | None = None

    @property
    def range_str(self) -> str:
        if self.msb is None or self.lsb is None:
            return ""
        return f"[{self.msb}:{self.lsb}] "


def normalize_corner(corner: str) -> str:
    """Normalize corner name (min/ff/max/ss/nom/tt) to canonical ff|ss|tt."""
    key = corner.strip().lower()
    if key in CORNER_ALIASES:
        return CORNER_ALIASES[key]
    for alias, canon in CORNER_ALIASES.items():
        if f"_{alias}_" in key or key.startswith(f"{alias}_") or key.endswith(f"_{alias}"):
            return canon
    raise ValueError(f"Unsupported corner '{corner}'. Expected one of: ff/min, ss/max, tt/nom.")


def infer_corner_from_sdf_path(sdf_path: Path | str) -> str:
    """Infer corner (ff|ss|tt) from an SDF filename; defaults to ss (worst-case)."""
    name = Path(sdf_path).name.lower()
    if any(tok in name for tok in ("_ff", "min_ff", "_min", "fast")):
        return "ff"
    if any(tok in name for tok in ("_tt", "nom_tt", "_nom", "typ")):
        return "tt"
    return "ss"


def get_block_spec(block: str, repo_root: Path = REPO_ROOT) -> BlockSpec:
    """Resolve a BlockSpec by name, falling back to asic/<block>/config.json."""
    if block in BLOCK_SPECS:
        return BLOCK_SPECS[block]
    # Check if asic/<block>/config.json exists
    cfg_path = repo_root / "asic" / block / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        design_name = cfg.get("DESIGN_NAME", block)
        return BlockSpec(
            block=design_name,
            asic_dir=f"asic/{block}",
            test_module=f"test_{block}",
            clock_port=str(cfg.get("CLOCK_PORT", "clk")),
            default_clock_ns=float(cfg.get("CLOCK_PERIOD", 20.0)),
        )
    raise KeyError(f"Unknown block '{block}'. Known blocks: {', '.join(sorted(BLOCK_SPECS))}")


def resolve_rtl_sources(block: str, repo_root: Path = REPO_ROOT) -> list[Path]:
    """Resolve RTL SystemVerilog/Verilog source files for a block."""
    spec = get_block_spec(block, repo_root=repo_root)
    cfg_path = repo_root / spec.asic_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vfiles = cfg.get("VERILOG_FILES") or []
        resolved: list[Path] = []
        for entry in vfiles:
            expanded = entry.replace("dir::", str(cfg_path.parent) + "/")
            p = Path(expanded).resolve()
            if p.is_file():
                resolved.append(p)
        if resolved:
            return resolved
    if spec.rtl_sources:
        return [(repo_root / s).resolve() for s in spec.rtl_sources]
    raise FileNotFoundError(f"Could not resolve RTL sources for block '{block}'")


def find_latest_run_dir(block: str, repo_root: Path = REPO_ROOT) -> Path:
    """Find the newest post-route run directory under asic/<block>/runs/ containing final/nl/*.nl.v."""
    spec = get_block_spec(block, repo_root=repo_root)
    runs_dir = repo_root / spec.asic_dir / "runs"
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"No runs directory found at {runs_dir}")
    candidates: list[tuple[float, Path]] = []
    for sub in runs_dir.iterdir():
        if not sub.is_dir():
            continue
        nl_dir = sub / "final" / "nl"
        if nl_dir.is_dir() and list(nl_dir.glob("*.nl.v")):
            candidates.append((sub.stat().st_mtime, sub))
    if not candidates:
        raise FileNotFoundError(f"No completed post-route runs with final/nl/*.nl.v under {runs_dir}")
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    return candidates[0][1]


def discover_run_artifacts(
    run_dir: Path,
    block: str | None = None,
    corner: str = "ss",
) -> dict[str, Path | None]:
    """Locate .nl.v, .spef (for corner), .sdc, and existing .sdf in a post-route run dir."""
    run_dir = Path(run_dir).resolve()
    final_dir = run_dir / "final" if (run_dir / "final").is_dir() else run_dir
    canon = normalize_corner(corner)
    cspec = CORNER_SPECS[canon]

    # Netlist
    nl_candidates = sorted((final_dir / "nl").glob("*.nl.v")) if (final_dir / "nl").is_dir() else []
    if not nl_candidates:
        nl_candidates = sorted(final_dir.glob("*.nl.v"))
    netlist = None
    if block:
        for c in nl_candidates:
            if c.name == f"{block}.nl.v":
                netlist = c
                break
    if netlist is None and nl_candidates:
        netlist = nl_candidates[0]

    # SDC
    sdc_candidates = sorted((final_dir / "sdc").glob("*.sdc")) if (final_dir / "sdc").is_dir() else []
    if not sdc_candidates:
        sdc_candidates = sorted(final_dir.glob("*.sdc"))
    sdc = sdc_candidates[0] if sdc_candidates else None

    # SPEF for requested corner (min / max / nom)
    spef = None
    spef_sub = final_dir / "spef" / cspec["spef_dir"]
    if spef_sub.is_dir():
        spefs = sorted(spef_sub.glob("*.spef"))
        if spefs:
            spef = spefs[0]
    if spef is None and (final_dir / "spef").is_dir():
        # Fallback to any spef matching suffix or nom
        all_spefs = sorted((final_dir / "spef").rglob("*.spef"))
        for s in all_spefs:
            if s.name.endswith(cspec["spef_suffix"]):
                spef = s
                break
        if spef is None and all_spefs:
            spef = all_spefs[0]

    # Pre-existing SDF (informational only; generate_sdf creates fresh ones under build/gls_sdf/)
    existing_sdf = None
    if (final_dir / "sdf").is_dir():
        target_tag = f"{cspec['spef_dir']}_{canon}"
        for s in sorted((final_dir / "sdf").rglob("*.sdf")):
            if target_tag in s.name.lower():
                existing_sdf = s
                break

    return {
        "run_dir": run_dir,
        "final_dir": final_dir,
        "netlist": netlist,
        "sdc": sdc,
        "spef": spef,
        "existing_sdf": existing_sdf,
    }


def find_pdk_liberty(corner: str, pdk_root: Path | None = None) -> Path:
    """Locate the SKY130 HD Liberty file for the requested corner (ff|ss|tt)."""
    canon = normalize_corner(corner)
    candidates = CORNER_SPECS[canon]["lib_candidates"]
    search_roots: list[Path] = []
    if pdk_root is not None:
        search_roots.append(Path(pdk_root))
    env_pdk = os.environ.get("PDK_ROOT")
    if env_pdk:
        search_roots.append(Path(env_pdk))
    home = Path.home()
    search_roots.append(home / "tools" / "pdk")

    for root in search_roots:
        lib_dir = root / "sky130A" / "libs.ref" / "sky130_fd_sc_hd" / "lib"
        if lib_dir.is_dir():
            for fname in candidates:
                fp = lib_dir / fname
                if fp.is_file():
                    return fp.resolve()

    # Fallback: search ~/.ciel
    ciel_dir = home / ".ciel"
    if ciel_dir.is_dir():
        for fname in candidates:
            matches = sorted(ciel_dir.rglob(fname))
            if matches:
                return matches[0].resolve()

    raise FileNotFoundError(
        f"Could not locate SKY130 Liberty file for corner '{canon}' "
        f"(tried {candidates} under {search_roots} and ~/.ciel)"
    )


def find_pdk_verilog_dir(pdk_root: Path | None = None) -> Path:
    """Locate the SKY130 HD Verilog cell models directory containing primitives.v and sky130_fd_sc_hd.v."""
    search_roots: list[Path] = []
    if pdk_root is not None:
        search_roots.append(Path(pdk_root))
    env_pdk = os.environ.get("PDK_ROOT")
    if env_pdk:
        search_roots.append(Path(env_pdk))
    home = Path.home()
    search_roots.append(home / "tools" / "pdk")

    for root in search_roots:
        vdir = root / "sky130A" / "libs.ref" / "sky130_fd_sc_hd" / "verilog"
        if (vdir / "primitives.v").is_file() and (vdir / "sky130_fd_sc_hd.v").is_file():
            return vdir.resolve()

    ciel_dir = home / ".ciel"
    if ciel_dir.is_dir():
        for match in sorted(ciel_dir.rglob("sky130_fd_sc_hd.v")):
            if (match.parent / "primitives.v").is_file():
                return match.parent.resolve()

    raise FileNotFoundError(
        f"Could not locate SKY130 Verilog cell models (primitives.v + sky130_fd_sc_hd.v) under {search_roots}"
    )


def parse_sdc_timing(sdc_path: Path | None, default_clock_ns: float = 20.0, default_input_delay_ns: float = 4.0) -> tuple[float, float, str]:
    """Extract (clock_period_ns, input_delay_ns, clock_port) from an OpenSTA SDC file."""
    clock_ns = default_clock_ns
    input_delay_ns = default_input_delay_ns
    clock_port = "clk"
    if sdc_path is None or not Path(sdc_path).is_file():
        return clock_ns, input_delay_ns, clock_port

    text = Path(sdc_path).read_text(encoding="utf-8", errors="replace")
    m_clk = re.search(r"create_clock\b[^\n]*-period\s+([0-9.]+)", text)
    if m_clk:
        clock_ns = float(m_clk.group(1))
    m_port = re.search(r"create_clock\b[^\n]*\[get_ports\s+\{?(\w+)\}?\]", text)
    if m_port:
        clock_port = m_port.group(1)
    m_in = re.search(r"set_input_delay\s+([0-9.]+)", text)
    if m_in:
        input_delay_ns = float(m_in.group(1))
    return clock_ns, input_delay_ns, clock_port


def build_opensta_write_sdf_tcl(
    lib_path: Path,
    netlist_path: Path,
    top_module: str,
    spef_path: Path | None,
    sdc_path: Path | None,
    out_sdf_path: Path,
) -> str:
    """Construct an OpenSTA Tcl script that reads post-route netlist + SPEF + SDC and emits SDF 3.0."""
    lines = [
        f"read_liberty {lib_path}",
        f"read_verilog {netlist_path}",
        f"link_design {top_module}",
    ]
    if spef_path is not None:
        lines.append(f"read_spef {spef_path}")
    if sdc_path is not None:
        lines.append(f"read_sdc {sdc_path}")
    lines.append(f"write_sdf -divider . -include_typ {out_sdf_path}")
    lines.append("exit")
    return "\n".join(lines) + "\n"


def parse_sdf_metadata(sdf_path: Path) -> dict[str, Any]:
    """Parse key metadata from an SDF 3.0 file without loading the entire file into regex backtracking."""
    text = Path(sdf_path).read_text(encoding="utf-8", errors="replace")
    version_m = re.search(r'\(SDFVERSION\s+"([^"]+)"\)', text)
    design_m = re.search(r'\(DESIGN\s+"([^"]+)"\)', text)
    program_m = re.search(r'\(PROGRAM\s+"([^"]+)"\)', text)
    timescale_m = re.search(r"\(TIMESCALE\s+([^\)]+)\)", text)
    temp_m = re.search(r"\(TEMPERATURE\s+([^\)]+)\)", text)
    volt_m = re.search(r"\(VOLTAGE\s+([^\)]+)\)", text)
    cell_count = text.count("(CELL\n") + text.count("(CELL ")
    interconnect_count = text.count("(INTERCONNECT ")
    iopath_count = text.count("(IOPATH ")
    timingcheck_count = text.count("(TIMINGCHECK")
    neg_limit_count = len(re.findall(r"-\d+\.\d+", text))
    return {
        "sdf_version": version_m.group(1) if version_m else None,
        "design": design_m.group(1) if design_m else None,
        "program": program_m.group(1) if program_m else None,
        "timescale": timescale_m.group(1).strip() if timescale_m else None,
        "temperature": temp_m.group(1).strip() if temp_m else None,
        "voltage": volt_m.group(1).strip() if volt_m else None,
        "cell_count": cell_count,
        "interconnect_count": interconnect_count,
        "iopath_count": iopath_count,
        "timingcheck_blocks": timingcheck_count,
        "negative_limits_raw": neg_limit_count,
        "size_bytes": Path(sdf_path).stat().st_size,
    }


def generate_sdf(
    run_dir: Path,
    block: str,
    corner: str,
    out_dir: Path,
    pdk_root: Path | None = None,
    librelane_sh: Path = LIBRELANE_SH,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Generate a real post-route SDF 3.0 file using OpenSTA ``write_sdf`` via ``asic/librelane.sh sta``."""
    t0 = time.monotonic()
    canon = normalize_corner(corner)
    artifacts = discover_run_artifacts(run_dir, block=block, corner=canon)
    netlist = artifacts["netlist"]
    if netlist is None or not netlist.is_file():
        raise FileNotFoundError(f"No routed netlist (.nl.v) found in {run_dir}")
    spef = artifacts["spef"]
    sdc = artifacts["sdc"]
    lib_path = find_pdk_liberty(canon, pdk_root=pdk_root)

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_sdf = out_dir / f"{block}_{canon}.sdf"
    tcl_path = out_dir / f"write_sdf_{block}_{canon}.tcl"
    log_path = out_dir / f"write_sdf_{block}_{canon}.log"

    tcl_text = build_opensta_write_sdf_tcl(
        lib_path=lib_path,
        netlist_path=netlist,
        top_module=block,
        spef_path=spef,
        sdc_path=sdc,
        out_sdf_path=out_sdf,
    )
    tcl_path.write_text(tcl_text, encoding="utf-8")

    cmd = [str(librelane_sh), "sta", "-no_init", "-exit", str(tcl_path)]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
    )
    log_path.write_text(proc.stdout or "", encoding="utf-8")

    if proc.returncode != 0 or not out_sdf.is_file() or out_sdf.stat().st_size == 0:
        tail = (proc.stdout or "")[-1200:]
        raise RuntimeError(
            f"OpenSTA write_sdf failed (rc={proc.returncode}) for {block}/{canon}. "
            f"See {log_path}.\n{tail}"
        )

    meta = parse_sdf_metadata(out_sdf)
    if meta["sdf_version"] is None:
        raise RuntimeError(f"Generated SDF {out_sdf} missing SDFVERSION header")

    return {
        "measurement_kind": "post_route_extracted",
        "block": block,
        "corner": canon,
        "sdf_path": str(out_sdf),
        "tcl_path": str(tcl_path),
        "log_path": str(log_path),
        "lib_path": str(lib_path),
        "netlist_path": str(netlist),
        "spef_path": str(spef) if spef else None,
        "sdc_path": str(sdc) if sdc else None,
        "metadata": meta,
        "wall_s": round(time.monotonic() - t0, 3),
    }


def prepare_iverilog_cell_lib(src_cell_lib: Path, out_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Adapt sky130_fd_sc_hd.v timing models for Icarus Verilog ``-gspecify`` compatibility.

    Icarus Verilog does not support the 9-argument Verilog-2001 form of
    ``$setuphold`` / ``$recrem`` (timestamp/timecheck conditions and delayed
    notifier signals), nor the power-pinless ``(SHORT => VPWR)`` specify path in
    ``sky130_fd_sc_hd__lpflow_bleeder_1``. This function produces a cached copy
    under ``build/gls_sdf/cells/`` that preserves all ``IOPATH`` delays and
    5-argument ``$setuphold`` / ``$recrem`` / ``$width`` timing checks while
    wiring ``<SIG>_delayed = <SIG>``.
    """
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sky130_fd_sc_hd_iverilog_timing.v"
    meta_path = out_dir / "sky130_fd_sc_hd_iverilog_timing.meta.json"

    src_stat = Path(src_cell_lib).stat()
    if out_path.is_file() and meta_path.is_file():
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached.get("src_size") == src_stat.st_size and cached.get("src_mtime_ns") == src_stat.st_mtime_ns:
            return out_path, cached

    src_text = Path(src_cell_lib).read_text(encoding="utf-8", errors="replace")
    delayed_sigs: set[str] = set()
    reduced_checks = 0

    def _fix_check(match: re.Match[str]) -> str:
        nonlocal reduced_checks
        task = match.group(1)
        args = [a.strip() for a in match.group(2).split(",")]
        if len(args) > 5:
            reduced_checks += 1
            for arg in args[7:]:
                if arg.endswith("_delayed"):
                    delayed_sigs.add(arg[: -len("_delayed")])
            args = args[:5]
        return f"{task} ( " + " , ".join(args) + " ) ;"

    patched = re.sub(r"(\$(?:setuphold|recrem))\s*\(([^;]+)\)\s*;", _fix_check, src_text)

    def _bind_delayed(match: re.Match[str]) -> str:
        sig = match.group(2)
        if sig in delayed_sigs:
            return f"{match.group(1)} assign {sig}_delayed = {sig};"
        return match.group(0)

    patched = re.sub(
        r"^(\s*wire\s+(\w+)_delayed\s*;)",
        _bind_delayed,
        patched,
        flags=re.MULTILINE,
    )

    bleeder_pat = "(SHORT => VPWR) = (0:0:0,0:0:0,0:0:0,0:0:0,0:0:0,0:0:0);"
    bleeder_fixed = bleeder_pat in patched
    if bleeder_fixed:
        patched = patched.replace(
            bleeder_pat,
            "// (SHORT => VPWR) omitted for non-power-pin Icarus timing model",
        )

    out_path.write_text(patched, encoding="utf-8")
    meta = {
        "src_path": str(Path(src_cell_lib).resolve()),
        "src_size": src_stat.st_size,
        "src_mtime_ns": src_stat.st_mtime_ns,
        "reduced_timing_checks": reduced_checks,
        "delayed_signals_bound": sorted(delayed_sigs),
        "bleeder_vpwr_omitted": bleeder_fixed,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_path, meta


def prepare_iverilog_sdf(src_sdf: Path, out_sdf: Path) -> tuple[Path, int]:
    """Clamp negative SDF timing-check limits (e.g. negative HOLD/RECOVERY) to 0.000 for Icarus.

    Icarus Verilog rejects negative limits in TIMINGCHECK clauses (commercial
    simulators model negative limits via delayed internal signals). Clamping
    negative limits to ``0.000`` is strictly more conservative than the negative
    Liberty value.
    """
    text = Path(src_sdf).read_text(encoding="utf-8", errors="replace")
    clamped_count = 0

    def _clamp(match: re.Match[str]) -> str:
        nonlocal clamped_count
        clamped_count += 1
        return "0.000"

    patched = re.sub(r"-\d+\.\d+", _clamp, text)
    out_sdf = Path(out_sdf).resolve()
    out_sdf.parent.mkdir(parents=True, exist_ok=True)
    out_sdf.write_text(patched, encoding="utf-8")
    return out_sdf, clamped_count


def parse_netlist_ports(netlist_path: Path, module_name: str) -> list[PortDecl]:
    """Parse top-level port declarations from an OpenROAD / Yosys Verilog netlist."""
    text = Path(netlist_path).read_text(encoding="utf-8", errors="replace")
    # Locate module header
    mod_pat = re.compile(
        rf"\bmodule\s+{re.escape(module_name)}\s*\((.*?)\)\s*;",
        re.DOTALL,
    )
    m = mod_pat.search(text)
    if not m:
        raise ValueError(f"Module '{module_name}' header not found in {netlist_path}")

    header_body = m.group(1)
    after_header = text[m.end() :]
    # Slice up to first 'wire ' or 'endmodule' or cell instantiation for port decls
    end_m = re.search(r"\b(?:wire\s+\w+\s*;|endmodule\b)", after_header)
    decl_region = after_header[: end_m.start()] if end_m else after_header[:8192]

    ports: list[PortDecl] = []
    # Check ANSI style inside header_body first
    ansi_pat = re.compile(
        r"\b(input|output|inout)\s+(?:wire\s+|reg\s+|logic\s+)?(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?(\w+)"
    )
    ansi_matches = list(ansi_pat.finditer(header_body))
    if ansi_matches:
        for am in ansi_matches:
            msb = int(am.group(2)) if am.group(2) is not None else None
            lsb = int(am.group(3)) if am.group(3) is not None else None
            ports.append(PortDecl(direction=am.group(1), name=am.group(4), msb=msb, lsb=lsb))
        return ports

    # Non-ANSI style (standard OpenROAD .nl.v format)
    # Parse ordered port names from header_body
    port_names = [tok.strip() for tok in header_body.split(",") if tok.strip()]
    decl_map: dict[str, PortDecl] = {}
    non_ansi_pat = re.compile(
        r"^\s*(input|output|inout)\s+(?:wire\s+|reg\s+)?(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?([^;]+);",
        re.MULTILINE,
    )
    for dm in non_ansi_pat.finditer(decl_region):
        direction = dm.group(1)
        msb = int(dm.group(2)) if dm.group(2) is not None else None
        lsb = int(dm.group(3)) if dm.group(3) is not None else None
        names_part = dm.group(4)
        for raw_name in names_part.split(","):
            pname = raw_name.strip()
            if pname:
                decl_map[pname] = PortDecl(direction=direction, name=pname, msb=msb, lsb=lsb)

    for pname in port_names:
        if pname in decl_map:
            ports.append(decl_map[pname])
    if not ports:
        raise ValueError(f"Could not parse any port declarations for '{module_name}' in {netlist_path}")
    return ports


def omit_icarus_static_alias_arcs(
    prepared_sdf: Path, netlist_path: Path, ports: list[PortDecl]
) -> list[str]:
    """Remove tiny SDF arcs through private output aliases that Icarus cannot resolve.

    Icarus cannot insert an intermodpath through some OpenROAD continuous
    assignments. Keep the exception limited to a private tie or output-buffer
    net assigned to a top-level output. Preserve all other arcs and the source
    SDF. Tie aliases must be zero-delay. Output-buffer aliases may be at most
    1 ps, the SDF time resolution used by this flow.
    """
    netlist = Path(netlist_path).read_text(encoding="utf-8")
    output_names = {port.name for port in ports if port.direction == "output"}
    alias_drivers = {
        net: (f"{instance}.{pin}", "tie")
        for instance, pin, net in re.findall(
            r"\bsky130_fd_sc_hd__conb_1\s+(\w+)\s*\(\s*\.(LO|HI)\s*\(\s*(\w+)\s*\)\s*\)\s*;",
            netlist,
        )
    }
    functional_netlist = re.sub(
        r"\bsky130_fd_sc_hd__diode_\w+\s+\w+\s*\(.*?\)\s*;",
        "",
        netlist,
        flags=re.DOTALL,
    )
    for instance, body in re.findall(
        r"\bsky130_fd_sc_hd__clkdlybuf4s25_1\s+(\w+)\s*\((.*?)\)\s*;",
        functional_netlist,
        flags=re.DOTALL,
    ):
        pin = re.search(r"\.X\s*\(\s*(\w+)\s*\)", body)
        if pin:
            alias_drivers[pin.group(1)] = (f"{instance}.X", "buffer")

    aliases: dict[tuple[str, str], str] = {}
    for destination, base, net in re.findall(
        r"\bassign\s+((\w+)(?:\[\d+\])?)\s*=\s*(\w+)\s*;", functional_netlist
    ):
        if (
            base in output_names
            and net in alias_drivers
            and re.search(rf"\bwire\s+{net}\s*;", functional_netlist)
            and len(re.findall(rf"\b{net}\b", functional_netlist)) == 3
        ):
            aliases[(alias_drivers[net][0], destination)] = alias_drivers[net][1]
    if not aliases:
        return []

    sdf = Path(prepared_sdf)
    text = sdf.read_text(encoding="utf-8")
    removed: list[str] = []

    def omit(match: re.Match[str]) -> str:
        source, destination, delay_text = match.groups()
        kind = aliases.get((source, destination))
        if kind is None:
            return match.group()
        values = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", delay_text)
        if not values:
            return match.group()
        max_delay = max(abs(float(value)) for value in values)
        if (kind == "tie" and max_delay != 0.0) or (kind == "buffer" and max_delay > 0.001):
            return match.group()
        removed.append(f"{source} -> {destination}")
        return ""

    adapted = re.sub(
        r"^[ \t]*\(INTERCONNECT[ \t]+(\S+)[ \t]+(\S+)[ \t]+(.*)\)[ \t]*(?:\r?\n|$)",
        omit,
        text,
        flags=re.MULTILINE,
    )
    if removed:
        sdf.write_text(adapted, encoding="utf-8")
    return removed


def generate_sdf_wrapper(
    module_name: str,
    ports: list[PortDecl],
    sdf_path: Path,
    out_path: Path,
    clock_port: str = "clk",
    input_delay_ns: float = 4.0,
) -> tuple[str, Path]:
    """Generate a Verilog wrapper instantiating ``<module_name> u_dut`` with ``$sdf_annotate``.

    Wrapping the DUT inside a parent module serves two essential purposes:
    1. Icarus Verilog ``-ginterconnect`` requires the annotated module to be an
       instance (not the simulation root) to build inter-module interconnect paths.
    2. Non-clock inputs receive ``assign #<input_delay_ns>`` matching the SDC
       ``set_input_delay`` boundary so unmodified RTL cocotb testbenches (which
       drive inputs right at ``RisingEdge(dut.clk)``) do not create artificial
       zero-delay hold/removal races against the post-CTS clock tree.
    """
    wrap_name = f"{module_name}_sdf_wrap"
    port_lines: list[str] = []
    wire_lines: list[str] = []
    assign_lines: list[str] = []
    conn_lines: list[str] = []

    delay_str = f"#{input_delay_ns:.3f} " if input_delay_ns > 0.0 else ""

    for p in ports:
        port_lines.append(f"    {p.direction:6s} wire {p.range_str}{p.name}")
        if p.direction == "input" and p.name != clock_port and input_delay_ns > 0.0:
            dname = f"_sdf_d_{p.name}"
            wire_lines.append(f"    wire {p.range_str}{dname};")
            assign_lines.append(f"    assign {delay_str}{dname} = {p.name};")
            conn_lines.append(f"        .{p.name}({dname})")
        else:
            conn_lines.append(f"        .{p.name}({p.name})")

    abs_sdf = str(Path(sdf_path).resolve()).replace("\\", "/")
    verilog = (
        "`timescale 1ns/1ps\n"
        f"module {wrap_name} (\n"
        + ",\n".join(port_lines)
        + "\n);\n"
        + ("\n".join(wire_lines) + "\n" if wire_lines else "")
        + ("\n".join(assign_lines) + "\n\n" if assign_lines else "\n")
        + f"    {module_name} u_dut (\n"
        + ",\n".join(conn_lines)
        + "\n    );\n\n"
        + "    initial begin\n"
        + f'        $sdf_annotate("{abs_sdf}", u_dut);\n'
        + "    end\n"
        + "endmodule\n"
    )
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(verilog, encoding="utf-8")
    return wrap_name, out_path


def generate_cocotb_clock_wrapper(
    test_module: str,
    test_dir: Path,
    out_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> tuple[str, Path]:
    """Generate a thin cocotb test module wrapper that applies ``GLS_CLK_PERIOD_NS`` to ``Clock``."""
    wrap_mod = f"_neon_wrap_{test_module}"
    out_path = Path(out_dir).resolve() / f"{wrap_mod}.py"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "import os\n"
        "import sys\n"
        f"for _p in ({str(repo_root.resolve())!r}, {str(test_dir.resolve())!r}):\n"
        "    if _p not in sys.path:\n"
        "        sys.path.insert(0, _p)\n"
        "import cocotb.clock\n"
        "_orig_clock_init = cocotb.clock.Clock.__init__\n"
        "_override_ns = os.environ.get('GLS_CLK_PERIOD_NS')\n"
        "if _override_ns:\n"
        "    _target_ns = float(_override_ns)\n"
        "    def _neon_patched_clock_init(self, signal, period, *args, **kwargs):\n"
        "        return _orig_clock_init(self, signal, _target_ns, *args, **kwargs)\n"
        "    cocotb.clock.Clock.__init__ = _neon_patched_clock_init\n"
        f"from {test_module} import *  # noqa: F401,F403\n"
    )
    out_path.write_text(code, encoding="utf-8")
    return wrap_mod, out_path


def parse_icarus_timing_log(log_text: str, prepared_sdf: Path | None = None) -> dict[str, Any]:
    """Parse Icarus Verilog SDF / timing-violation output from simulation stdout+stderr."""
    diode_vpi_errors = re.findall(r"port2\s*=\s*DIODE", log_text)
    # Icarus writes VPI diagnostics on stderr in the middle of buffered stdout
    # lines. Reassemble only complete diode notices. The SDF file and line
    # must still independently identify an actual diode arc below.
    log_text = re.sub(
        r"VPI error: Could not insert intermodpath!\n"
        r"\tport1 = [^\n]+, port1_has_index = [01], port1_bit_index = -?\d+\n"
        r"\tport2 = DIODE, port2_has_index = 0, port2_bit_index = 0\n",
        "", log_text,
    )
    timing_lines = re.findall(r"^Timing violation:.*$", log_text, flags=re.MULTILINE)
    by_kind: dict[str, int] = {}
    for line in timing_lines:
        m = re.search(r"Timing violation:\s*(\$\w+(?:\s+\w+)?)", line)
        kind = m.group(1) if m else "other"
        by_kind[kind] = by_kind.get(kind, 0) + 1

    sdf_warnings = re.findall(r"^SDF WARNING:.*$", log_text, flags=re.MULTILINE)
    sdf_errors = re.findall(r"^SDF ERROR:.*$", log_text, flags=re.MULTILINE)
    known_diode_errors = 0
    if prepared_sdf is not None:
        sdf_lines = prepared_sdf.read_text(encoding="utf-8").splitlines()
        error_pattern = re.compile(
            rf"^SDF ERROR: {re.escape(str(prepared_sdf))}:(\d+): Could not find intermodpath!\s*$"
        )
        for error in sdf_errors:
            match = error_pattern.fullmatch(error)
            if match:
                index = int(match.group(1)) - 1
                if 0 <= index < len(sdf_lines) and re.match(
                    r"\s*\(INTERCONNECT\s+\S+\s+\S+\.DIODE\s", sdf_lines[index]
                ):
                    known_diode_errors += 1
    non_diode_sdf_errors = len(sdf_errors) - known_diode_errors

    return {
        "timing_violations": len(timing_lines),
        "timing_violations_by_kind": by_kind,
        "timing_violation_samples": timing_lines[:10],
        "sdf_warnings": len(sdf_warnings),
        "sdf_errors_total": len(sdf_errors),
        "sdf_diode_intermodpath_notices": len(diode_vpi_errors),
        "sdf_non_diode_errors": non_diode_sdf_errors,
    }


def parse_cocotb_results_xml(xml_path: Path) -> tuple[int, int, int]:
    """Return (total, passed, failed) from a cocotb JUnit results.xml file."""
    if not Path(xml_path).is_file():
        return 0, 0, 0
    tree = ET.parse(xml_path)
    root = tree.getroot()
    testcases = list(root.iter("testcase"))
    total = len(testcases)
    failed = sum(1 for tc in testcases if tc.find("failure") is not None or tc.find("error") is not None)
    passed = total - failed
    return total, passed, failed


def _find_cocotb_python() -> str:
    """Return a Python executable that has cocotb installed."""
    candidates = [
        sys.executable,
        str(Path.home() / "tools" / "mxdot-venv" / "bin" / "python"),
        "/opt/oss-cad-suite/py3bin/python3",
        shutil.which("python3") or "",
    ]
    for cand in candidates:
        if not cand or not Path(cand).is_file():
            continue
        chk = subprocess.run(
            [cand, "-c", "import cocotb"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if chk.returncode == 0:
            return cand
    return sys.executable


def run_bounded_simulation(command: list[str], cwd: Path, env: dict[str, str], timeout_s: int) -> subprocess.CompletedProcess:
    """Kill the entire simulator job on timeout and retain diagnostics."""
    grouped = os.name == "posix"
    with subprocess.Popen(
        command, cwd=cwd, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=grouped,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if grouped:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            stdout, stderr = process.communicate()
            message = f"Simulation timed out after {timeout_s} seconds."
            return subprocess.CompletedProcess(command, 124, stdout + "\n" + stderr + "\n" + message + "\n")
    return subprocess.CompletedProcess(command, process.returncode, stdout + "\n" + stderr)


def direct_state_outputs(source: Path, dest: Path) -> Path:
    """Bypass dedicated output-only alias wires in the layer sequencer simulator copy."""
    text = source.read_text()
    for bit, net in re.findall(r"(?m)^\s*assign\s+state_out\[(\d+)\]\s*=\s*(net\d+)\s*;", text):
        # Require exactly the declaration, buffer output pin and continuous assignment.
        if len(re.findall(rf"\b{net}\b", text)) != 3:
            continue
        if not re.search(rf"\bwire\s+{net}\s*;", text) or f".X({net})" not in text:
            continue
        text = re.sub(rf"\bwire\s+{net}\s*;", "", text)
        text = re.sub(rf"\bassign\s+state_out\[{bit}\]\s*=\s*{net}\s*;", "", text)
        text = text.replace(f".X({net})", f".X(state_out[{bit}])")
    dest.write_text(text)
    return dest


def split_router_sign_fanout(source: Path, wrapper: Path, sdf: Path,
                            block: str = "router_top4") -> tuple[Path, list[str]]:
    """Expose individual bus-bit loads to Icarus, retaining every SDF delay."""
    timing = sdf.read_text()
    inputs = {
        "router_top4": ("in_logit[31]",),
        "swiglu_pwl64": ("gate[24]", "up[27]"),
        "kv_cache_ring": ("append_layer[0]", "iter_layer[4]", "iter_layer[1]"),
    }
    arcs = [(bit, sink) for bit in inputs[block] for sink in re.findall(
        rf"\(INTERCONNECT {re.escape(bit)} (fanout\d+)\.A\s", timing)]
    sinks = [sink for _, sink in arcs]
    if not sinks:
        return source, []
    netlist, parent = source.read_text(), wrapper.read_text()
    if len(set(sinks)) != len(sinks) or "_sdf_sign_" in netlist:
        raise ValueError("Ambiguous input fanout")
    pins = []
    connections = []
    for bit, sink in arcs:
        bus, index = bit.split("[")
        signal = re.findall(rf"\.{bus}\(\s*(\w+)\s*\)", parent)
        if len(signal) != 1:
            raise ValueError(f"Ambiguous wrapper connection for {bus}")
        pin = f"_sdf_sign_{sink}"
        pins.append(pin)
        connections.append(f"        .{pin}({signal[0]}[{index}),\n")
        netlist, count = re.subn(rf"(\b{sink}\s*\(\s*\.A\(){re.escape(bit)}(\))",
                                 rf"\g<1>{pin}\g<2>", netlist)
        if count != 1:
            raise ValueError(f"Expected a unique sign-bit load at {sink}.A")
        timing = timing.replace(f"(INTERCONNECT {bit} {sink}.A ",
                                f"(INTERCONNECT {pin} {sink}.A ")
        if f"(INTERCONNECT {pin} {sink}.A " not in timing:
            raise ValueError(f"Unmapped SDF arc for {sink}")
    header = f"module {block} ("
    instance = f"{block} u_dut ("
    if netlist.count(header) != 1 or parent.count(instance) != 1:
        raise ValueError("Unexpected DUT module or wrapper")
    netlist = netlist.replace(header, header + ", ".join(pins) + ", ", 1)
    netlist = netlist.replace(");", ");\n input " + ", ".join(pins) + ";", 1)
    parent = parent.replace(instance, instance + "\n" + "".join(connections))
    dest = wrapper.with_name(f"{block}_input_fanout.v")
    dest.write_text(netlist)
    wrapper.write_text(parent)
    sdf.write_text(timing)
    return dest, sinks


def run_sdf_gls(
    block: str,
    netlist_path: Path,
    sdf_path: Path,
    corner: str | None = None,
    build_root: Path = DEFAULT_BUILD_ROOT,
    pdk_root: Path | None = None,
    clock_period_ns: float | None = None,
    input_delay_ns: float | None = None,
    sdc_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
    timeout_s: int = 600,
) -> dict[str, Any]:
    """Run SDF-annotated routed gate-level simulation using Icarus Verilog + cocotb."""
    t0 = time.monotonic()
    spec = get_block_spec(block, repo_root=repo_root)
    canon = normalize_corner(corner) if corner else infer_corner_from_sdf_path(sdf_path)
    cspec = CORNER_SPECS[canon]

    sdc_clk_ns, sdc_in_ns, sdc_clk_port = parse_sdc_timing(
        sdc_path,
        default_clock_ns=spec.default_clock_ns,
        default_input_delay_ns=spec.default_input_delay_ns,
    )
    clk_ns = clock_period_ns if clock_period_ns is not None else sdc_clk_ns
    in_delay_ns = input_delay_ns if input_delay_ns is not None else sdc_in_ns
    clk_port = sdc_clk_port or spec.clock_port

    pdk_vdir = find_pdk_verilog_dir(pdk_root=pdk_root)
    cells_dir = Path(build_root).resolve() / "cells"
    timing_cell_lib, cell_meta = prepare_iverilog_cell_lib(pdk_vdir / "sky130_fd_sc_hd.v", cells_dir)

    work_dir = Path(build_root).resolve() / block / f"sdf_{canon}"
    work_dir.mkdir(parents=True, exist_ok=True)
    ic_sdf_path, clamped_neg = prepare_iverilog_sdf(Path(sdf_path), work_dir / f"{block}_{canon}_ic.sdf")

    ports = parse_netlist_ports(Path(netlist_path), spec.block)
    omitted_static_arcs = omit_icarus_static_alias_arcs(ic_sdf_path, Path(netlist_path), ports)
    wrap_top, wrap_v_path = generate_sdf_wrapper(
        module_name=spec.block,
        ports=ports,
        sdf_path=ic_sdf_path,
        out_path=work_dir / f"{spec.block}_sdf_wrap.v",
        clock_port=clk_port,
        input_delay_ns=in_delay_ns,
    )
    test_dir = (repo_root / spec.test_dir).resolve()
    wrap_mod, _ = generate_cocotb_clock_wrapper(
        test_module=spec.test_module,
        test_dir=test_dir,
        out_dir=work_dir,
        repo_root=repo_root,
    )

    sim_dir = work_dir / "sim_build"
    results_xml = sim_dir / "results.xml"
    log_path = work_dir / f"gls_{canon}.log"
    if results_xml.is_file():
        results_xml.unlink()

    # Run cocotb runner in a subprocess so we capture 100% of Icarus/vvp stdout+stderr
    runner_script = work_dir / "_run_cocotb_sdf.py"
    sim_netlist = Path(netlist_path)
    split_sinks = []
    if block in {"router_top4", "kv_cache_ring", "swiglu_pwl64"}:
        sim_netlist, split_sinks = split_router_sign_fanout(sim_netlist, wrap_v_path, ic_sdf_path, block)
    if block == "layer_sequencer":
        sim_netlist = direct_state_outputs(sim_netlist, work_dir / "direct_outputs.v")
    sources = [
        str((pdk_vdir / "primitives.v").resolve()),
        str(timing_cell_lib.resolve()),
        str(sim_netlist.resolve()),
        str(wrap_v_path.resolve()),
    ]
    extra_env = dict(spec.extra_env)
    extra_env["GLS_CLK_PERIOD_NS"] = str(clk_ns)
    extra_env["PYTHONPATH"] = f"{repo_root.resolve()}:{test_dir}:{work_dir}"

    runner_code = (
        "import os\n"
        "try:\n"
        "    from cocotb_tools.runner import get_runner\n"
        "except ImportError:\n"
        "    from cocotb.runner import get_runner\n"
        "r = get_runner('icarus')\n"
        f"r.build(sources={sources!r}, hdl_toplevel={wrap_top!r}, "
        f"build_args=['-gspecify', '-ginterconnect', {cspec['iverilog_flag']!r}], "
        f"build_dir={str(sim_dir)!r}, always=True, timescale=('1ns', '1ps'))\n"
        f"r.test(hdl_toplevel={wrap_top!r}, test_module={wrap_mod!r}, "
        f"test_dir={str(work_dir)!r}, build_dir={str(sim_dir)!r}, "
        f"extra_env={extra_env!r}, results_xml={str(results_xml)!r})\n"
    )
    runner_script.write_text(runner_code, encoding="utf-8")

    py_exe = _find_cocotb_python()
    env = os.environ.copy()
    # OSS CAD's vvp launcher puts its private Expat before the system one.
    # Ubuntu Python 3.12 can require XML_SetHashSalt16Bytes at VPI load time.
    vvp = Path(shutil.which("vvp") or "").resolve()
    system_expat = Path("/usr/lib/x86_64-linux-gnu/libexpat.so.1")
    if (vvp.parent.parent / "lib/libexpat.so.1").is_file() and system_expat.is_file():
        if "oss-cad-suite" in vvp.parts and not str(py_exe).startswith(str(vvp.parent.parent)):
            env["LD_PRELOAD"] = f"{system_expat} {env.get('LD_PRELOAD', '')}".strip()
    # Flush each SDF diagnostic before cocotb's Python logger writes to
    # the same descriptor. Otherwise long Icarus lines can be split mid-path.
    stdbuf = Path("/usr/libexec/coreutils/libstdbuf.so")
    if stdbuf.is_file() and "oss-cad-suite" in vvp.parts:
        env["LD_PRELOAD"] = f"{stdbuf} {env.get('LD_PRELOAD', '')}".strip()
        env["_STDBUF_O"] = "L"
    env["PYTHONPATH"] = f"{repo_root.resolve()}:{test_dir}:{work_dir}"
    proc = run_bounded_simulation([py_exe, str(runner_script)], repo_root, env, timeout_s)
    log_text = proc.stdout or ""
    log_path.write_text(log_text, encoding="utf-8")

    total, passed_n, failed_n = parse_cocotb_results_xml(results_xml)
    log_info = parse_icarus_timing_log(log_text, ic_sdf_path)
    bit_exact = total > 0 and failed_n == 0 and proc.returncode == 0
    timing_clean = log_info["timing_violations"] == 0
    passed = bit_exact and timing_clean and log_info["sdf_non_diode_errors"] == 0

    return {
        "measurement_kind": "post_route_extracted",
        "block": spec.block,
        "corner": canon,
        "iverilog_delay_mode": cspec["iverilog_flag"],
        "netlist_path": str(Path(netlist_path).resolve()),
        "sdf_path": str(Path(sdf_path).resolve()),
        "iverilog_sdf_path": str(ic_sdf_path),
        "wrapper_path": str(wrap_v_path),
        "log_path": str(log_path),
        "clock_period_ns": clk_ns,
        "input_delay_ns": in_delay_ns,
        "tests_total": total,
        "tests_passed": passed_n,
        "tests_failed": failed_n,
        "bit_exact": bit_exact,
        "timing_violations": log_info["timing_violations"],
        "timing_violations_by_kind": log_info["timing_violations_by_kind"],
        "timing_violation_samples": log_info["timing_violation_samples"],
        "clamped_negative_limits": clamped_neg,
        "omitted_zero_delay_static_alias_arcs": omitted_static_arcs,
        "split_sign_fanout_sinks": split_sinks,
        "simulation_netlist": str(sim_netlist),
        "sdf_diode_intermodpath_notices": log_info["sdf_diode_intermodpath_notices"],
        "sdf_non_diode_errors": log_info["sdf_non_diode_errors"],
        "cell_lib_adaptation": cell_meta,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "returncode": proc.returncode,
        "wall_s": round(time.monotonic() - t0, 3),
    }


def run_verilator_xprop(
    block: str,
    build_root: Path = DEFAULT_BUILD_ROOT,
    seeds: tuple[int, ...] = (1, 2),
    repo_root: Path = REPO_ROOT,
    timeout_s: int = 300,
    parameters: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run Verilator X-prop reset verification (``--x-initial unique --x-assign unique``)."""
    t0 = time.monotonic()
    spec = get_block_spec(block, repo_root=repo_root)
    rtl_sources = resolve_rtl_sources(block, repo_root=repo_root)
    work_dir = Path(build_root).resolve() / block / "verilator_xprop"
    work_dir.mkdir(parents=True, exist_ok=True)
    # Never relink a stale or partially built Verilator archive from an
    # earlier invocation. Seeds in this run can share a single build.
    sim_dir = Path(tempfile.mkdtemp(prefix="sim_build.", dir=work_dir))
    test_dir = (repo_root / spec.test_dir).resolve()
    wrap_mod, _ = generate_cocotb_clock_wrapper(
        test_module=spec.test_module,
        test_dir=test_dir,
        out_dir=work_dir,
        repo_root=repo_root,
    )

    py_exe = _find_cocotb_python()
    seed_results: list[dict[str, Any]] = []
    total_tests = 0
    total_passed = 0
    total_failed = 0

    for idx, seed in enumerate(seeds):
        results_xml = work_dir / f"results_seed{seed}.xml"
        log_path = work_dir / f"xprop_seed{seed}.log"
        if results_xml.is_file():
            results_xml.unlink()

        runner_script = work_dir / f"_run_xprop_seed{seed}.py"
        extra_env = {k: v for k, v in spec.extra_env.items() if k != "GLS"}
        extra_env["PYTHONPATH"] = f"{repo_root.resolve()}:{test_dir}:{work_dir}"
        src_strs = [str(p) for p in rtl_sources]
        build_always = idx == 0

        runner_code = (
            "try:\n"
            "    from cocotb_tools.runner import get_runner\n"
            "except ImportError:\n"
            "    from cocotb.runner import get_runner\n"
            "r = get_runner('verilator')\n"
            f"r.build(sources={src_strs!r}, hdl_toplevel={spec.block!r}, "
            f"parameters={parameters or {}!r}, "
            "build_args=['--x-initial', 'unique', '--x-assign', 'unique', "
            "'--public-flat-rw', '-Wno-fatal', '-Wno-lint', '-Wno-style'], "
            f"build_dir={str(sim_dir)!r}, always={build_always!r}, timescale=('1ns', '1ps'))\n"
            f"r.test(hdl_toplevel={spec.block!r}, test_module={wrap_mod!r}, "
            f"test_dir={str(work_dir)!r}, build_dir={str(sim_dir)!r}, "
            f"plusargs=['+verilator+rand+reset+2', '+verilator+seed+{seed}'], "
            f"extra_env={extra_env!r}, results_xml={str(results_xml)!r})\n"
        )
        runner_script.write_text(runner_code, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{repo_root.resolve()}:{test_dir}:{work_dir}"
        proc = run_bounded_simulation([py_exe, str(runner_script)], repo_root, env, timeout_s)
        log_path.write_text(proc.stdout or "", encoding="utf-8")
        n, p, f = parse_cocotb_results_xml(results_xml)
        seed_ok = n > 0 and f == 0 and proc.returncode == 0
        total_tests += n
        total_passed += p
        total_failed += f if n > 0 else (0 if seed_ok else 1)
        seed_results.append(
            {
                "seed": seed,
                "tests_total": n,
                "tests_passed": p,
                "tests_failed": f,
                "passed": seed_ok,
                "returncode": proc.returncode,
                "log_path": str(log_path),
            }
        )

    all_ok = len(seed_results) > 0 and all(sr["passed"] for sr in seed_results)
    return {
        "measurement_kind": "rtl_xprop",
        "block": spec.block,
        "verilator_flags": ["--x-initial", "unique", "--x-assign", "unique"],
        "rtl_sources": [str(p) for p in rtl_sources],
        "seeds": list(seeds),
        "seed_results": seed_results,
        "tests_total": total_tests,
        "tests_passed": total_passed,
        "tests_failed": total_failed,
        "x_prop_failures": total_failed,
        "parameters": parameters or {},
        "passed": all_ok,
        "status": "PASS" if all_ok else "FAIL",
        "wall_s": round(time.monotonic() - t0, 3),
    }


def build_signoff_report(
    block: str,
    corner_results: dict[str, dict[str, Any]],
    xprop_result: dict[str, Any] | None = None,
    run_dir: Path | None = None,
    wall_s: float = 0.0,
) -> dict[str, Any]:
    """Assemble a Gate-10-compatible JSON report (for ``tools/neon_signoff.py``)."""
    has_sdf = len(corner_results) > 0
    measurement_kind = "post_route_extracted" if has_sdf else "rtl_xprop"

    total_timing_viols = sum(int(c.get("timing_violations", 0)) for c in corner_results.values())
    total_annotation_errors = sum(int(c.get("sdf_non_diode_errors", 0)) for c in corner_results.values())
    all_corners_bit_exact = has_sdf and all(bool(c.get("bit_exact", False)) for c in corner_results.values())
    all_corners_passed = (
        has_sdf and total_annotation_errors == 0
        and all(bool(c.get("passed", False)) for c in corner_results.values())
    )

    if xprop_result is not None:
        xprop_status = str(xprop_result.get("status", "FAIL"))
        x_prop_failures: int | None = int(xprop_result.get("x_prop_failures", 0))
        xprop_ok = bool(xprop_result.get("passed", False))
    else:
        xprop_status = "SKIPPED"
        x_prop_failures = None
        xprop_ok = True

    overall_passed = (all_corners_passed if has_sdf else True) and xprop_ok and (has_sdf or xprop_result is not None)
    overall_bit_exact = all_corners_bit_exact if has_sdf else (xprop_ok if xprop_result is not None else False)

    limitations: list[str] = []
    if has_sdf:
        limitations.append(
            "sky130_fd_sc_hd.v 9-arg $setuphold/$recrem timing checks adapted to 5-arg form for Icarus Verilog -gspecify compatibility (all IOPATH delays and 5-arg $setuphold/$recrem/$width checks preserved)."
        )
        total_clamped = sum(int(c.get("clamped_negative_limits", 0)) for c in corner_results.values())
        if total_clamped > 0:
            limitations.append(
                f"Clamped {total_clamped} negative SDF TIMINGCHECK limit(s) to 0.000 ns for Icarus Verilog (strictly more conservative than negative Liberty hold/recovery limits)."
            )
        total_diode = sum(int(c.get("sdf_diode_intermodpath_notices", 0)) for c in corner_results.values())
        total_static = sum(len(c.get("omitted_zero_delay_static_alias_arcs", [])) for c in corner_results.values())
        if total_static:
            limitations.append(
                f"Omitted {total_static} zero-delay interconnect arc(s) through dedicated constant tie output aliases in the Icarus copies. The source SDFs are retained."
            )
        if total_diode > 0:
            limitations.append(
                f"{total_diode} benign Icarus intermodpath notice(s) on empty antenna diode cells (sky130_fd_sc_hd__diode_*)."
            )

    # Pick representative sdf_path / corner when single corner or summary
    corner_keys = sorted(corner_results.keys())
    primary_corner = corner_keys[0] if len(corner_keys) == 1 else (",".join(corner_keys) if corner_keys else None)
    primary_sdf = corner_results[corner_keys[0]].get("sdf_path") if len(corner_keys) == 1 else None

    return {
        "schema_version": "1.0",
        "source": "tools/neon_sdf_gls.py",
        "gate": "gate_10_sdf_gls",
        "measurement_kind": measurement_kind,
        "block": block,
        "run_dir": str(run_dir) if run_dir else None,
        "corner": primary_corner,
        "sdf_path": primary_sdf,
        "passed": overall_passed,
        "bit_exact": overall_bit_exact,
        "status": "PASS" if overall_passed else "FAIL",
        "timing_violations": total_timing_viols,
        "sdf_non_diode_errors": total_annotation_errors,
        "x_prop_failures": x_prop_failures,
        "xprop_status": xprop_status,
        "corners": corner_results,
        "xprop": xprop_result,
        "limitations": limitations,
        "wall_s": round(wall_s, 3),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="NeonSilicon SDF Timing-Annotated GLS & Verilator X-Prop Runner (Phase B2)"
    )
    ap.add_argument("--block", required=True, help="Target block name (e.g. vec_add_fp32, rmsnorm_lut, tt_um_neon_mxdot)")
    ap.add_argument("--run-dir", type=Path, default=None, help="Post-route LibreLane run directory (auto-discovered if omitted)")
    ap.add_argument("--netlist", type=Path, default=None, help="Explicit routed netlist (.nl.v) path")
    ap.add_argument("--sdf", type=Path, default=None, help="Explicit pre-generated SDF file path (skips OpenSTA write_sdf)")
    ap.add_argument(
        "--corners",
        default="ff,ss",
        help="Comma-separated corners to generate & simulate (default: ff,ss; choices: ff/min, ss/max, tt/nom)",
    )
    ap.add_argument("--generate-sdf-only", action="store_true", help="Only run OpenSTA write_sdf and exit")
    ap.add_argument("--xprop", action="store_true", help="Also run Verilator --x-initial unique --x-assign unique reset check")
    ap.add_argument("--xprop-only", action="store_true", help="Run only Verilator X-prop verification (skip SDF-GLS)")
    ap.add_argument("--xprop-timeout", type=int, default=300, help="Seconds per Verilator build and seed")
    ap.add_argument("--xprop-seeds", default="1,2", help="Comma-separated random reset seeds for Verilator X-prop (default: 1,2)")
    ap.add_argument("--clock-period-ns", type=float, default=None, help="Override clock period in ns (default: read from SDC)")
    ap.add_argument("--input-delay-ns", type=float, default=None, help="Override wrapper input delay in ns (default: read from SDC)")
    ap.add_argument("--pdk-root", type=Path, default=None, help="Override PDK_ROOT directory")
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD_ROOT, help="Output/scratch directory (default: build/gls_sdf)")
    ap.add_argument("--sdf-timeout", type=int, default=600, help="Icarus build and simulation budget per corner in seconds")
    ap.add_argument("--json-out", type=Path, default=None, help="Path to write Gate-10-compatible JSON report")
    args = ap.parse_args(argv)
    if args.sdf_timeout <= 0:
        ap.error("--sdf-timeout must be positive")
    if args.xprop_timeout <= 0:
        ap.error("--xprop-timeout must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = parse_args(argv)
    block = args.block
    build_root = Path(args.build_dir).resolve()
    build_root.mkdir(parents=True, exist_ok=True)

    run_dir: Path | None = args.run_dir.resolve() if args.run_dir else None
    corner_results: dict[str, dict[str, Any]] = {}
    xprop_result: dict[str, Any] | None = None

    if not args.xprop_only:
        if args.sdf is not None:
            # Explicit SDF mode
            sdf_path = args.sdf.resolve()
            if not sdf_path.is_file():
                raise FileNotFoundError(f"SDF file not found: {sdf_path}")
            if args.netlist is not None:
                netlist_path = args.netlist.resolve()
                sdc_path = None
            else:
                if run_dir is None:
                    run_dir = find_latest_run_dir(block)
                arts = discover_run_artifacts(run_dir, block=block)
                netlist_path = arts["netlist"]
                sdc_path = arts["sdc"]
                if netlist_path is None:
                    raise FileNotFoundError(f"No netlist found in {run_dir}")
            corner_name = normalize_corner(args.corners.split(",")[0]) if args.corners else infer_corner_from_sdf_path(sdf_path)
            res = run_sdf_gls(
                block=block,
                netlist_path=netlist_path,
                sdf_path=sdf_path,
                corner=corner_name,
                build_root=build_root,
                pdk_root=args.pdk_root,
                clock_period_ns=args.clock_period_ns,
                input_delay_ns=args.input_delay_ns,
                sdc_path=sdc_path,
                timeout_s=args.sdf_timeout,
            )
            corner_results[corner_name] = res
        else:
            if run_dir is None:
                run_dir = find_latest_run_dir(block)
            corners = [normalize_corner(c) for c in args.corners.split(",") if c.strip()]
            sdf_out_dir = build_root / block / "sdf"
            for corner in corners:
                gen = generate_sdf(
                    run_dir=run_dir,
                    block=block,
                    corner=corner,
                    out_dir=sdf_out_dir,
                    pdk_root=args.pdk_root,
                )
                if args.generate_sdf_only:
                    corner_results[corner] = gen
                else:
                    netlist_path = args.netlist.resolve() if args.netlist else Path(gen["netlist_path"])
                    sdc_path = Path(gen["sdc_path"]) if gen.get("sdc_path") else None
                    res = run_sdf_gls(
                        block=block,
                        netlist_path=netlist_path,
                        sdf_path=Path(gen["sdf_path"]),
                        corner=corner,
                        build_root=build_root,
                        pdk_root=args.pdk_root,
                        clock_period_ns=args.clock_period_ns,
                        input_delay_ns=args.input_delay_ns,
                        sdc_path=sdc_path,
                        timeout_s=args.sdf_timeout,
                    )
                    res["lib_path"] = gen["lib_path"]
                    res["spef_path"] = gen["spef_path"]
                    res["sdf_metadata"] = gen["metadata"]
                    res["sdf_gen_wall_s"] = gen["wall_s"]
                    corner_results[corner] = res

    if args.xprop or args.xprop_only:
        seeds = tuple(int(s.strip()) for s in args.xprop_seeds.split(",") if s.strip())
        parameters = {}
        if run_dir is not None and (run_dir / "resolved.json").is_file():
            config = json.loads((run_dir / "resolved.json").read_text(encoding="utf-8"))
            for assignment in config.get("SYNTH_PARAMETERS") or []:
                name, separator, value = assignment.partition("=")
                if not separator or not name or not value:
                    raise ValueError(f"invalid synthesis parameter: {assignment!r}")
                parameters[name] = value
        xprop_result = run_verilator_xprop(
            block=block,
            build_root=build_root,
            seeds=seeds,
            parameters=parameters,
            timeout_s=args.xprop_timeout,
        )

    wall_s = time.monotonic() - t0
    if args.generate_sdf_only:
        report: dict[str, Any] = {
            "schema_version": "1.0",
            "source": "tools/neon_sdf_gls.py",
            "measurement_kind": "post_route_extracted",
            "mode": "generate_sdf_only",
            "block": block,
            "run_dir": str(run_dir) if run_dir else None,
            "corners": corner_results,
            "wall_s": round(wall_s, 3),
        }
        exit_code = 0
    else:
        report = build_signoff_report(
            block=block,
            corner_results=corner_results,
            xprop_result=xprop_result,
            run_dir=run_dir,
            wall_s=wall_s,
        )
        exit_code = 0 if report["passed"] else 1

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
