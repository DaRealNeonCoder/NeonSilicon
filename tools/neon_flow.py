#!/usr/bin/env python3
"""End-to-end $0 ASIC design exploration & physical-prep orchestrator.

Chains all six NeonSilicon modeling and physical-prep tools via direct Python
imports into a single reproducible output directory:
  1. neon_sram_macro    -> .lef / .lib / .sv + sram_macro.json
  2. neon_floorplan     -> place_macros.tcl + floorplan.json
  3. neon_trace         -> trace.jsonl + trace_analysis.json
  4. neon_sim           -> sim.json
  5. neon_power_thermal -> power.json
  6. neon_pnr_report    -> bundle.json + dashboard.html
  7. flow_summary.json  -> artifact paths and headline PPA/bottleneck metrics
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

try:
    from tools import (
        neon_floorplan,
        neon_pnr_report,
        neon_power_thermal,
        neon_sim,
        neon_sram_macro,
        neon_trace,
    )
except ImportError:
    import neon_floorplan  # type: ignore[no-redef]
    import neon_pnr_report  # type: ignore[no-redef]
    import neon_power_thermal  # type: ignore[no-redef]
    import neon_sim  # type: ignore[no-redef]
    import neon_sram_macro  # type: ignore[no-redef]
    import neon_trace  # type: ignore[no-redef]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_flow(
    design: str,
    pdk: str,
    streams: int,
    context: int,
    clock_ghz: float,
    memory: str,
    out_dir: str | Path,
    num_macros: int = 8,
    macro_depth: int = 1024,
    macro_width: int = 128,
    compute_area_um2: float = 250000.0,
    expert_skew: float = 0.5,
    trace_steps: int = 4,
    trace_layers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the full 6-tool exploration and physical-prep flow into `out_dir`."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    # 1. SRAM macro generation (.lef, .lib, .sv + sram_macro.json)
    macro_name = f"{design}_sram_{macro_depth}x{macro_width}"
    macros_dir = root / "macros"
    macro_summary = neon_sram_macro.generate_macro(
        name=macro_name,
        depth=macro_depth,
        width=macro_width,
        pdk=pdk,
        ports=1,
        out_dir=macros_dir,
    )
    macro_json_path = macros_dir / "sram_macro.json"
    _write_json(macro_json_path, macro_summary)

    # 2. Auto-floorplan macros around central compute region
    floorplan_dir = root / "floorplan"
    tcl_path = floorplan_dir / "place_macros.tcl"
    floorplan_json_path = floorplan_dir / "floorplan.json"
    floorplan_report = neon_floorplan.plan_floorplan(
        design_name=design,
        pdk=pdk,
        macro_name=macro_name,
        num_macros=num_macros,
        macro_width_um=float(macro_summary["width_um"]),
        macro_height_um=float(macro_summary["height_um"]),
        compute_area_um2=compute_area_um2,
        tcl_path=tcl_path,
        json_path=floorplan_json_path,
    )

    # 3. Deterministic MoE + KV trace generation and analysis
    trace_dir = root / "trace"
    trace_jsonl_path = trace_dir / "trace.jsonl"
    trace_analysis_path = trace_dir / "trace_analysis.json"
    trace_records = neon_trace.generate_trace(
        steps=trace_steps,
        layers=trace_layers,
        streams=streams,
        expert_skew=expert_skew,
        seed=seed,
        out=trace_jsonl_path,
    )
    trace_analysis = neon_trace.analyze_trace(trace_records)
    _write_json(trace_analysis_path, trace_analysis)

    # 4. Cycle-level decode simulation (neonSim)
    sim_json_path = root / "sim.json"
    sim_cfg = neon_sim.SimConfig(
        streams=streams,
        context_len=context,
        clock_ghz=clock_ghz,
        memory_type=memory,
        expert_skew=expert_skew,
        seed=seed,
    )
    sim_dict = neon_sim.simulate(sim_cfg).to_dict()
    _write_json(sim_json_path, sim_dict)

    # 5. Electro-thermal power & sustained clock analysis
    power_json_path = root / "power.json"
    sim_data = neon_power_thermal.load_sim_json(sim_json_path)
    die_area_mm2 = max(float(floorplan_report["die_area_um2"]) / 1e6, 1e-3)
    power_cfg = neon_power_thermal.PowerThermalConfig(
        pdk=pdk,
        clock_ghz=clock_ghz,
        streams=streams,
        context_len=context,
        memory_type=memory,
        die_area_mm2=die_area_mm2,
        seed=seed,
    )
    power_dict = neon_power_thermal.analyze(power_cfg, sim_data=sim_data).to_dict()
    _write_json(power_json_path, power_dict)

    # 6. Unified bottleneck analysis & offline HTML dashboard
    bundle_json_path = root / "bundle.json"
    dashboard_html_path = root / "dashboard.html"
    pnr_summary = {
        "die_area_um2": floorplan_report["die_area_um2"],
        "stdcell_area_um2": floorplan_report["compute_area_um2"],
        "utilization_pct": round(float(floorplan_report["target_util"]) * 100.0, 2),
        "clock_period_ns": round(1.0 / float(clock_ghz), 4),
    }
    bundle = neon_pnr_report.build_report_bundle(
        pnr_summary=pnr_summary,
        sim=sim_dict,
        power=power_dict,
    )
    _write_json(bundle_json_path, bundle)
    dashboard_html_path.write_text(
        neon_pnr_report.render_dashboard_html(bundle),
        encoding="utf-8",
    )

    # 7. Consolidated flow summary
    summary_json_path = root / "flow_summary.json"
    macro_files = macro_summary["files"]
    flow_summary: dict[str, Any] = {
        "design": design,
        "pdk": pdk,
        "memory": memory,
        "streams": streams,
        "context": context,
        "clock_ghz": clock_ghz,
        "macro_name": macro_name,
        "num_macros": num_macros,
        "die_area_um2": floorplan_report["die_area_um2"],
        "overlap_count": floorplan_report["overlap_count"],
        "aggregate_tok_s": sim_dict["aggregate_tok_s"],
        "compute_util_pct": sim_dict["compute_util_pct"],
        "total_power_w": power_dict["total_power_w"],
        "steady_state_tj_c": power_dict["steady_state_tj_c"],
        "sustained_clock_ghz": power_dict["sustained_clock_ghz"],
        "top_bottlenecks": bundle["bottlenecks"][:5],
        "artifacts": {
            "lef": macro_files["lef"],
            "lib": macro_files["lib"],
            "sv": macro_files["sv"],
            "sram_macro_json": str(macro_json_path),
            "place_macros_tcl": str(tcl_path),
            "floorplan_json": str(floorplan_json_path),
            "trace_jsonl": str(trace_jsonl_path),
            "trace_analysis_json": str(trace_analysis_path),
            "sim_json": str(sim_json_path),
            "power_json": str(power_json_path),
            "bundle_json": str(bundle_json_path),
            "dashboard_html": str(dashboard_html_path),
            "flow_summary_json": str(summary_json_path),
        },
    }
    _write_json(summary_json_path, flow_summary)
    return flow_summary


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for neon_flow."""
    parser = argparse.ArgumentParser(
        description="End-to-end NeonSilicon $0 ASIC design exploration & physical-prep orchestrator."
    )
    parser.add_argument("--design", required=True, help="Top-level design identifier.")
    parser.add_argument(
        "--pdk",
        required=True,
        choices=("asap7", "sky130"),
        help="Target proxy PDK (asap7 or sky130).",
    )
    parser.add_argument("--streams", required=True, type=int, help="Concurrent decode streams.")
    parser.add_argument("--context", required=True, type=int, help="Context length in tokens.")
    parser.add_argument("--clock-ghz", required=True, type=float, help="Target clock frequency in GHz.")
    parser.add_argument(
        "--memory",
        required=True,
        choices=("sram", "hbm"),
        help="Weight/KV memory subsystem (sram or hbm).",
    )
    parser.add_argument("--num-macros", type=int, default=8, help="Number of SRAM macros (default: 8).")
    parser.add_argument("--macro-depth", type=int, default=1024, help="SRAM macro word depth (default: 1024).")
    parser.add_argument("--macro-width", type=int, default=128, help="SRAM macro word width in bits (default: 128).")
    parser.add_argument(
        "--compute-area-um2",
        type=float,
        default=250000.0,
        help="Compute standard-cell area in um^2 (default: 250000).",
    )
    parser.add_argument("--expert-skew", type=float, default=0.5, help="Zipf expert skew >= 0 (default: 0.5).")
    parser.add_argument("--trace-steps", type=int, default=4, help="Trace decode steps (default: 4).")
    parser.add_argument("--trace-layers", type=int, default=4, help="Trace transformer layers (default: 4).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for all artifacts.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_flow(
            design=args.design,
            pdk=args.pdk,
            streams=args.streams,
            context=args.context,
            clock_ghz=args.clock_ghz,
            memory=args.memory,
            out_dir=args.out_dir,
            num_macros=args.num_macros,
            macro_depth=args.macro_depth,
            macro_width=args.macro_width,
            compute_area_um2=args.compute_area_um2,
            expert_skew=args.expert_skew,
            trace_steps=args.trace_steps,
            trace_layers=args.trace_layers,
            seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(
        f"neonFlow | {summary['design']} | {summary['pdk']} | {summary['memory']} | "
        f"die={summary['die_area_um2']:.1f} um^2 | overlaps={summary['overlap_count']}"
    )
    print(
        f"Sim: {summary['aggregate_tok_s']:,.1f} tok/s | util={summary['compute_util_pct']:.1f}% | "
        f"Power: {summary['total_power_w']:.2f} W | Tj={summary['steady_state_tj_c']:.1f} C | "
        f"sustained={summary['sustained_clock_ghz']:.3f} GHz"
    )
    print(f"Summary: {summary['artifacts']['flow_summary_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
