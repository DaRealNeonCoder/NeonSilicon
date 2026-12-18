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
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Any

try:
    from tools import (
        neon_chiplet,
        neon_circuit_graph,
        neon_floorplan,
        neon_overnight,
        neon_perfetto,
        neon_pnr_report,
        neon_power_thermal,
        neon_signoff,
        neon_sim,
        neon_sram_macro,
        neon_synth_opt,
        neon_trace,
        neon_vcd_power,
    )
except ImportError:
    import neon_chiplet  # type: ignore[no-redef]
    import neon_circuit_graph  # type: ignore[no-redef]
    import neon_floorplan  # type: ignore[no-redef]
    import neon_overnight  # type: ignore[no-redef]
    import neon_perfetto  # type: ignore[no-redef]
    import neon_pnr_report  # type: ignore[no-redef]
    import neon_power_thermal  # type: ignore[no-redef]
    import neon_signoff  # type: ignore[no-redef]
    import neon_sim  # type: ignore[no-redef]
    import neon_sram_macro  # type: ignore[no-redef]
    import neon_synth_opt  # type: ignore[no-redef]
    import neon_trace  # type: ignore[no-redef]
    import neon_vcd_power  # type: ignore[no-redef]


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
    enable_synth_opt: bool = False,
    enable_chiplet: bool = False,
    enable_perfetto: bool = False,
    enable_overnight: bool = False,
    enable_signoff: bool = False,
    vcd_path: str | Path | None = None,
    netlist_json_path: str | Path | None = None,
    synth_mode: str = "yosys",
    synth_rtl: tuple[Path, ...] = (),
    synth_liberty: str = "",
    synth_iterations: int = 12,
) -> dict[str, Any]:
    """Execute the full 6-tool exploration and physical-prep flow into `out_dir`."""
    if enable_synth_opt:
        if synth_mode not in ("yosys", "surrogate"):
            raise ValueError(f"Unsupported synthesis mode: {synth_mode}")
        if synth_mode == "yosys" and not synth_rtl:
            raise ValueError("Real synthesis requires at least one --synth-rtl source.")
        if synth_iterations < 1:
            raise ValueError("Synthesis iterations must be positive.")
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
    # Pre-route flow artifacts are analytical/pre-route estimates, not
    # extracted post-route silicon evidence; every gate stays MISSING unless
    # real evidence is supplied to neon_signoff directly.
    signoff_scorecard_path = root / "signoff_scorecard.json"
    signoff_report_html_path = root / "signoff_report.html"
    scorecard = neon_signoff.evaluate_signoff(
        metrics={
            "design": design,
            "measurement_kind": "pre_route_estimate",
            "die_area_um2": floorplan_report["die_area_um2"],
            "stdcell_area_um2": floorplan_report["compute_area_um2"],
            "utilization_pct": round(float(floorplan_report["target_util"]) * 100.0, 2),
        },
        design=design,
        measurement_kind="pre_route_estimate",
    )
    _write_json(signoff_scorecard_path, scorecard)
    signoff_report_html_path.write_text(
        neon_signoff.render_scorecard_html(scorecard),
        encoding="utf-8",
    )
    bundle = neon_pnr_report.build_report_bundle(
        pnr_summary=pnr_summary,
        sim=sim_dict,
        power=power_dict,
        scorecard=scorecard,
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
        "signoff_summary": {
            "overall": scorecard["summary"]["overall"],
            "pass": scorecard["summary"]["pass"],
            "fail": scorecard["summary"]["fail"],
            "skipped": scorecard["summary"]["skipped"],
            "missing": scorecard["summary"]["missing"],
            "total_gates": scorecard["summary"]["total_gates"],
            "measurement_kind": scorecard["measurement_kind"],
            "gates": {gate["id"]: gate["status"] for gate in scorecard["gates"]},
        },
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
            "signoff_scorecard_json": str(signoff_scorecard_path),
            "signoff_report_html": str(signoff_report_html_path),
            "flow_summary_json": str(summary_json_path),
        },
    }

    # Optional extended EDA stages
    if enable_synth_opt:
        synth_json_path = root / "synth_opt.json"
        synth_rep = neon_synth_opt.optimize_recipes(
            top_module=design,
            pdk=pdk,
            iterations=synth_iterations,
            seed=seed,
            mode=synth_mode,
            rtl_files=tuple(str(path) for path in synth_rtl),
            liberty=synth_liberty,
        )
        _write_json(synth_json_path, asdict(synth_rep))
        flow_summary["artifacts"]["synth_opt_json"] = str(synth_json_path)
        if synth_rep.best_delay is not None:
            flow_summary["synth_measurement_kind"] = synth_rep.measurement_kind
            flow_summary["synth_status"] = "ok"
            flow_summary["synth_best_delay_ps"] = synth_rep.best_delay.delay_ps
        else:
            flow_summary["synth_measurement_kind"] = "missing"
            flow_summary["synth_status"] = "no_successful_trials"

    if enable_chiplet:
        chiplet_json_path = root / "chiplet.json"
        chiplet_rep = neon_chiplet.plan_chiplet_package(
            rows=2, cols=2, die_power_w=max(1.0, float(power_dict["total_power_w"]))
        )
        _write_json(chiplet_json_path, asdict(chiplet_rep))
        flow_summary["artifacts"]["chiplet_json"] = str(chiplet_json_path)
        flow_summary["chiplet_peak_temp_c"] = chiplet_rep.peak_temp_c

    if enable_perfetto:
        perfetto_json_path = root / "perfetto_trace.json"
        perfetto_trace = neon_perfetto.build_decode_step_trace(
            layers=trace_layers, clusters=4, clock_ghz=clock_ghz
        )
        _write_json(perfetto_json_path, perfetto_trace)
        flow_summary["artifacts"]["perfetto_trace_json"] = str(perfetto_json_path)

    if enable_overnight:
        overnight_dir = root / "overnight"
        manifest = neon_overnight.run_bounded_search(
            run_name=f"{design}_overnight",
            seeds=list(range(seed, seed + 4)),
            evaluator=neon_overnight._default_demo_evaluator,
            archive_dir=overnight_dir,
            budget_seconds=60.0,
            top_k=3,
        )
        flow_summary["artifacts"]["overnight_manifest_json"] = str(overnight_dir / "manifest.json")
        flow_summary["overnight_completed_trials"] = manifest.completed_trials

    if vcd_path is not None:
        vcd_json_path = root / "vcd_power.json"
        vcd_text = Path(vcd_path).read_text(encoding="utf-8", errors="replace")
        vcd_rep = neon_vcd_power.estimate_vcd_power(
            vcd_text,
            vcd_path=str(vcd_path),
            clock_mhz=clock_ghz * 1000.0,
            tokens_per_sec=float(sim_dict["aggregate_tok_s"]),
        )
        _write_json(vcd_json_path, asdict(vcd_rep))
        flow_summary["artifacts"]["vcd_power_json"] = str(vcd_json_path)
        flow_summary["vcd_total_power_mw"] = vcd_rep.total_power_mw

    if netlist_json_path is not None:
        graph_json_path = root / "circuit_graph.json"
        raw_netlist = json.loads(Path(netlist_json_path).read_text(encoding="utf-8"))
        graph_rep = neon_circuit_graph.build_circuit_graph(raw_netlist)
        _write_json(graph_json_path, asdict(graph_rep))
        flow_summary["artifacts"]["circuit_graph_json"] = str(graph_json_path)
        flow_summary["graph_max_logic_depth"] = graph_rep.max_logic_depth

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
    parser.add_argument("--enable-synth-opt", action="store_true", help="Run synthesis recipe search (real Yosys/ABC by default).")
    parser.add_argument("--synth-mode", choices=("yosys", "surrogate"), default="yosys", help="Synthesis backend. Surrogate results are analytical estimates.")
    parser.add_argument("--synth-rtl", action="append", type=Path, default=[], help="RTL source for real synthesis. Repeat in dependency order.")
    parser.add_argument("--synth-liberty", default="", help="Liberty for real synthesis (auto-discovered if omitted).")
    parser.add_argument("--synth-iterations", type=int, default=12, help="Additional search trials after the synthesis seed recipes.")
    parser.add_argument("--enable-chiplet", action="store_true", help="Run multi-die chiplet/UCIe/thermal planner.")
    parser.add_argument("--enable-perfetto", action="store_true", help="Export Perfetto/Chrome timeline JSON.")
    parser.add_argument("--enable-overnight", action="store_true", help="Run bounded overnight DSE smoke archive.")
    parser.add_argument(
        "--enable-signoff",
        action="store_true",
        help="Include detailed signoff scorecard reporting (scorecard is always written).",
    )
    parser.add_argument("--vcd", type=Path, default=None, help="Optional VCD file for activity-based power.")
    parser.add_argument("--netlist-json", type=Path, default=None, help="Optional Yosys JSON for CircuitOps graph.")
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
            enable_synth_opt=args.enable_synth_opt,
            enable_chiplet=args.enable_chiplet,
            enable_perfetto=args.enable_perfetto,
            enable_overnight=args.enable_overnight,
            enable_signoff=args.enable_signoff,
            vcd_path=args.vcd,
            netlist_json_path=args.netlist_json,
            synth_mode=args.synth_mode,
            synth_rtl=tuple(args.synth_rtl),
            synth_liberty=args.synth_liberty,
            synth_iterations=args.synth_iterations,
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
    signoff = summary.get("signoff_summary") or {}
    if signoff:
        print(
            f"Signoff: {signoff.get('overall')} | pass={signoff.get('pass')} fail={signoff.get('fail')} "
            f"skipped={signoff.get('skipped')} missing={signoff.get('missing')} "
            f"| measurement_kind={signoff.get('measurement_kind')}"
        )
        if args.enable_signoff:
            for gate_id, status in (signoff.get("gates") or {}).items():
                print(f"  signoff gate {gate_id}: {status}")
    print(f"Summary: {summary['artifacts']['flow_summary_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
