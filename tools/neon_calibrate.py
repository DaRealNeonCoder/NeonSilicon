#!/usr/bin/env python3
"""Calibration and model-error reporting for cycle-level neonSim.

Implementation Sequence Step 5 from docs/WORKFLOW_ROADMAP.md:
Calibrates neonSim resource occupancy and stall counters against reduced RTL
runs (e.g. Verilator) and recorded MoE/KV traces, publishes model error by
workload, and fits multiplicative calibration factors (compute_scale,
stall_scale) to minimize squared relative error.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

try:
    from tools import neon_sim
except ImportError:
    import neon_sim  # type: ignore[no-redef]


DEFAULT_TOLERANCE_PCT = 15.0


@dataclass(frozen=True)
class WorkloadReference:
    """Reference cycle measurement from reduced RTL or recorded trace replay."""

    name: str
    config: neon_sim.SimConfig
    rtl_cycles: int
    rtl_stall_cycles: int | None = None
    source: str = "verilator_rtl"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"name must be a non-empty string, got {self.name!r}")
        if isinstance(self.config, dict):
            object.__setattr__(self, "config", neon_sim.SimConfig(**self.config))
        elif not isinstance(self.config, neon_sim.SimConfig):
            raise TypeError(
                f"config must be a SimConfig or dict, got {type(self.config).__name__}"
            )
        self.config.validate()
        if (
            isinstance(self.rtl_cycles, bool)
            or not isinstance(self.rtl_cycles, int)
            or self.rtl_cycles < 1
        ):
            raise ValueError(
                f"rtl_cycles must be a positive integer, got {self.rtl_cycles!r}"
            )
        if self.rtl_stall_cycles is not None:
            if (
                isinstance(self.rtl_stall_cycles, bool)
                or not isinstance(self.rtl_stall_cycles, int)
                or self.rtl_stall_cycles < 0
                or self.rtl_stall_cycles > self.rtl_cycles
            ):
                raise ValueError(
                    "rtl_stall_cycles must be an integer in [0, rtl_cycles] or None, "
                    f"got {self.rtl_stall_cycles!r}"
                )
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError(f"source must be a non-empty string, got {self.source!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "config": asdict(self.config),
            "rtl_cycles": self.rtl_cycles,
            "rtl_stall_cycles": self.rtl_stall_cycles,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkloadReference:
        if not isinstance(data, dict):
            raise ValueError(
                f"workload reference must be a dict, got {type(data).__name__}"
            )
        if "name" not in data:
            raise ValueError("workload reference missing required key 'name'")
        if "rtl_cycles" not in data:
            raise ValueError("workload reference missing required key 'rtl_cycles'")

        raw_cfg: Any = {}
        for key in ("config", "sim_config", "params", "sim_params"):
            if key in data:
                raw_cfg = data[key]
                break
        if not isinstance(raw_cfg, dict):
            raise ValueError(
                f"workload config must be a dict, got {type(raw_cfg).__name__}"
            )

        return cls(
            name=data["name"],
            config=neon_sim.SimConfig(**raw_cfg),
            rtl_cycles=data["rtl_cycles"],
            rtl_stall_cycles=data.get("rtl_stall_cycles"),
            source=data.get("source", "verilator_rtl"),
        )


def default_workload_references() -> list[WorkloadReference]:
    """Return the built-in 4-workload reduced-RTL and trace-replay suite."""
    reduced_base = {
        "layers": 2,
        "hidden": 256,
        "d_ff": 256,
        "experts": 8,
        "top_k": 2,
        "kv_heads": 4,
        "q_heads": 16,
        "head_dim": 32,
        "vocab_size": 4096,
        "tiles": 16,
        "simd_width": 16,
        "clock_ghz": 1.5,
        "seed": 42,
    }
    return [
        WorkloadReference(
            name="reduced_sram_single_stream",
            config=neon_sim.SimConfig(
                streams=1,
                context_len=128,
                memory_type="sram",
                kv_banks=8,
                multicast_groups=4,
                expert_skew=0.0,
                **reduced_base,
            ),
            rtl_cycles=1404,
            rtl_stall_cycles=362,
            source="verilator_rtl",
        ),
        WorkloadReference(
            name="reduced_sram_multistream_skewed",
            config=neon_sim.SimConfig(
                streams=16,
                context_len=256,
                memory_type="sram",
                kv_banks=4,
                multicast_groups=2,
                expert_skew=0.8,
                **reduced_base,
            ),
            rtl_cycles=23300,
            rtl_stall_cycles=4956,
            source="trace_replay",
        ),
        WorkloadReference(
            name="reduced_hbm_single_stream",
            config=neon_sim.SimConfig(
                streams=1,
                context_len=128,
                memory_type="hbm",
                kv_banks=8,
                multicast_groups=4,
                expert_skew=0.0,
                **reduced_base,
            ),
            rtl_cycles=2503,
            rtl_stall_cycles=1451,
            source="verilator_rtl",
        ),
        WorkloadReference(
            name="reduced_hbm_batched_decode",
            config=neon_sim.SimConfig(
                streams=32,
                context_len=512,
                memory_type="hbm",
                kv_banks=8,
                multicast_groups=4,
                expert_skew=0.5,
                **reduced_base,
            ),
            rtl_cycles=55300,
            rtl_stall_cycles=8704,
            source="trace_replay",
        ),
    ]


def load_references(path: str | Path) -> list[WorkloadReference]:
    """Load and validate a list of WorkloadReference entries from a JSON file."""
    src = Path(path)
    payload = json.loads(src.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        if "references" in payload:
            items = payload["references"]
        elif "workloads" in payload:
            items = payload["workloads"]
        else:
            raise ValueError(
                f"JSON object in {src} must contain 'references' or 'workloads'"
            )
    else:
        raise ValueError(f"expected JSON list or object in {src}, got {type(payload).__name__}")

    if not isinstance(items, list) or not items:
        raise ValueError(f"reference list in {src} must be non-empty")
    return [WorkloadReference.from_dict(item) for item in items]


def _validate_references(references: Sequence[WorkloadReference]) -> list[WorkloadReference]:
    refs = list(references)
    if not refs:
        raise ValueError("references must be non-empty")
    for idx, ref in enumerate(refs):
        if not isinstance(ref, WorkloadReference):
            raise TypeError(
                f"references[{idx}] must be WorkloadReference, got {type(ref).__name__}"
            )
    return refs


def _validate_nonneg_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return fval


def _simulate_all(
    refs: list[WorkloadReference],
) -> list[tuple[WorkloadReference, neon_sim.SimResult]]:
    return [(ref, neon_sim.simulate(ref.config)) for ref in refs]


def _score_simulated(
    sim_pairs: list[tuple[WorkloadReference, neon_sim.SimResult]],
    *,
    tolerance_pct: float,
    compute_scale: float,
    stall_scale: float,
) -> dict[str, Any]:
    workloads: list[dict[str, Any]] = []
    unscaled = compute_scale == 1.0 and stall_scale == 1.0

    for ref, sim_res in sim_pairs:
        pred_compute = sim_res.compute_cycles
        pred_stall = (
            sim_res.weight_stall_cycles
            + sim_res.multicast_stall_cycles
            + sim_res.kv_stall_cycles
            + sim_res.expert_imbalance_cycles
        )
        if unscaled:
            pred_total = sim_res.total_cycles
            scaled_compute = pred_compute
            scaled_stall = pred_stall
        else:
            pred_total = int(round(compute_scale * pred_compute + stall_scale * pred_stall))
            scaled_compute = int(round(compute_scale * pred_compute))
            scaled_stall = int(round(stall_scale * pred_stall))

        ref_cycles = ref.rtl_cycles
        signed_err = pred_total - ref_cycles
        abs_err = abs(signed_err)
        rel_err_pct = 100.0 * abs_err / ref_cycles
        signed_rel_err_pct = 100.0 * signed_err / ref_cycles
        within_tol = rel_err_pct <= tolerance_pct

        stall_abs_err: int | None = None
        stall_rel_err_pct: float | None = None
        if ref.rtl_stall_cycles is not None:
            stall_abs_err = abs(scaled_stall - ref.rtl_stall_cycles)
            if ref.rtl_stall_cycles > 0:
                stall_rel_err_pct = 100.0 * stall_abs_err / ref.rtl_stall_cycles
            elif scaled_stall == 0:
                stall_rel_err_pct = 0.0

        workloads.append(
            {
                "name": ref.name,
                "source": ref.source,
                "memory_type": ref.config.memory_type,
                "streams": ref.config.streams,
                "context_len": ref.config.context_len,
                "clock_ghz": ref.config.clock_ghz,
                "predicted_cycles": pred_total,
                "reference_cycles": ref_cycles,
                "signed_error_cycles": signed_err,
                "abs_error_cycles": abs_err,
                "rel_error_pct": rel_err_pct,
                "signed_rel_error_pct": signed_rel_err_pct,
                "within_tolerance": within_tol,
                "predicted_compute_cycles": scaled_compute,
                "predicted_stall_cycles": scaled_stall,
                "reference_stall_cycles": ref.rtl_stall_cycles,
                "stall_abs_error_cycles": stall_abs_err,
                "stall_rel_error_pct": stall_rel_err_pct,
                "breakdown": {
                    "compute_cycles": sim_res.compute_cycles,
                    "weight_stall_cycles": sim_res.weight_stall_cycles,
                    "multicast_stall_cycles": sim_res.multicast_stall_cycles,
                    "kv_stall_cycles": sim_res.kv_stall_cycles,
                    "expert_imbalance_cycles": sim_res.expert_imbalance_cycles,
                },
            }
        )

    rel_errors = [w["rel_error_pct"] for w in workloads]
    mape_pct = sum(rel_errors) / len(rel_errors)
    max_rel_error_pct = max(rel_errors)
    rmse_pct = math.sqrt(sum(err * err for err in rel_errors) / len(rel_errors))
    pass_count = sum(1 for w in workloads if w["within_tolerance"])

    return {
        "num_workloads": len(workloads),
        "tolerance_pct": tolerance_pct,
        "compute_scale": compute_scale,
        "stall_scale": stall_scale,
        "mape_pct": mape_pct,
        "max_rel_error_pct": max_rel_error_pct,
        "rmse_pct": rmse_pct,
        "pass_count": pass_count,
        "all_within_tolerance": pass_count == len(workloads),
        "area": "unknown",
        "cost": "unknown",
        "power": "unknown",
        "workloads": workloads,
    }


def calibrate_workloads(
    references: Sequence[WorkloadReference],
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
    compute_scale: float = 1.0,
    stall_scale: float = 1.0,
) -> dict[str, Any]:
    """Run neon_sim on each reference workload and report per-workload and aggregate error."""
    refs = _validate_references(references)
    tol = _validate_nonneg_float(tolerance_pct, "tolerance_pct")
    c_scale = _validate_nonneg_float(compute_scale, "compute_scale")
    s_scale = _validate_nonneg_float(stall_scale, "stall_scale")
    sim_pairs = _simulate_all(refs)
    return _score_simulated(
        sim_pairs,
        tolerance_pct=tol,
        compute_scale=c_scale,
        stall_scale=s_scale,
    )


def _solve_nonneg_2x2_rel_ls(
    xs: list[float],
    ys: list[float],
) -> tuple[float, float]:
    """Minimize sum((alpha * x_i + beta * y_i - 1)^2) for alpha >= 0, beta >= 0."""
    a11 = sum(x * x for x in xs)
    a12 = sum(x * y for x, y in zip(xs, ys))
    a22 = sum(y * y for y in ys)
    b1 = sum(xs)
    b2 = sum(ys)

    if a22 == 0.0:
        alpha = max(0.0, b1 / a11) if a11 > 0.0 else 1.0
        return alpha, 1.0
    if a11 == 0.0:
        beta = max(0.0, b2 / a22)
        return 1.0, beta

    det = a11 * a22 - a12 * a12
    if det <= 1e-12 * a11 * a22:
        # Rank-1 / collinear inputs: fit a single uniform scale factor.
        denom = a11 + 2.0 * a12 + a22
        scale = max(0.0, (b1 + b2) / denom) if denom > 0.0 else 1.0
        return scale, scale

    alpha = (a22 * b1 - a12 * b2) / det
    beta = (a11 * b2 - a12 * b1) / det
    if alpha >= 0.0 and beta >= 0.0:
        return alpha, beta

    # Boundary check for active non-negativity constraints.
    cand_a = (max(0.0, b1 / a11), 0.0)
    cand_b = (0.0, max(0.0, b2 / a22))

    def _loss(a: float, b: float) -> float:
        return sum((a * x + b * y - 1.0) ** 2 for x, y in zip(xs, ys))

    return cand_a if _loss(*cand_a) <= _loss(*cand_b) else cand_b


def fit_calibration_factors(
    references: Sequence[WorkloadReference],
    tolerance_pct: float = DEFAULT_TOLERANCE_PCT,
) -> dict[str, Any]:
    """Fit multiplicative (compute_scale, stall_scale) to minimize squared relative error."""
    refs = _validate_references(references)
    tol = _validate_nonneg_float(tolerance_pct, "tolerance_pct")
    sim_pairs = _simulate_all(refs)

    pre_report = _score_simulated(
        sim_pairs,
        tolerance_pct=tol,
        compute_scale=1.0,
        stall_scale=1.0,
    )

    xs: list[float] = []
    ys: list[float] = []
    for ref, sim_res in sim_pairs:
        pred_compute = sim_res.compute_cycles
        pred_stall = (
            sim_res.weight_stall_cycles
            + sim_res.multicast_stall_cycles
            + sim_res.kv_stall_cycles
            + sim_res.expert_imbalance_cycles
        )
        xs.append(pred_compute / ref.rtl_cycles)
        ys.append(pred_stall / ref.rtl_cycles)

    compute_scale, stall_scale = _solve_nonneg_2x2_rel_ls(xs, ys)
    post_report = _score_simulated(
        sim_pairs,
        tolerance_pct=tol,
        compute_scale=compute_scale,
        stall_scale=stall_scale,
    )

    return {
        "num_workloads": len(refs),
        "compute_scale": compute_scale,
        "stall_scale": stall_scale,
        "pre_calibration_mape_pct": pre_report["mape_pct"],
        "post_calibration_mape_pct": post_report["mape_pct"],
        "pre_calibration_max_rel_error_pct": pre_report["max_rel_error_pct"],
        "post_calibration_max_rel_error_pct": post_report["max_rel_error_pct"],
        "pre_calibration_rmse_pct": pre_report["rmse_pct"],
        "post_calibration_rmse_pct": post_report["rmse_pct"],
        "pre_calibration": pre_report,
        "post_calibration": post_report,
    }


def format_markdown_table(report: dict[str, Any]) -> str:
    """Render a calibration/error report as a GitHub-Flavored Markdown table."""
    target = report
    if "workloads" not in report and "post_calibration" in report:
        target = report["post_calibration"]

    workloads = target.get("workloads", [])
    lines = [
        "## neonSim Calibration Report",
        "",
        "| Workload | Source | Mem | Streams | Context | Clock (GHz) | Reference Cycles | Predicted Cycles | Abs Error | Rel Error (%) | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for w in workloads:
        status = "PASS" if w["within_tolerance"] else "FAIL"
        lines.append(
            f"| {w['name']} | {w['source']} | {str(w['memory_type']).upper()} | "
            f"{w['streams']} | {w['context_len']} | {w['clock_ghz']:g} | "
            f"{w['reference_cycles']:,} | {w['predicted_cycles']:,} | "
            f"{w['abs_error_cycles']:,} | {w['rel_error_pct']:.2f}% | {status} |"
        )

    lines.append("")
    lines.append(
        f"**Summary:** MAPE = {target['mape_pct']:.2f}% | "
        f"Max Rel Error = {target['max_rel_error_pct']:.2f}% | "
        f"Tolerance <= {target['tolerance_pct']:.1f}% "
        f"({target['pass_count']}/{target['num_workloads']} within tolerance)"
    )

    cal = report.get("calibration")
    if cal is None and "pre_calibration_mape_pct" in report:
        cal = report
    if cal is not None:
        lines.append(
            f"**Calibration Fit:** `compute_scale={cal['compute_scale']:.6f}`, "
            f"`stall_scale={cal['stall_scale']:.6f}` | "
            f"MAPE {cal['pre_calibration_mape_pct']:.2f}% -> {cal['post_calibration_mape_pct']:.2f}%"
        )

    lines.append(
        f"**Reporting:** Area: {target.get('area', 'unknown')} | "
        f"Cost: {target.get('cost', 'unknown')} | "
        f"Power: {target.get('power', 'unknown')}"
    )
    return "\n".join(lines) + "\n"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        default=None,
        help="Optional JSON file of WorkloadReference entries (defaults to built-in 4-workload suite)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE_PCT,
        help="Relative error tolerance percentage (default: 15.0)",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Optional path to write JSON calibration report",
    )
    parser.add_argument(
        "--md",
        dest="md_path",
        type=Path,
        default=None,
        help="Optional path to write Markdown calibration table",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    refs = load_references(args.input_path) if args.input_path is not None else default_workload_references()
    report = calibrate_workloads(refs, tolerance_pct=args.tolerance)
    fit = fit_calibration_factors(refs, tolerance_pct=args.tolerance)

    payload: dict[str, Any] = {
        **report,
        "calibration": {
            "compute_scale": fit["compute_scale"],
            "stall_scale": fit["stall_scale"],
            "pre_calibration_mape_pct": fit["pre_calibration_mape_pct"],
            "post_calibration_mape_pct": fit["post_calibration_mape_pct"],
            "pre_calibration_max_rel_error_pct": fit["pre_calibration_max_rel_error_pct"],
            "post_calibration_max_rel_error_pct": fit["post_calibration_max_rel_error_pct"],
            "pre_calibration_rmse_pct": fit["pre_calibration_rmse_pct"],
            "post_calibration_rmse_pct": fit["post_calibration_rmse_pct"],
            "post_calibration": fit["post_calibration"],
        },
    }
    md_text = format_markdown_table(payload)

    if args.json_path is not None:
        _write_text(
            args.json_path,
            json.dumps(payload, indent=2, allow_nan=False) + "\n",
        )
    if args.md_path is not None:
        _write_text(args.md_path, md_text)

    print(md_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
