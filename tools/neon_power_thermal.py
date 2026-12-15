#!/usr/bin/env python3
"""Activity-based power and electro-thermal analyzer for NeonBolt / NeonGrid.

Rank 9 modeling tool: combines cycle-level decode activity (from neon_sim.py
reports or direct workload parameters) with calibrated ASAP7 / Sky130 proxy
electrical parameters to solve the self-consistent electro-thermal fixed-point
loop and find the sustained clock frequency within TDP and Tj_max limits.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

try:
    from tools.neon_sim import (
        KV_BYTES_PER_ELEM,
        MACS_PER_TILE_CYCLE,
        MXFP4_BYTES_PER_ELEM,
        SimConfig,
        simulate,
    )
except ImportError:
    from neon_sim import (
        KV_BYTES_PER_ELEM,
        MACS_PER_TILE_CYCLE,
        MXFP4_BYTES_PER_ELEM,
        SimConfig,
        simulate,
    )


RUNAWAY_TEMP_C = 200.0


@dataclass(frozen=True)
class PowerPdkSpec:
    """Calibrated proxy PDK electrical, thermal, and area parameters."""

    name: str
    node_nm: int
    vdd_v: float
    c_tile_nf: float
    c_simd_lane_nf: float
    c_noc_per_tile_nf: float
    sram_read_pj_per_byte: float
    sram_write_pj_per_byte: float
    leakage_logic_mw_per_tile_25c: float
    leakage_sram_w_per_gb_25c: float
    beta_per_c: float
    tile_area_mm2: float
    sram_mbit_per_mm2: float


PDKS: dict[str, PowerPdkSpec] = {
    "asap7": PowerPdkSpec(
        name="asap7",
        node_nm=7,
        vdd_v=0.70,
        c_tile_nf=4.5,
        c_simd_lane_nf=1.0,
        c_noc_per_tile_nf=0.8,
        sram_read_pj_per_byte=6.0,
        sram_write_pj_per_byte=6.0 * 1.35,
        leakage_logic_mw_per_tile_25c=5.0,
        leakage_sram_w_per_gb_25c=0.09,
        beta_per_c=0.035,
        tile_area_mm2=1.8,
        sram_mbit_per_mm2=32.0,
    ),
    "sky130": PowerPdkSpec(
        name="sky130",
        node_nm=130,
        vdd_v=1.80,
        c_tile_nf=36.0,
        c_simd_lane_nf=8.0,
        c_noc_per_tile_nf=6.4,
        sram_read_pj_per_byte=120.0,
        sram_write_pj_per_byte=120.0 * 1.35,
        leakage_logic_mw_per_tile_25c=1.5,
        leakage_sram_w_per_gb_25c=0.04,
        beta_per_c=0.030,
        tile_area_mm2=35.0,
        sram_mbit_per_mm2=0.45,
    ),
}

# HBM3/3E proxy PHY + stack constants (used when memory_type == "hbm").
HBM_PHY_STATIC_W = 16.0
HBM_PJ_PER_BYTE = 30.0  # ~3.75 pJ/bit across PHY + DRAM stack


@dataclass(frozen=True)
class PowerThermalConfig:
    """Configuration for activity-based power and electro-thermal analysis."""

    pdk: str = "asap7"
    clock_ghz: float = 1.5
    streams: int = 64
    context_len: int = 2048
    memory_type: str = "sram"
    compute_util_pct: float | None = None
    die_area_mm2: float | None = None
    tdp_w: float = 300.0
    r_theta_ja: float = 0.25
    t_amb_c: float = 45.0
    t_j_max_c: float = 105.0
    alpha: float = 0.25
    seed: int = 42

    def validate(self) -> None:
        if self.pdk not in PDKS:
            raise ValueError(f"pdk must be one of {tuple(PDKS)}, got {self.pdk!r}")
        if self.memory_type not in ("sram", "hbm"):
            raise ValueError(f"memory_type must be 'sram' or 'hbm', got {self.memory_type!r}")
        for name, val in (("streams", self.streams), ("context_len", self.context_len)):
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        for name, val in (
            ("clock_ghz", self.clock_ghz),
            ("tdp_w", self.tdp_w),
            ("r_theta_ja", self.r_theta_ja),
            ("t_j_max_c", self.t_j_max_c),
            ("alpha", self.alpha),
        ):
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")
        if not math.isfinite(self.t_amb_c):
            raise ValueError(f"t_amb_c must be finite, got {self.t_amb_c!r}")
        if self.compute_util_pct is not None:
            if not math.isfinite(self.compute_util_pct) or not (0.0 < self.compute_util_pct <= 100.0):
                raise ValueError(
                    f"compute_util_pct must be in (0, 100], got {self.compute_util_pct!r}"
                )
        if self.die_area_mm2 is not None:
            if not math.isfinite(self.die_area_mm2) or self.die_area_mm2 <= 0.0:
                raise ValueError(f"die_area_mm2 must be finite and > 0, got {self.die_area_mm2!r}")


@dataclass(frozen=True)
class PowerThermalResult:
    """Electro-thermal power, temperature, efficiency, and sustained clock report."""

    model_kind: str
    pdk: str
    memory_type: str
    streams: int
    context_len: int
    clock_ghz: float
    sustained_clock_ghz: float
    thermal_throttled: bool
    thermal_runaway: bool
    compute_util_pct: float
    die_area_mm2: float
    aggregate_tok_s: float
    dynamic_logic_w: float
    sram_dynamic_w: float
    hbm_w: float
    leakage_w: float
    total_power_w: float
    power_density_w_per_mm2: float
    steady_state_tj_c: float
    energy_per_token_mj: float
    tok_per_s_per_w: float
    sustained_total_power_w: float
    sustained_tj_c: float
    solver_iterations: int
    p_leak_25c_w: float
    beta_per_c: float
    r_theta_ja: float
    t_amb_c: float
    t_j_max_c: float
    tdp_w: float
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_sim_json(path: Path) -> dict[str, Any]:
    """Load and validate a JSON report emitted by tools/neon_sim.py."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("sim-json must contain a JSON object")
    required = ("clock_ghz", "streams", "context_len", "memory_type", "compute_util_pct", "aggregate_tok_s")
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"sim-json missing required neon_sim fields: {missing}")
    return data


def _estimate_compute_cycles(sim_cfg: SimConfig) -> int:
    """Estimate compute-only cycles per decode step matching NeonSim accounting."""
    macs_per_cycle = sim_cfg.tiles * MACS_PER_TILE_CYCLE
    vec_lanes = sim_cfg.simd_width * max(1, sim_cfg.tiles // 16)
    q_dim = sim_cfg.q_heads * sim_cfg.head_dim
    kv_dim = sim_cfg.kv_heads * sim_cfg.head_dim
    norm_cycles = sim_cfg.streams * (13 + math.ceil(sim_cfg.hidden / vec_lanes))
    qkv_params = (q_dim + 2 * kv_dim) * sim_cfg.hidden
    qkv_compute = math.ceil((sim_cfg.streams * qkv_params) / macs_per_cycle) + 7
    rope_compute = sim_cfg.streams * (math.ceil(((q_dim + kv_dim) // 2) / vec_lanes) + 7)
    o_params = q_dim * sim_cfg.hidden
    o_compute = math.ceil((sim_cfg.streams * o_params) / macs_per_cycle) + 7
    res_norm_router = (
        sim_cfg.streams * math.ceil(sim_cfg.hidden / vec_lanes)
        + norm_cycles
        + sim_cfg.streams * (sim_cfg.experts + 4)
    )
    expert_params = 3 * sim_cfg.hidden * sim_cfg.d_ff
    expert_macs_mean = math.ceil((sim_cfg.streams * sim_cfg.top_k * expert_params) / macs_per_cycle)
    swiglu_cycles = sim_cfg.streams * sim_cfg.top_k * (math.ceil(sim_cfg.d_ff / vec_lanes) + 6)
    res_cycles = sim_cfg.streams * math.ceil(sim_cfg.hidden / vec_lanes)

    total = 0
    for layer in range(sim_cfg.layers):
        eff_ctx = min(sim_cfg.context_len, sim_cfg.sliding_window) if (layer % 2 == 0) else sim_cfg.context_len
        attn_macs = sim_cfg.streams * 2 * sim_cfg.q_heads * sim_cfg.head_dim * eff_ctx
        attn_compute = math.ceil(attn_macs / macs_per_cycle) + sim_cfg.streams * math.ceil(
            (sim_cfg.q_heads * eff_ctx) / vec_lanes
        )
        total += norm_cycles + qkv_compute + rope_compute + attn_compute + o_compute + res_norm_router
        total += expert_macs_mean + swiglu_cycles + res_cycles

    lm_params = sim_cfg.vocab_size * sim_cfg.hidden
    lm_compute = math.ceil((sim_cfg.streams * lm_params) / macs_per_cycle) + 7
    return total + norm_cycles + lm_compute


def _solve_electro_thermal(
    p_dyn_fixed_w: float,
    p_leak_25c_w: float,
    beta_per_c: float,
    r_theta_ja: float,
    t_amb_c: float,
    *,
    max_iter: int = 500,
    tol_c: float = 1e-6,
) -> tuple[float, float, float, bool, int]:
    """Solve T_j = T_amb + P_total(T_j) * R_theta_ja via fixed-point iteration."""
    if not math.isfinite(t_amb_c) or t_amb_c > RUNAWAY_TEMP_C:
        t_cap = min(t_amb_c, 1e6) if math.isfinite(t_amb_c) else RUNAWAY_TEMP_C + 1.0
        p_leak = p_leak_25c_w * math.exp(min(50.0, beta_per_c * (t_cap - 25.0)))
        return t_cap, p_leak, p_dyn_fixed_w + p_leak, True, 0

    t_j = t_amb_c
    p_leak = p_leak_25c_w * math.exp(min(50.0, beta_per_c * (t_j - 25.0)))
    p_total = p_dyn_fixed_w + p_leak

    for it in range(1, max_iter + 1):
        exponent = beta_per_c * (t_j - 25.0)
        if exponent > 50.0:
            p_leak = p_leak_25c_w * math.exp(50.0)
            return t_j, p_leak, p_dyn_fixed_w + p_leak, True, it

        p_leak = p_leak_25c_w * math.exp(exponent)
        p_total = p_dyn_fixed_w + p_leak
        t_next = t_amb_c + p_total * r_theta_ja

        if not math.isfinite(t_next) or t_next > RUNAWAY_TEMP_C:
            t_report = min(t_next, 1e6) if math.isfinite(t_next) else max(t_j, RUNAWAY_TEMP_C + 1.0)
            p_leak_rep = p_leak_25c_w * math.exp(min(50.0, beta_per_c * (t_report - 25.0)))
            return t_report, p_leak_rep, p_dyn_fixed_w + p_leak_rep, True, it

        if abs(t_next - t_j) <= tol_c:
            p_leak = p_leak_25c_w * math.exp(beta_per_c * (t_next - 25.0))
            p_total = p_dyn_fixed_w + p_leak
            return t_next, p_leak, p_total, False, it

        t_j = t_next

    # Did not converge within max_iter.
    p_leak = p_leak_25c_w * math.exp(min(50.0, beta_per_c * (t_j - 25.0)))
    return t_j, p_leak, p_dyn_fixed_w + p_leak, True, max_iter


def _step_memory_traffic(sim_cfg: SimConfig) -> tuple[float, float, float, float]:
    """Compute per-step SRAM read/write bytes, HBM bytes, and resident SRAM GB."""
    q_dim = sim_cfg.q_heads * sim_cfg.head_dim
    kv_dim = sim_cfg.kv_heads * sim_cfg.head_dim
    eff_experts = min(
        float(sim_cfg.experts),
        float(sim_cfg.streams * sim_cfg.top_k),
        sim_cfg.experts * (1.0 - (1.0 - sim_cfg.top_k / sim_cfg.experts) ** sim_cfg.streams),
    )

    layer_qkv_o = (2 * q_dim + 2 * kv_dim) * sim_cfg.hidden
    expert_params = 3 * sim_cfg.hidden * sim_cfg.d_ff
    active_weight_params = sim_cfg.layers * (layer_qkv_o + eff_experts * expert_params) + (
        sim_cfg.vocab_size * sim_cfg.hidden
    )
    total_weight_params = sim_cfg.layers * (layer_qkv_o + sim_cfg.experts * expert_params) + (
        sim_cfg.vocab_size * sim_cfg.hidden
    )
    active_weight_bytes = active_weight_params * MXFP4_BYTES_PER_ELEM
    total_weight_bytes = total_weight_params * MXFP4_BYTES_PER_ELEM

    kv_row_bytes = 2 * sim_cfg.kv_heads * sim_cfg.head_dim * KV_BYTES_PER_ELEM
    kv_read_bytes = 0.0
    kv_resident_bytes = 0.0
    for layer in range(sim_cfg.layers):
        eff_ctx = min(sim_cfg.context_len, sim_cfg.sliding_window) if (layer % 2 == 0) else sim_cfg.context_len
        kv_read_bytes += sim_cfg.streams * (eff_ctx + 1) * kv_row_bytes
        kv_resident_bytes += sim_cfg.streams * max(1, eff_ctx) * kv_row_bytes

    kv_write_bytes = sim_cfg.layers * sim_cfg.streams * kv_row_bytes
    act_bytes = sim_cfg.layers * sim_cfg.streams * (
        sim_cfg.hidden * 2.0 + q_dim * 2.0 + sim_cfg.top_k * sim_cfg.d_ff * 2.0
    )

    if sim_cfg.memory_type == "sram":
        sram_read_bytes = active_weight_bytes + kv_read_bytes + act_bytes
        sram_write_bytes = kv_write_bytes + act_bytes
        hbm_bytes = 0.0
        sram_gb = (total_weight_bytes + kv_resident_bytes) / 1e9 + 0.10
    else:
        # On-chip SRAM acts as staging/scratchpad (~100 MB) while weights & KV stream from HBM.
        staging_bytes = 0.05 * (active_weight_bytes + kv_read_bytes)
        sram_read_bytes = staging_bytes + act_bytes
        sram_write_bytes = staging_bytes + act_bytes
        hbm_bytes = active_weight_bytes + kv_read_bytes + kv_write_bytes
        sram_gb = 0.10

    return sram_read_bytes, sram_write_bytes, hbm_bytes, sram_gb


def _build_sim_config(cfg: PowerThermalConfig, sim_data: dict[str, Any] | None) -> SimConfig:
    raw_cfg = dict(sim_data.get("config", {})) if sim_data else {}
    raw_cfg.update(
        streams=cfg.streams,
        context_len=cfg.context_len,
        clock_ghz=cfg.clock_ghz,
        memory_type=cfg.memory_type,
        seed=raw_cfg.get("seed", cfg.seed),
    )
    return SimConfig(**raw_cfg)


def analyze(
    config: PowerThermalConfig | None = None,
    *,
    sim_data: dict[str, Any] | None = None,
    **overrides: Any,
) -> PowerThermalResult:
    """Run activity-based power and electro-thermal analysis."""
    if config is None:
        cfg = PowerThermalConfig(**overrides)
    elif overrides:
        data = asdict(config)
        data.update(overrides)
        cfg = PowerThermalConfig(**data)
    else:
        cfg = config
    cfg.validate()

    pdk = PDKS[cfg.pdk]
    sim_cfg = _build_sim_config(cfg, sim_data)
    sim_cfg.validate()

    # Determine compute utilization and aggregate throughput at cfg.clock_ghz.
    can_reuse_sim = (
        sim_data is not None
        and int(sim_data["streams"]) == cfg.streams
        and int(sim_data["context_len"]) == cfg.context_len
        and str(sim_data["memory_type"]) == cfg.memory_type
    )
    if can_reuse_sim:
        sim_clock = float(sim_data["clock_ghz"])
        sim_util = float(sim_data["compute_util_pct"])
        sim_tok_s = float(sim_data["aggregate_tok_s"]) * (cfg.clock_ghz / sim_clock)
        if cfg.compute_util_pct is None:
            compute_util_pct = sim_util
            aggregate_tok_s = sim_tok_s
        else:
            compute_util_pct = cfg.compute_util_pct
            aggregate_tok_s = sim_tok_s * (compute_util_pct / sim_util)
    elif cfg.compute_util_pct is None:
        sim_res = simulate(sim_cfg)
        compute_util_pct = sim_res.compute_util_pct
        aggregate_tok_s = sim_res.aggregate_tok_s
    else:
        compute_util_pct = cfg.compute_util_pct
        compute_cycles = _estimate_compute_cycles(sim_cfg)
        total_cycles = compute_cycles / (compute_util_pct / 100.0)
        aggregate_tok_s = cfg.streams * (cfg.clock_ghz * 1e9) / total_cycles

    compute_util = compute_util_pct / 100.0
    vec_lanes = sim_cfg.simd_width * max(1, sim_cfg.tiles // 16)
    c_eff_f = (
        sim_cfg.tiles * pdk.c_tile_nf
        + vec_lanes * pdk.c_simd_lane_nf
        + sim_cfg.tiles * pdk.c_noc_per_tile_nf
    ) * 1e-9

    sram_read_b, sram_write_b, hbm_b, sram_gb = _step_memory_traffic(sim_cfg)
    die_area_mm2 = (
        cfg.die_area_mm2
        if cfg.die_area_mm2 is not None
        else (sim_cfg.tiles * pdk.tile_area_mm2 + (sram_gb * 8000.0) / pdk.sram_mbit_per_mm2)
    )

    p_leak_25c_w = (
        sim_cfg.tiles * pdk.leakage_logic_mw_per_tile_25c * 1e-3
        + sram_gb * pdk.leakage_sram_w_per_gb_25c
    )

    # Energy per step (J) for SRAM and active HBM transfers, independent of clock.
    sram_step_j = (
        sram_read_b * pdk.sram_read_pj_per_byte + sram_write_b * pdk.sram_write_pj_per_byte
    ) * 1e-12
    hbm_step_j = (hbm_b * HBM_PJ_PER_BYTE) * 1e-12 if cfg.memory_type == "hbm" else 0.0
    hbm_static_w = HBM_PHY_STATIC_W if cfg.memory_type == "hbm" else 0.0
    step_rate_at_target = aggregate_tok_s / cfg.streams

    def evaluate_at_clock(f_ghz: float) -> tuple[float, float, float, float, float, float, bool, int]:
        scale = f_ghz / cfg.clock_ghz
        dyn_logic = compute_util * cfg.alpha * c_eff_f * (pdk.vdd_v ** 2) * (f_ghz * 1e9)
        step_rate = step_rate_at_target * scale
        sram_dyn = step_rate * sram_step_j
        hbm_pwr = hbm_static_w + step_rate * hbm_step_j
        p_fixed = dyn_logic + sram_dyn + hbm_pwr
        t_j, p_leak, p_tot, runaway, iters = _solve_electro_thermal(
            p_fixed, p_leak_25c_w, pdk.beta_per_c, cfg.r_theta_ja, cfg.t_amb_c
        )
        return dyn_logic, sram_dyn, hbm_pwr, p_leak, p_tot, t_j, runaway, iters

    dyn_logic_w, sram_dyn_w, hbm_w, leakage_w, total_power_w, tj_c, runaway, iters = evaluate_at_clock(
        cfg.clock_ghz
    )

    def is_feasible(eval_tuple: tuple[float, float, float, float, float, float, bool, int]) -> bool:
        _, _, _, _, p_tot, t_j, is_runaway, _ = eval_tuple
        return (not is_runaway) and (t_j <= cfg.t_j_max_c) and (p_tot <= cfg.tdp_w)

    if is_feasible((dyn_logic_w, sram_dyn_w, hbm_w, leakage_w, total_power_w, tj_c, runaway, iters)):
        sustained_clock_ghz = cfg.clock_ghz
        sustained_total_power_w = total_power_w
        sustained_tj_c = tj_c
        thermal_throttled = False
    else:
        thermal_throttled = True
        zero_eval = evaluate_at_clock(0.0)
        if not is_feasible(zero_eval):
            sustained_clock_ghz = 0.0
            sustained_total_power_w = zero_eval[4]
            sustained_tj_c = zero_eval[5]
        else:
            lo = 0.0
            hi = cfg.clock_ghz
            best_eval = zero_eval
            for _ in range(52):
                mid = 0.5 * (lo + hi)
                mid_eval = evaluate_at_clock(mid)
                if is_feasible(mid_eval):
                    lo = mid
                    best_eval = mid_eval
                else:
                    hi = mid
            sustained_clock_ghz = lo
            sustained_total_power_w = best_eval[4]
            sustained_tj_c = best_eval[5]

    power_density = total_power_w / die_area_mm2
    energy_per_token_mj = (total_power_w / aggregate_tok_s) * 1000.0
    tok_per_s_per_w = aggregate_tok_s / total_power_w

    return PowerThermalResult(
        model_kind="proxy_electro_thermal",
        pdk=cfg.pdk,
        memory_type=cfg.memory_type,
        streams=cfg.streams,
        context_len=cfg.context_len,
        clock_ghz=cfg.clock_ghz,
        sustained_clock_ghz=sustained_clock_ghz,
        thermal_throttled=thermal_throttled,
        thermal_runaway=runaway,
        compute_util_pct=compute_util_pct,
        die_area_mm2=die_area_mm2,
        aggregate_tok_s=aggregate_tok_s,
        dynamic_logic_w=dyn_logic_w,
        sram_dynamic_w=sram_dyn_w,
        hbm_w=hbm_w,
        leakage_w=leakage_w,
        total_power_w=total_power_w,
        power_density_w_per_mm2=power_density,
        steady_state_tj_c=tj_c,
        energy_per_token_mj=energy_per_token_mj,
        tok_per_s_per_w=tok_per_s_per_w,
        sustained_total_power_w=sustained_total_power_w,
        sustained_tj_c=sustained_tj_c,
        solver_iterations=iters,
        p_leak_25c_w=p_leak_25c_w,
        beta_per_c=pdk.beta_per_c,
        r_theta_ja=cfg.r_theta_ja,
        t_amb_c=cfg.t_amb_c,
        t_j_max_c=cfg.t_j_max_c,
        tdp_w=cfg.tdp_w,
        alpha=cfg.alpha,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-json", type=Path, help="Optional JSON report from tools/neon_sim.py")
    p.add_argument("--pdk", choices=tuple(PDKS), default="asap7", help="Target proxy PDK")
    p.add_argument("--clock-ghz", type=float, default=None, help="Target clock frequency in GHz")
    p.add_argument("--streams", type=int, default=None, help="Concurrent streams/agents")
    p.add_argument("--context", dest="context_len", type=int, default=None, help="Context length in tokens")
    p.add_argument("--memory", dest="memory_type", choices=("sram", "hbm"), default=None)
    p.add_argument("--compute-util-pct", type=float, default=None, help="Override compute utilization %%")
    p.add_argument("--die-area-mm2", type=float, default=None, help="Override die area in mm^2")
    p.add_argument("--tdp-w", type=float, default=300.0, help="Package TDP limit in Watts")
    p.add_argument("--r-theta-ja", type=float, default=0.25, help="Junction-to-ambient thermal resistance (C/W)")
    p.add_argument("--t-amb-c", type=float, default=45.0, help="Ambient temperature in Celsius")
    p.add_argument("--t-j-max-c", type=float, default=105.0, help="Maximum allowed junction temperature (C)")
    p.add_argument("--alpha", type=float, default=0.25, help="Logic switching activity factor")
    p.add_argument("--json", dest="json_path", type=Path, help="Optional path to write JSON report")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    sim_data = load_sim_json(args.sim_json) if args.sim_json is not None else None

    clock_ghz = args.clock_ghz if args.clock_ghz is not None else (float(sim_data["clock_ghz"]) if sim_data else 1.5)
    streams = args.streams if args.streams is not None else (int(sim_data["streams"]) if sim_data else 64)
    context_len = (
        args.context_len if args.context_len is not None else (int(sim_data["context_len"]) if sim_data else 2048)
    )
    memory_type = (
        args.memory_type if args.memory_type is not None else (str(sim_data["memory_type"]) if sim_data else "sram")
    )

    cfg = PowerThermalConfig(
        pdk=args.pdk,
        clock_ghz=clock_ghz,
        streams=streams,
        context_len=context_len,
        memory_type=memory_type,
        compute_util_pct=args.compute_util_pct,
        die_area_mm2=args.die_area_mm2,
        tdp_w=args.tdp_w,
        r_theta_ja=args.r_theta_ja,
        t_amb_c=args.t_amb_c,
        t_j_max_c=args.t_j_max_c,
        alpha=args.alpha,
    )
    res = analyze(cfg, sim_data=sim_data)
    payload = res.to_dict()

    if args.json_path is not None:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(
        f"neonPowerThermal ({res.model_kind}) | {res.pdk.upper()} | {res.memory_type.upper()} | "
        f"context {res.context_len} | streams {res.streams} | {res.clock_ghz:g} GHz"
    )
    print(
        f"Power: {res.total_power_w:.2f} W (logic={res.dynamic_logic_w:.2f} W, "
        f"sram={res.sram_dynamic_w:.2f} W, hbm={res.hbm_w:.2f} W, leak={res.leakage_w:.2f} W) | "
        f"density={res.power_density_w_per_mm2:.4f} W/mm^2"
    )
    print(
        f"Thermal: Tj={res.steady_state_tj_c:.2f} C | sustained={res.sustained_clock_ghz:.4f} GHz | "
        f"throttled={res.thermal_throttled} | runaway={res.thermal_runaway}"
    )
    print(
        f"Efficiency: {res.energy_per_token_mj:.3f} mJ/tok | {res.tok_per_s_per_w:.2f} tok/s/W"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
