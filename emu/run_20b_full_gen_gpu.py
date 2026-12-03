"""Full 24-layer openai/gpt-oss-20b token generation & logit verification:
Exact NeonSilicon ASIC Hardware Contracts vs Standard BF16/FP32 Reference.

Runs natively on a headless Colab A100 (or L4/H100) GPU using the real 3-shard
MXFP4 HuggingFace checkpoint (`openai/gpt-oss-20b`, ~13.8 GB VRAM):

Hardware-contract path (`mode="asic"`):
  - MoE Experts (all 24 layers, gate_up_proj + down_proj):
      Bit-exact Triton CUDA `_neon_mxdot_gemv_kernel` (0-bit mismatch vs `tt_um_neon_mxdot`
      SKY130 routed gate-level netlist & `mxdot_model.py` SPEC §2.3!)
  - RMSNorm (all 49 norms: 24x input + 24x post_attn + final):
      8-bit LUT + 2-iteration Newton-Raphson rsqrt (`hw_rmsnorm` / `rmsnorm_lut.sv` contract)
  - Clamped SwiGLU (all 24 layers x 4 active experts):
      64-segment PWL sigmoid ROM on [0, 10], alpha=1.702, limit=7.0 (`hw_gpt_oss_swiglu` / `swiglu_pwl64.sv` contract)
  - MoE Router Top-4 of 32 (all 24 layers):
      Deterministic index tie-breaking Top-4 + softmax (`router_top4.sv` contract)
  - Attention (all 24 layers, alternating 128-token sliding window & full attention):
      Single-pass Online Softmax with learned per-head attention sinks (`hw_online_softmax_with_sink` contract)

Reference path (`mode="ref"`):
  - Standard dequantized BF16/FP32 MXFP4 weights (exact E2M1 * 2^(E-127) matmul in FP32)
  - Standard exact FP32 RMSNorm, exact FP32 Clamped SwiGLU, exact FP32 Softmax w/ Sinks, standard Top-4 Router

Compares:
  1. Layer-by-layer (layers 0..23) hidden state cosine similarity, rel-RMSE, and MoE Top-4 expert match rate
  2. Next-token logit cosine similarity, max abs diff, KL divergence, Top-1 & Top-5 agreement
  3. Multi-prompt greedy token generation (32 tokens per prompt) showing exact generated text side-by-side!
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

for pkg in ("huggingface_hub", "safetensors", "transformers", "tiktoken"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoTokenizer

EMU_DIR = "/content/neonsilicon_emu"
if os.path.exists(EMU_DIR):
    sys.path.insert(0, EMU_DIR)
else:
    HERE = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.dirname(HERE)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "neon_mxdot", "model"))

from gpt_oss_asic_emu import HAS_TRITON, neon_mxdot_gemv_gpu

assert torch.cuda.is_available(), "CUDA GPU required!"
assert HAS_TRITON, "Triton required!"
DEVICE = torch.device("cuda")
props = torch.cuda.get_device_properties(0)
print(f"=== GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | SM {props.major}.{props.minor} ===")

# ---------------------------------------------------------------------------
# GPU implementations of exact NeonSilicon ASIC hardware contracts
# (bit-identical to emu/gpt_oss_asic_emu.py CPU functions, running fast on CUDA)
# ---------------------------------------------------------------------------

E2M1_TABLE_F32 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
    device=DEVICE,
)

# Precompute 64-segment PWL sigmoid ROM on [0, 10] (matches hw_sigmoid_pwl & swiglu_pwl64.sv)
_PWL_SEG = 64
_PWL_HALF_RANGE = 10.0
_PWL_STEP = _PWL_HALF_RANGE / _PWL_SEG
_PWL_KNOTS = torch.linspace(0.0, _PWL_HALF_RANGE, _PWL_SEG + 1, dtype=torch.float32, device=DEVICE)
_PWL_VALS = torch.sigmoid(_PWL_KNOTS)
_PWL_SLOPES = (_PWL_VALS[1:] - _PWL_VALS[:-1]) / (_PWL_KNOTS[1:] - _PWL_KNOTS[:-1])

# Precompute 256-entry 8-bit rsqrt ROM (matches hw_rsqrt_lut_newton & rmsnorm_lut.sv)
_LUT_IDX = torch.arange(128, dtype=torch.float32, device=DEVICE)
_LUT_EVEN = torch.rsqrt(1.0 + (_LUT_IDX + 0.5) / 128.0).to(torch.float32)  # [1, 2)
_LUT_ODD = torch.rsqrt(2.0 * (1.0 + (_LUT_IDX + 0.5) / 128.0)).to(torch.float32)  # [2, 4)
_RSQRT_LUT = torch.cat([_LUT_EVEN, _LUT_ODD], dim=0)  # 256 entries: {odd_exp, m[22:16]}


def gpu_hw_rsqrt_lut_newton(x: torch.Tensor, newton_iters: int = 2) -> torch.Tensor:
    """8-bit LUT (256-entry ROM) + 2-Newton FP32 rsqrt (exact hardware contract)."""
    x32 = x.to(torch.float32).contiguous()
    u = x32.view(torch.int32)
    exp_biased = ((u >> 23) & 0xFF)
    exp_unbiased = exp_biased - 127
    odd_exp = exp_unbiased & 1
    half_exp = (exp_unbiased - odd_exp) >> 1
    m_idx = (u >> 16) & 0x7F
    lut_addr = (odd_exp << 7) | m_idx
    y = _RSQRT_LUT[lut_addr] * torch.exp2((-half_exp).to(torch.float32))
    half_x = 0.5 * x32
    for _ in range(newton_iters):
        y = y * (1.5 - half_x * y * y)
    return y


def gpu_hw_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5, asic: bool = True) -> torch.Tensor:
    x32 = x.to(torch.float32)
    var = (x32 * x32).mean(dim=-1, keepdim=True)
    if asic:
        inv_rms = gpu_hw_rsqrt_lut_newton(var + eps, newton_iters=2)
    else:
        inv_rms = torch.rsqrt(var + eps)
    return x32 * inv_rms * weight.to(torch.float32)


def gpu_hw_swiglu(gate_up: torch.Tensor, alpha: float = 1.702, limit: float = 7.0, asic: bool = True) -> torch.Tensor:
    g = gate_up[..., 0::2].to(torch.float32).clamp(max=limit)
    u = gate_up[..., 1::2].to(torch.float32).clamp(min=-limit, max=limit)
    if asic:
        z = alpha * g
        abs_z = z.abs()
        idx = torch.floor(abs_z / _PWL_STEP).to(torch.int64).clamp(0, _PWL_SEG - 1)
        dx = torch.minimum(abs_z, torch.tensor(_PWL_HALF_RANGE, dtype=torch.float32, device=z.device)) - _PWL_KNOTS[idx]
        sig_pos = torch.where(abs_z >= _PWL_HALF_RANGE, torch.ones_like(z), _PWL_VALS[idx] + _PWL_SLOPES[idx] * dx)
        sig = torch.where(z >= 0, sig_pos, 1.0 - sig_pos)
    else:
        sig = torch.sigmoid(alpha * g)
    return (u + 1.0) * g * sig


def gpu_dequant_mxfp4_expert(blocks_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    """Exact dequantization of HF MXFP4 expert matrix [N, nb, 16] + [N, nb] -> float32 [N, nb*32]."""
    n, nb, _ = blocks_u8.shape
    lo = E2M1_TABLE_F32[(blocks_u8 & 0x0F).to(torch.int64)]
    hi = E2M1_TABLE_F32[((blocks_u8 >> 4) & 0x0F).to(torch.int64)]
    w = torch.stack([lo, hi], dim=-1).reshape(n, nb, 32)
    # E8M0 scale = 2^(E - 127); scales_u8 is uint8
    exp = (scales_u8.to(torch.int32) - 127).to(torch.float32)
    scale = torch.exp2(exp).unsqueeze(-1)
    return (w * scale).reshape(n, nb * 32)


def gpu_hw_router_top4(logits: torch.Tensor, asic: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-4 of 32 MoE router with deterministic lower-index tie-breaking (router_top4.sv contract)."""
    x = logits.to(torch.float32)  # [T, 32]
    if asic:
        # Stable descending sort by value (matches router_top4.sv order-preserving bit transform)
        idx = torch.argsort(-x, dim=-1, stable=True)[:, :4]
        vals = torch.gather(x, -1, idx)
    else:
        vals, idx = torch.topk(x, 4, dim=-1)
    weights = F.softmax(vals, dim=-1)
    return idx, weights


def gpu_online_softmax_attn_with_sink(
    q: torch.Tensor,        # [H_q, T_q, D]
    k: torch.Tensor,        # [H_kv, T_k, D]
    v: torch.Tensor,        # [H_kv, T_k, D]
    sinks: torch.Tensor,    # [H_q]
    q_pos_start: int,
    sliding_window: int | None,
    asic: bool = True,
) -> torch.Tensor:
    """Attention with learned per-head sinks, alternating sliding-window / full causal mask."""
    hq, tq, d = q.shape
    hkv, tk, _ = k.shape
    n_rep = hq // hkv
    k_rep = k[:, None, :, :].expand(hkv, n_rep, tk, d).reshape(hq, tk, d)
    v_rep = v[:, None, :, :].expand(hkv, n_rep, tk, d).reshape(hq, tk, d)

    scale = 1.0 / math.sqrt(d)
    scores = torch.matmul(q.to(torch.float32), k_rep.to(torch.float32).transpose(-2, -1)) * scale  # [H_q, T_q, T_k]

    # Build causal + optional sliding-window mask
    q_pos = torch.arange(q_pos_start, q_pos_start + tq, device=q.device)[:, None]
    k_pos = torch.arange(0, tk, device=q.device)[None, :]
    valid = k_pos <= q_pos
    if sliding_window is not None:
        valid = valid & ((q_pos - k_pos) < sliding_window)

    if not asic:
        scores = scores.masked_fill(~valid[None, :, :], float("-inf"))
        sink_col = sinks.to(torch.float32).view(hq, 1, 1).expand(hq, tq, 1)
        comb = torch.cat([scores, sink_col], dim=-1)
        comb = comb - comb.max(dim=-1, keepdim=True).values
        probs = F.softmax(comb, dim=-1)[..., :-1]
        out = torch.matmul(probs, v_rep.to(torch.float32))
        return out  # [H_q, T_q, D]
    else:
        # Exact single-pass FlashAttention-style online softmax with sink initialization
        # m_0 = sink_logit, l_0 = 1.0, acc_0 = 0
        m = sinks.to(torch.float32).view(hq, 1).expand(hq, tq).clone()
        l = torch.ones((hq, tq), dtype=torch.float32, device=q.device)
        acc = torch.zeros((hq, tq, d), dtype=torch.float32, device=q.device)
        v32 = v_rep.to(torch.float32)
        for t in range(tk):
            mask_t = valid[:, t][None, :]  # [1, T_q]
            st = scores[:, :, t]
            st_masked = torch.where(mask_t, st, torch.full_like(st, -1e30))
            m_new = torch.where(mask_t, torch.maximum(m, st_masked), m)
            scale_old = torch.exp(m - m_new)
            w_t = torch.where(mask_t, torch.exp(st_masked - m_new), torch.zeros_like(st))
            l = l * scale_old + w_t
            acc = acc * scale_old.unsqueeze(-1) + w_t.unsqueeze(-1) * v32[:, t, :].unsqueeze(1)
            m = m_new
        return acc / l.unsqueeze(-1)


# ---------------------------------------------------------------------------
# YaRN RoPE (exact match to HuggingFace GptOssRotaryEmbedding)
# ---------------------------------------------------------------------------

def build_yarn_rope(cfg: dict) -> tuple[torch.Tensor, float]:
    dim = cfg["head_dim"]
    base = float(cfg["rope_theta"])
    rs = cfg["rope_scaling"]
    factor = float(rs["factor"])
    orig_max = float(rs["original_max_position_embeddings"])
    beta_fast = float(rs["beta_fast"])
    beta_slow = float(rs["beta_slow"])
    truncate = bool(rs.get("truncate", False))

    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)

    def find_correction_dim(num_rotations):
        return (dim * math.log(orig_max / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    low = find_correction_dim(beta_fast)
    high = find_correction_dim(beta_slow)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    low = max(low, 0.0)
    high = min(high, float(dim - 1))
    if low == high:
        high += 0.001

    linear_func = (torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)
    ramp_func = torch.clamp(linear_func, 0.0, 1.0)
    inv_freq_extrapolation_factor = 1.0 - ramp_func
    inv_freq = inv_freq_interpolation * (1.0 - inv_freq_extrapolation_factor) + inv_freq_extrapolation * inv_freq_extrapolation_factor

    attention_scaling = 0.1 * math.log(factor) + 1.0
    return inv_freq.to(DEVICE), attention_scaling


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [H, T, D], cos/sin: [1, T, D/2]
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


# ---------------------------------------------------------------------------
# Load all 24 layers of openai/gpt-oss-20b onto GPU in native MXFP4
# ---------------------------------------------------------------------------

MODEL_ID = "openai/gpt-oss-20b"
t_load0 = time.perf_counter()
print(f"\n=== Downloading & loading {MODEL_ID} (all 3 shards, 24 layers) ===")
cfg_path = hf_hub_download(MODEL_ID, "config.json")
with open(cfg_path) as f:
    CFG = json.load(f)
idx_path = hf_hub_download(MODEL_ID, "model.safetensors.index.json")
with open(idx_path) as f:
    WMAP = json.load(f)["weight_map"]

shards = sorted(set(WMAP.values()))
local_shards = {}
for s in shards:
    t0 = time.perf_counter()
    local_shards[s] = hf_hub_download(MODEL_ID, s)
    print(f"  Cached {s} ({time.perf_counter() - t0:.1f}s)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# Open all shard handles and move weights to GPU (native MXFP4 uint8 + BF16 dense)
print("Loading tensors to CUDA...")
weights: dict[str, torch.Tensor] = {}
for s, path in local_shards.items():
    with safe_open(path, framework="pt", device="cuda") as f:
        for k in f.keys():
            weights[k] = f.get_tensor(k)

torch.cuda.synchronize()
vram_gb = torch.cuda.memory_allocated() / 1e9
print(f"Loaded {len(weights)} tensors across 24 layers in {time.perf_counter() - t_load0:.1f}s | VRAM used: {vram_gb:.2f} GB")

INV_FREQ, ATTN_SCALE = build_yarn_rope(CFG)
NUM_LAYERS = CFG["num_hidden_layers"]
H_Q = CFG["num_attention_heads"]
H_KV = CFG["num_key_value_heads"]
HEAD_DIM = CFG["head_dim"]
EPS = float(CFG["rms_norm_eps"])
SWIGLU_LIMIT = float(CFG["swiglu_limit"])
SLIDING_WINDOW = int(CFG["sliding_window"])
LAYER_TYPES = CFG["layer_types"]


class KVCache:
    def __init__(self, num_layers: int):
        self.k: list[torch.Tensor | None] = [None] * num_layers
        self.v: list[torch.Tensor | None] = [None] * num_layers

    def update(self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k[layer] is None:
            self.k[layer] = k_new
            self.v[layer] = v_new
        else:
            self.k[layer] = torch.cat([self.k[layer], k_new], dim=1)
            self.v[layer] = torch.cat([self.v[layer], v_new], dim=1)
        return self.k[layer], self.v[layer]


@torch.no_grad()
def forward_step(
    token_ids: list[int],
    cache: KVCache,
    pos_start: int,
    asic: bool,
    record_stats: dict | None = None,
) -> torch.Tensor:
    """Run all 24 layers for a sequence of tokens (prefill T>1 or decode T=1).
    Returns FP32 logits [vocab_size] for the last token.
    """
    ids_t = torch.tensor(token_ids, dtype=torch.long, device=DEVICE)
    h = F.embedding(ids_t, weights["model.embed_tokens.weight"]).to(torch.float32)  # [T, 2880]
    T = h.shape[0]

    positions = torch.arange(pos_start, pos_start + T, dtype=torch.float32, device=DEVICE)
    freqs = positions[:, None] * INV_FREQ[None, :]  # [T, 32]
    cos = (torch.cos(freqs) * ATTN_SCALE).unsqueeze(0)  # [1, T, 32]
    sin = (torch.sin(freqs) * ATTN_SCALE).unsqueeze(0)  # [1, T, 32]

    for L in range(NUM_LAYERS):
        pfx = f"model.layers.{L}"
        # 1. Input RMSNorm
        h_norm = gpu_hw_rmsnorm(h, weights[f"{pfx}.input_layernorm.weight"], eps=EPS, asic=asic)

        # 2. Self-Attention with YaRN RoPE + learned sinks + alternating sliding window
        q = F.linear(h_norm, weights[f"{pfx}.self_attn.q_proj.weight"].float(), weights[f"{pfx}.self_attn.q_proj.bias"].float())
        k = F.linear(h_norm, weights[f"{pfx}.self_attn.k_proj.weight"].float(), weights[f"{pfx}.self_attn.k_proj.bias"].float())
        v = F.linear(h_norm, weights[f"{pfx}.self_attn.v_proj.weight"].float(), weights[f"{pfx}.self_attn.v_proj.bias"].float())
        q = q.view(T, H_Q, HEAD_DIM).transpose(0, 1)    # [64, T, 64]
        k = k.view(T, H_KV, HEAD_DIM).transpose(0, 1)   # [8, T, 64]
        v = v.view(T, H_KV, HEAD_DIM).transpose(0, 1)   # [8, T, 64]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k_all, v_all = cache.update(L, k, v)

        sw = SLIDING_WINDOW if LAYER_TYPES[L] == "sliding_attention" else None
        attn_out = gpu_online_softmax_attn_with_sink(
            q, k_all, v_all, weights[f"{pfx}.self_attn.sinks"],
            q_pos_start=pos_start, sliding_window=sw, asic=asic,
        )  # [64, T, 64]
        attn_out = attn_out.transpose(0, 1).contiguous().view(T, H_Q * HEAD_DIM)
        attn_proj = F.linear(attn_out, weights[f"{pfx}.self_attn.o_proj.weight"].float(), weights[f"{pfx}.self_attn.o_proj.bias"].float())
        h = h + attn_proj

        # 3. Post-Attention RMSNorm
        h_mlp_in = gpu_hw_rmsnorm(h, weights[f"{pfx}.post_attention_layernorm.weight"], eps=EPS, asic=asic)

        # 4. MoE Router Top-4 of 32
        r_logits = F.linear(h_mlp_in, weights[f"{pfx}.mlp.router.weight"].float(), weights[f"{pfx}.mlp.router.bias"].float())
        r_idx, r_w = gpu_hw_router_top4(r_logits, asic=asic)  # [T, 4], [T, 4]

        # 5. MoE Experts (MXFP4)
        gu_b = weights[f"{pfx}.mlp.experts.gate_up_proj_blocks"]  # [32, 5760, 90, 16]
        gu_s = weights[f"{pfx}.mlp.experts.gate_up_proj_scales"]  # [32, 5760, 90]
        gu_bias = weights[f"{pfx}.mlp.experts.gate_up_proj_bias"] # [32, 5760]
        dn_b = weights[f"{pfx}.mlp.experts.down_proj_blocks"]     # [32, 2880, 90, 16]
        dn_s = weights[f"{pfx}.mlp.experts.down_proj_scales"]     # [32, 2880, 90]
        dn_bias = weights[f"{pfx}.mlp.experts.down_proj_bias"]    # [32, 2880]

        mlp_out = torch.zeros_like(h_mlp_in)
        for t in range(T):
            x_t = h_mlp_in[t]  # [2880]
            acc_t = torch.zeros_like(x_t)
            for slot in range(4):
                e = int(r_idx[t, slot].item())
                w_e = r_w[t, slot]
                if asic:
                    gu = neon_mxdot_gemv_gpu(gu_b[e], gu_s[e], x_t, split_nibble=False) + gu_bias[e].float()
                    mid = gpu_hw_swiglu(gu, alpha=1.702, limit=SWIGLU_LIMIT, asic=True)
                    dn = neon_mxdot_gemv_gpu(dn_b[e], dn_s[e], mid, split_nibble=False) + dn_bias[e].float()
                else:
                    w_gu = gpu_dequant_mxfp4_expert(gu_b[e], gu_s[e])
                    gu = torch.mv(w_gu, x_t) + gu_bias[e].float()
                    mid = gpu_hw_swiglu(gu, alpha=1.702, limit=SWIGLU_LIMIT, asic=False)
                    w_dn = gpu_dequant_mxfp4_expert(dn_b[e], dn_s[e])
                    dn = torch.mv(w_dn, mid) + dn_bias[e].float()
                acc_t = acc_t + w_e * dn
            mlp_out[t] = acc_t

        h = h + mlp_out

        if record_stats is not None:
            record_stats["hidden"][L] = h[-1].detach().clone()
            record_stats["router_idx"][L] = r_idx[-1].detach().cpu().tolist()

    h_final = gpu_hw_rmsnorm(h[-1:], weights["model.norm.weight"], eps=EPS, asic=asic)
    logits = F.linear(h_final, weights["lm_head.weight"].float()).squeeze(0)
    return logits


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.double().unsqueeze(0), b.double().unsqueeze(0)).item())


def rel_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((torch.sqrt(torch.mean((a.double() - b.double()) ** 2)) / torch.sqrt(torch.mean(b.double() ** 2))).item())


def kl_div_logits(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    p = F.softmax(p_logits.double(), dim=-1)
    log_p = F.log_softmax(p_logits.double(), dim=-1)
    log_q = F.log_softmax(q_logits.double(), dim=-1)
    return float(torch.sum(p * (log_p - log_q)).item())


# ---------------------------------------------------------------------------
# Experiment 1: Layer-by-layer (0..23) Prefill Comparison on Real Prompt
# ---------------------------------------------------------------------------
PROMPTS = [
    "Explain in one clear paragraph how an ASIC accelerator speeds up quantized transformer inference:",
    "The Fibonacci sequence starts with 0, 1, 1, 2, 3, 5, 8, 13, 21, 34,",
    "In computer architecture, the main difference between SRAM and DRAM is that",
]

print("\n=== Experiment 1: Full 24-Layer Hidden State, Router & Logit Fidelity ===")
p0_ids = tokenizer.encode(PROMPTS[0], add_special_tokens=True)
print(f"Prompt 0 ({len(p0_ids)} tokens): {PROMPTS[0]!r}")

ref_stats = {"hidden": {}, "router_idx": {}}
asic_stats = {"hidden": {}, "router_idx": {}}
t0 = time.perf_counter()
ref_cache0 = KVCache(NUM_LAYERS)
logits_ref0 = forward_step(p0_ids, ref_cache0, 0, asic=False, record_stats=ref_stats)
torch.cuda.synchronize()
t_ref = time.perf_counter() - t0

t0 = time.perf_counter()
asic_cache0 = KVCache(NUM_LAYERS)
logits_asic0 = forward_step(p0_ids, asic_cache0, 0, asic=True, record_stats=asic_stats)
torch.cuda.synchronize()
t_asic = time.perf_counter() - t0
print(f"Prefill timing ({len(p0_ids)} toks, 24 layers): FP32-ref={t_ref:.2f}s | Bit-exact ASIC={t_asic:.2f}s")

layer_report = []
router_exact_all = 0
router_set_overlap_sum = 0
for L in range(NUM_LAYERS):
    c = cos_sim(asic_stats["hidden"][L], ref_stats["hidden"][L])
    r = rel_rmse(asic_stats["hidden"][L], ref_stats["hidden"][L])
    ri_ref = ref_stats["router_idx"][L]
    ri_asic = asic_stats["router_idx"][L]
    overlap = len(set(ri_ref) & set(ri_asic))
    if ri_ref == ri_asic:
        router_exact_all += 1
    router_set_overlap_sum += overlap
    layer_report.append({"layer": L, "cos_sim": c, "rel_rmse": r, "router_ref": ri_ref, "router_asic": ri_asic, "overlap": overlap})
    if L in (0, 1, 5, 11, 17, 22, 23):
        print(f"  Layer {L:2d} ({LAYER_TYPES[L][:7]}): cos_sim={c:.7f}  rel_rmse={r:.3e}  router={ri_asic} vs {ri_ref} ({overlap}/4)")

logit_cos = cos_sim(logits_asic0, logits_ref0)
logit_rmse = rel_rmse(logits_asic0, logits_ref0)
logit_kl = kl_div_logits(logits_ref0, logits_asic0)
top5_ref = torch.topk(logits_ref0, 5).indices.cpu().tolist()
top5_asic = torch.topk(logits_asic0, 5).indices.cpu().tolist()
print(f"\nFinal 201,088-vocab Logits (after all 24 layers):")
print(f"  cos_sim  = {logit_cos:.7f}")
print(f"  rel_rmse = {logit_rmse:.3e}")
print(f"  KL(ref||asic) = {logit_kl:.6f} nats")
print(f"  Router Top-4 overlap across 24 layers: {router_set_overlap_sum}/{24*4} ({100*router_set_overlap_sum/(24*4):.1f}%), exact order: {router_exact_all}/24")
print(f"  Top-5 next token (FP32 ref): {[(tid, tokenizer.decode([tid])) for tid in top5_ref]}")
print(f"  Top-5 next token (ASIC hw) : {[(tid, tokenizer.decode([tid])) for tid in top5_asic]}")
print(f"  Top-1 exact match: {top5_ref[0] == top5_asic[0]}")

# ---------------------------------------------------------------------------
# Experiment 2: Autoregressive Token Generation (32 tokens x 3 prompts)
# ---------------------------------------------------------------------------
print("\n=== Experiment 2: Autoregressive 24-Layer Token Generation (32 tokens x 3 prompts) ===")
GEN_TOKENS = 32
gen_results = []

for pi, prompt in enumerate(PROMPTS):
    ids = tokenizer.encode(prompt, add_special_tokens=True)
    # 1. Reference generation
    c_ref = KVCache(NUM_LAYERS)
    l_ref = forward_step(ids, c_ref, 0, asic=False)
    ref_gen = [int(torch.argmax(l_ref).item())]
    pos = len(ids)
    for _ in range(GEN_TOKENS - 1):
        l_ref = forward_step([ref_gen[-1]], c_ref, pos, asic=False)
        ref_gen.append(int(torch.argmax(l_ref).item()))
        pos += 1

    # 2. ASIC hardware-contract generation (free-running AND teacher-forced next-token match)
    c_asic = KVCache(NUM_LAYERS)
    t_gen0 = time.perf_counter()
    l_asic = forward_step(ids, c_asic, 0, asic=True)
    asic_gen = [int(torch.argmax(l_asic).item())]
    pos = len(ids)
    for _ in range(GEN_TOKENS - 1):
        l_asic = forward_step([asic_gen[-1]], c_asic, pos, asic=True)
        asic_gen.append(int(torch.argmax(l_asic).item()))
        pos += 1
    torch.cuda.synchronize()
    dt_gen = time.perf_counter() - t_gen0

    # 3. Teacher-forced per-step logit agreement over the 32 generated tokens
    c_ref_tf = KVCache(NUM_LAYERS)
    c_asic_tf = KVCache(NUM_LAYERS)
    lr = forward_step(ids, c_ref_tf, 0, asic=False)
    la = forward_step(ids, c_asic_tf, 0, asic=True)
    tf_top1_matches = int(torch.argmax(lr).item() == torch.argmax(la).item())
    tf_top5_matches = int(torch.argmax(la).item() in torch.topk(lr, 5).indices.cpu().tolist())
    tf_cos_list = [cos_sim(la, lr)]
    tf_kl_list = [kl_div_logits(lr, la)]
    pos = len(ids)
    for step in range(GEN_TOKENS - 1):
        tok = ref_gen[step]
        lr = forward_step([tok], c_ref_tf, pos, asic=False)
        la = forward_step([tok], c_asic_tf, pos, asic=True)
        tf_top1_matches += int(torch.argmax(lr).item() == torch.argmax(la).item())
        tf_top5_matches += int(torch.argmax(la).item() in torch.topk(lr, 5).indices.cpu().tolist())
        tf_cos_list.append(cos_sim(la, lr))
        tf_kl_list.append(kl_div_logits(lr, la))
        pos += 1

    prefix_match = 0
    for a, b in zip(asic_gen, ref_gen):
        if a == b:
            prefix_match += 1
        else:
            break
    exact_tok_match = sum(int(a == b) for a, b in zip(asic_gen, ref_gen))

    ref_text = tokenizer.decode(ref_gen)
    asic_text = tokenizer.decode(asic_gen)

    print(f"\n--- Prompt {pi} ---")
    print(f"Prompt   : {prompt!r}")
    print(f"FP32 Ref : {ref_text!r}")
    print(f"ASIC HW  : {asic_text!r}")
    print(f"Free-run : {exact_tok_match}/{GEN_TOKENS} identical tokens (exact prefix: {prefix_match}/{GEN_TOKENS}) | ASIC decode: {GEN_TOKENS / dt_gen:.2f} tok/s")
    print(f"Teacher-F: Top-1={tf_top1_matches}/{GEN_TOKENS} ({100*tf_top1_matches/GEN_TOKENS:.1f}%) | Top-5={tf_top5_matches}/{GEN_TOKENS} | mean cos_sim={np.mean(tf_cos_list):.7f} | mean KL={np.mean(tf_kl_list):.6f} nats")

    gen_results.append({
        "prompt": prompt,
        "ref_text": ref_text,
        "asic_text": asic_text,
        "free_run_exact": exact_tok_match,
        "free_run_prefix": prefix_match,
        "gen_tokens": GEN_TOKENS,
        "tf_top1": tf_top1_matches,
        "tf_top5": tf_top5_matches,
        "tf_mean_cos": float(np.mean(tf_cos_list)),
        "tf_min_cos": float(np.min(tf_cos_list)),
        "tf_mean_kl": float(np.mean(tf_kl_list)),
        "asic_tok_per_s": float(GEN_TOKENS / dt_gen),
    })

summary = {
    "model": MODEL_ID,
    "gpu": props.name,
    "vram_gb": round(vram_gb, 2),
    "prefill_prompt0": {
        "tokens": len(p0_ids),
        "logit_cos_sim": logit_cos,
        "logit_rel_rmse": logit_rmse,
        "logit_kl_nats": logit_kl,
        "router_overlap_pct": round(100.0 * router_set_overlap_sum / (24 * 4), 2),
        "router_exact_layers": router_exact_all,
        "top1_match": top5_ref[0] == top5_asic[0],
        "layers": layer_report,
    },
    "generation": gen_results,
}
out_json = "/content/gpt_oss_20b_full_asic_report.json"
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSaved full JSON report to {out_json}")
print("=== FULL 24-LAYER 20B ASIC VERIFICATION COMPLETE ===")
