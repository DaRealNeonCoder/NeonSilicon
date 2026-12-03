"""Headless GPU runner for NeonSilicon: bit-exact openai/gpt-oss-20b ASIC verification.

Designed to run directly on a Colab GPU via:
    wsl -d Ubuntu-24.04 -- /opt/colab/bin/colab run --gpu T4 /mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon/emu/run_20b_asic_gpu.py

1. Verifies Triton CUDA `_neon_mxdot_gemv_kernel` has 0 bit mismatches vs `mxdot_model.py` (exact RTL contract).
2. Benchmarks full gpt-oss-20b expert matrix shape (5760 x 2880) with bit-exact ASIC emulation.
3. Downloads real `openai/gpt-oss-20b` Layer 0 MXFP4 expert weights (gate_up_proj + down_proj),
   evaluates bit-exact ASIC GEMV + hardware-contract Clamped SwiGLU + RMSNorm vs FP64/FP32 references,
   and exports a compact real-20B vector slice (`gpt_oss_20b_real_vectors.npz`) for local SKY130 routed GLS!
"""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import time
import zlib

# Ensure required packages are available
for pkg in ("huggingface_hub", "safetensors"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import numpy as np
import torch

print("=== Hardware & Runtime ===")
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA GPU not available!"
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.2f} GB | SM: {props.major}.{props.minor}")

# Support both running inside the repo and running standalone via `colab run` (with bundle inlined or uploaded)
EMU_DIR = "/content/neonsilicon_emu"
if os.path.exists(EMU_DIR):
    sys.path.insert(0, EMU_DIR)
else:
    HERE = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.dirname(HERE)
    sys.path.insert(0, HERE)
    sys.path.insert(0, os.path.join(ROOT, "neon_mxdot", "model"))

from gpt_oss_asic_emu import (
    HAS_TRITON,
    hw_gpt_oss_swiglu,
    hw_rmsnorm,
    neon_mxdot_gemv_gpu,
)
from mxdot_model import Chip, decode_reads, gemv_stream
from mxfp4_ref import (
    dequant_mxfp4_checkpoint,
    gemv_q_ref,
    quantize_act_ref,
    quantize_mxfp4_checkpoint,
    repack_mxfp4,
)

assert HAS_TRITON, "Triton not installed in this GPU runtime!"

print("\n=== 1. Bit-Exact Triton GPU Kernel Verification vs neon_mxdot Golden Model ===")
rng = np.random.default_rng(2026)
N_TEST, K = 32, 2880
w = rng.normal(0.0, 0.02, (N_TEST, K)).astype(np.float32)
x = rng.normal(0.0, 1.0, (1, K)).astype(np.float32)
x[0, rng.integers(0, K, 16)] *= 30.0  # outlier activations

blocks, scales = quantize_mxfp4_checkpoint(w)
codes, meta = repack_mxfp4(blocks, scales)
xq, d, _ = quantize_act_ref(x)
dx_u32 = d[0].astype(np.float32).view(np.uint32)

stream, _ = gemv_stream(codes, meta, xq[0], dx_u32, rows=4)
want_u32 = np.array(decode_reads(Chip(4).feed(stream), N_TEST), dtype=np.uint32)

got_ckpt = neon_mxdot_gemv_gpu(
    torch.from_numpy(blocks).cuda(),
    torch.from_numpy(scales).cuda(),
    torch.from_numpy(x[0]).cuda(),
    split_nibble=False,
).view(torch.uint32).cpu().numpy()

got_split = neon_mxdot_gemv_gpu(
    torch.from_numpy(codes.reshape(N_TEST, K // 32, 16)).cuda(),
    torch.from_numpy(meta).cuda(),
    torch.from_numpy(x[0]).cuda(),
    split_nibble=True,
).view(torch.uint32).cpu().numpy()

mis_ckpt = int(np.sum(got_ckpt != want_u32))
mis_split = int(np.sum(got_split != want_u32))
print(f"N={N_TEST}, K={K} (nb=90): checkpoint-layout bit mismatches = {mis_ckpt}, split-nibble bit mismatches = {mis_split}")
assert mis_ckpt == 0 and mis_split == 0, "Bit mismatch detected!"

print("\n=== 2. Full 20B Expert Shape Throughput Benchmark (5760 x 2880) ===")
b_full = torch.randint(0, 256, (5760, 90, 16), dtype=torch.uint8, device="cuda")
s_full = torch.randint(115, 135, (5760, 90), dtype=torch.uint8, device="cuda")
x_gpu = torch.from_numpy(x[0]).cuda()
for _ in range(5):
    _ = neon_mxdot_gemv_gpu(b_full, s_full, x_gpu)
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(100):
    _ = neon_mxdot_gemv_gpu(b_full, s_full, x_gpu)
torch.cuda.synchronize()
dt_us = (time.perf_counter() - t0) / 100 * 1e6
bw_gbs = (5760 * 90 * 17) / (dt_us * 1e-6) / 1e9
print(f"Bit-exact neon_mxdot GEMV (5760x2880): {dt_us:.1f} us ({bw_gbs:.1f} GB/s effective weight streaming)")

print("\n=== 3. Real openai/gpt-oss-20b Layer 0 MXFP4 Expert Verification ===")
from huggingface_hub import hf_hub_download
from safetensors import safe_open

MODEL_ID = "openai/gpt-oss-20b"
idx_path = hf_hub_download(MODEL_ID, "model.safetensors.index.json")
with open(idx_path) as f:
    wmap = json.load(f)["weight_map"]

l0_keys = sorted(k for k in wmap if ("layers.0." in k or "block.0." in k) and ("blocks" in k or "scales" in k or "layernorm" in k or "norm" in k))
print("Layer 0 candidate tensors:", l0_keys)

def find_pair(substr):
    blk = [k for k in l0_keys if substr in k and k.endswith("_blocks")]
    scl = [k for k in l0_keys if substr in k and k.endswith("_scales")]
    if not blk:
        blk = [k for k in l0_keys if substr in k and k.endswith(".blocks")]
        scl = [k for k in l0_keys if substr in k and k.endswith(".scales")]
    assert blk and scl, f"Could not find {substr} blocks/scales in {l0_keys}"
    return blk[0], scl[0]

gu_b_key, gu_s_key = find_pair("gate_up") if any("gate_up" in k for k in l0_keys) else find_pair("mlp1")
dn_b_key, dn_s_key = find_pair("down_proj") if any("down_proj" in k for k in l0_keys) else find_pair("mlp2")
need_keys = [gu_b_key, gu_s_key, dn_b_key, dn_s_key]
shards = sorted({wmap[k] for k in need_keys})
print("Selected keys:", need_keys)
print("Downloading shard(s):", shards)
local_shards = {s: hf_hub_download(MODEL_ID, s) for s in shards}

def load_t(name):
    with safe_open(local_shards[wmap[name]], framework="pt", device="cpu") as f:
        return f.get_tensor(name)

gu_b = load_t(gu_b_key)  # [32, 5760, 90, 16]
gu_s = load_t(gu_s_key)  # [32, 5760, 90]
dn_b = load_t(dn_b_key)  # [32, 2880, 90, 16]
dn_s = load_t(dn_s_key)  # [32, 2880, 90]
print("Loaded real 20B Layer 0 shapes:", tuple(gu_b.shape), tuple(gu_s.shape), tuple(dn_b.shape), tuple(dn_s.shape))

# Load Layer 0 RMSNorm weight too if in the same shard, else synthetic unit-norm
norm_key = "model.layers.0.post_attention_layernorm.weight"
if norm_key in wmap and wmap[norm_key] in local_shards:
    norm_w = load_t(norm_key).float().numpy()
    print("Loaded real Layer 0 post_attention_layernorm.weight")
else:
    norm_w = np.ones((2880,), dtype=np.float32)

# Run full Layer 0 Expert 0 MLP block: RMSNorm -> gate_up_proj -> Clamped SwiGLU -> down_proj
rng2 = np.random.default_rng(123)
h_in = rng2.normal(0.0, 0.5, (1, 2880)).astype(np.float32)
h_in[0, [17, 512, 1400, 2701]] *= 15.0  # realistic transformer activation outliers

# Reference FP32 path
h_norm_ref = (h_in / np.sqrt(np.mean(h_in * h_in, axis=-1, keepdims=True) + 1e-5) * norm_w).astype(np.float32)
e0_gu_b, e0_gu_s = gu_b[0].numpy(), gu_s[0].numpy()
e0_dn_b, e0_dn_s = dn_b[0].numpy(), dn_s[0].numpy()
w_gu_fp32 = dequant_mxfp4_checkpoint(e0_gu_b, e0_gu_s)
w_dn_fp32 = dequant_mxfp4_checkpoint(e0_dn_b, e0_dn_s)

gu_ref = (w_gu_fp32.astype(np.float64) @ h_norm_ref[0].astype(np.float64)).astype(np.float32)
# gpt-oss interleaves gate/up or splits halves — check standard interleaved gate=gu[0::2], up=gu[1::2]
g_ref = np.minimum(gu_ref[0::2], 7.0)
u_ref = np.clip(gu_ref[1::2], -7.0, 7.0)
mid_ref = ((u_ref + 1.0) * g_ref * (1.0 / (1.0 + np.exp(-1.702 * g_ref)))).astype(np.float32)
dn_ref = (w_dn_fp32.astype(np.float64) @ mid_ref.astype(np.float64)).astype(np.float32)

# Bit-exact ASIC hardware-contract path (LUT+Newton RMSNorm -> neon_mxdot GEMV -> 64-seg PWL SwiGLU -> neon_mxdot GEMV)
h_norm_asic = hw_rmsnorm(h_in, norm_w, eps=1e-5, lut_bits=8, newton_iters=2)
gu_asic = neon_mxdot_gemv_gpu(
    torch.from_numpy(e0_gu_b).cuda(),
    torch.from_numpy(e0_gu_s).cuda(),
    torch.from_numpy(h_norm_asic[0]).cuda(),
    split_nibble=False,
).cpu().numpy()
mid_asic = hw_gpt_oss_swiglu(gu_asic[0::2], gu_asic[1::2], pwl_segments=64)
dn_asic = neon_mxdot_gemv_gpu(
    torch.from_numpy(e0_dn_b).cuda(),
    torch.from_numpy(e0_dn_s).cuda(),
    torch.from_numpy(mid_asic).cuda(),
    split_nibble=False,
).cpu().numpy()

# Also check neon_mxdot gate_up_proj against exact float64 INT8-act gemv_q_ref (SPEC 2.4 bound)
codes_gu, meta_gu = repack_mxfp4(e0_gu_b, e0_gu_s)
xq_gu, d_gu, s_gu = quantize_act_ref(h_norm_asic)
xs_gu = np.stack([d_gu, s_gu.astype(np.float32)], axis=-1).astype(np.float32)
gu_qref = gemv_q_ref("mxfp4", codes_gu, meta_gu, xq_gu, xs_gu, e0_gu_b.shape[0], 2880, 32)[0]

def metrics(name, a, b):
    rel = float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
    rmse = float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b ** 2)))
    cos = float(np.dot(a.astype(np.float64), b.astype(np.float64)) /
                (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64))))
    print(f"  {name:34s}: max_rel={rel:.3e}  rel_rmse={rmse:.3e}  cos_sim={cos:.7f}")

print("Real openai/gpt-oss-20b Layer 0 Expert 0 Accuracy:")
metrics("gate_up_proj vs int8-act fp64", gu_asic, gu_qref)
metrics("gate_up_proj vs fp32-act ref", gu_asic, gu_ref)
metrics("full expert MLP (down_proj) vs fp32", dn_asic, dn_ref)

# Export compact 8-row real 20B Layer 0 slice for local Verilator RTL & SKY130 routed GLS!
N_SLICE = 8
out_npz = "/content/gpt_oss_20b_real_vectors.npz"
buf = io.BytesIO()
np.savez_compressed(
    buf,
    codes=codes_gu[:N_SLICE],
    meta=meta_gu[:N_SLICE],
    xq=xq_gu[0],
    dx_u32=d_gu[0].astype(np.float32).view(np.uint32),
    y_asic_u32=gu_asic[:N_SLICE].astype(np.float32).view(np.uint32),
    y_fp32=gu_ref[:N_SLICE].astype(np.float32),
    source=np.array("openai/gpt-oss-20b:model.layers.0.mlp.experts.gate_up_proj[0,:8,:]"),
)
with open(out_npz, "wb") as f:
    f.write(buf.getvalue())
b64_vec = base64.b64encode(buf.getvalue()).decode()
print(f"\nExported {out_npz} ({len(buf.getvalue())} bytes, b64={len(b64_vec)})")
print("REAL_20B_VEC_B64_START")
print(b64_vec)
print("REAL_20B_VEC_B64_END")
