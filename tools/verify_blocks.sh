#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/tools/mxdot-venv/bin:$HOME/tools/oss-cad-suite/bin:/opt/oss-cad-suite/bin:/usr/local/bin:/usr/bin:/bin"
unset VERILATOR_ROOT
PY="$HOME/tools/mxdot-venv/bin/python"
LIB="$HOME/tools/pdk/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"
ROOT="/mnt/c/Users/ZyBros/Documents/GitHub/NeonSilicon"
cd "$ROOT"

echo "=== 1. swiglu_pwl64 (64-seg PWL Clamped SwiGLU) ==="
verilator --lint-only -Wall --top-module swiglu_pwl64 rtl/act/swiglu_pwl64.sv
(cd formal && sby -f swiglu_pwl64.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/act/swiglu_pwl64.sv"],
    hdl_toplevel="swiglu_pwl64",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/swiglu_pwl64",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="swiglu_pwl64",
    test_module="test_swiglu_pwl64",
    test_dir="tb",
    build_dir="build/sim/swiglu_pwl64",
    results_xml="build/sim/swiglu_pwl64/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"swiglu_pwl64 failed: {f}/{n}"
print(f"swiglu_pwl64 cocotb: {n} passed")
EOF

echo "=== 2. rmsnorm_lut (8-bit LUT + 2-Newton FP32 RMSNorm) ==="
verilator --lint-only -Wall --top-module rmsnorm_lut rtl/norm/rmsnorm_lut.sv
(cd formal && sby -f rmsnorm_lut.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/norm/rmsnorm_lut.sv"],
    hdl_toplevel="rmsnorm_lut",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/rmsnorm_lut",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="rmsnorm_lut",
    test_module="test_rmsnorm_lut",
    test_dir="tb",
    build_dir="build/sim/rmsnorm_lut",
    results_xml="build/sim/rmsnorm_lut/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"rmsnorm_lut failed: {f}/{n}"
print(f"rmsnorm_lut cocotb: {n} passed")
EOF
echo "=== 3. router_top4 (Streaming Top-4 MoE Router) ==="
verilator --lint-only -Wall --top-module router_top4 rtl/moe/router_top4.sv
(cd formal && sby -f router_top4.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/moe/router_top4.sv"],
    hdl_toplevel="router_top4",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/router_top4",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="router_top4",
    test_module="test_router_top4",
    test_dir="tb",
    build_dir="build/sim/router_top4",
    results_xml="build/sim/router_top4/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"router_top4 failed: {f}/{n}"
print(f"router_top4 cocotb: {n} passed")
EOF

echo "=== 4. rope_yarn (Pipelined FP32 RoPE with YaRN Phase) ==="
"$PY" -m pytest -q model/test_rope.py
verilator --lint-only -Wall --top-module rope_yarn rtl/attn/rope_yarn.sv
(cd formal && sby -f rope_yarn.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/attn/rope_yarn.sv"],
    hdl_toplevel="rope_yarn",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/rope_yarn",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="rope_yarn",
    test_module="test_rope_yarn",
    test_dir="tb",
    build_dir="build/sim/rope_yarn",
    results_xml="build/sim/rope_yarn/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"rope_yarn failed: {f}/{n}"
print(f"rope_yarn cocotb: {n} passed")
EOF

echo "=== 5. online_softmax_sink (Streaming Online Softmax with Attention Sink) ==="
"$PY" -m pytest -q model/test_softmax.py
verilator --lint-only -Wall --top-module online_softmax_sink rtl/attn/online_softmax_sink.sv
(cd formal && sby -f online_softmax_sink.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/attn/online_softmax_sink.sv"],
    hdl_toplevel="online_softmax_sink",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/online_softmax_sink",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="online_softmax_sink",
    test_module="test_online_softmax_sink",
    test_dir="tb",
    build_dir="build/sim/online_softmax_sink",
    results_xml="build/sim/online_softmax_sink/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"online_softmax_sink failed: {f}/{n}"
print(f"online_softmax_sink cocotb: {n} passed")
EOF

echo "=== 6. kv_cache_ring (24-Layer Sliding/Full KV Cache Ring Controller) ==="
"$PY" -m pytest -q model/test_kv_cache.py
verilator --lint-only -Wall --top-module kv_cache_ring rtl/attn/kv_cache_ring.sv
(cd formal && sby -f kv_cache_ring.sby)
"$PY" - <<'EOF'
from cocotb_tools.runner import get_runner, get_results
r = get_runner("verilator")
r.build(
    sources=["rtl/attn/kv_cache_ring.sv"],
    hdl_toplevel="kv_cache_ring",
    build_args=["-Wno-fatal"],
    build_dir="build/sim/kv_cache_ring",
    always=True,
    timescale=("1ns", "1ps"),
)
xml = r.test(
    hdl_toplevel="kv_cache_ring",
    test_module="test_kv_cache_ring",
    test_dir="tb",
    build_dir="build/sim/kv_cache_ring",
    results_xml="build/sim/kv_cache_ring/results.xml",
)
n, f = get_results(xml)
assert n > 0 and f == 0, f"kv_cache_ring failed: {f}/{n}"
print(f"kv_cache_ring cocotb: {n} passed")
EOF
echo "=== ALL BLOCKS VERIFIED ==="
