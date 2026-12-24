"""Pytest entry points for standalone cocotb modules without their own runners."""
import os
import pytest
from tb.grid_sim import run_sim
from tools.neon_sdf_gls import get_block_spec, resolve_rtl_sources


@pytest.mark.skipif(os.environ.get("COVERAGE") != "1", reason="coverage job only")
@pytest.mark.parametrize("top", [
    "router_top4", "kv_cache_ring", "swiglu_pwl64", "rope_yarn", "online_softmax_sink"
])
def test_block_coverage(top, tmp_path):
    spec = get_block_spec(top)
    run_sim(tmp_path, "tb." + spec.test_module, top, resolve_rtl_sources(top),
            coverage=True, timescale=("1ns", "1ps"), build_args=["-Wno-fatal", "-Wno-lint"])
