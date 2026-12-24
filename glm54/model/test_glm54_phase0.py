"""Phase 0 tests for NeonLoop-54 (WP-0.1 spec, WP-8.1 specgen, WP-0.2 perf simulator)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from glm54.model.glm54_types import (  # noqa: E402
    CSR_MAP,
    MODEL_CONSTS,
    POD_CONSTS,
    CollOp,
    D2dFlit,
    D2dFlitHdr,
    D2dVc,
    DsaIndexEntry,
    IntertilePkt,
    IntertilePktHdr,
    KvRollbackCmd,
    LayerPhase,
    MoeRouteEntry,
    Mxfp4Block,
    Mxfp8Block,
    SamplerCfg,
)
from tools.glm54_perf_sim import GLM54ModelConfig, NeonLoopPodConfig, simulate  # noqa: E402


def test_specgen_check_is_clean() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "glm54_specgen.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_struct_bit_widths_and_roundtrips() -> None:
    cases = [
        Mxfp4Block(scale_e8m0=0x7F, elems=(1 << 128) - 0x12345),
        Mxfp8Block(scale_e8m0=0xFE, elems=(1 << 256) - 0xCAFEBABE),
        D2dFlitHdr(
            vc=int(D2dVc.VC_ALLREDUCE),
            coll_op=int(CollOp.COLL_ALLREDUCE_SUM),
            dst_x=7,
            dst_y=3,
            src_x=2,
            src_y=1,
            dateline=1,
            is_head=1,
            is_tail=0,
            token_mask=0xF,
            seq_tag=0x2A5,
            rsvd=0,
        ),
        D2dFlit(hdr=0xA5A5_5A5A, payload=(1 << 255) | 0xDEADBEEF, crc16=0x1D0F),
        IntertilePktHdr(
            pkt_type=int(IntertilePkt.PKT_LOOP_RETURN),
            src_stage=26,
            dst_stage=13,
            layer_phase=int(LayerPhase.PHASE_LOOP_PASS1),
            die_id=31,
            mtp_count=4,
            token_pos=1_048_575,
            payload_beats=128,
            flags=0x005,
        ),
        MoeRouteEntry(
            expert_id=255,
            is_shared=0,
            token_mask=0b1011,
            weight_bf16=0x3F80,
            weight_slot=31,
            last_expert=1,
            rsvd=0,
        ),
        DsaIndexEntry(valid=1, score_bf16=0x4120, local_kv_addr=32_767),
        KvRollbackCmd(flush_all=0, commit_epoch=0xAB, new_kv_tail=500_000, accepted_count=3),
        SamplerCfg(
            greedy_argmax=0,
            mtp_draft_k=3,
            inv_temp_bf16=0x3F80,
            top_p_bf16=0x3F73,
            prng_seed=0x1234_5678,
        ),
    ]

    assert D2dFlitHdr.WIDTH == 32
    assert D2dFlit.WIDTH == 304
    assert IntertilePktHdr.WIDTH == 64
    assert DsaIndexEntry.WIDTH == 32
    assert KvRollbackCmd.WIDTH == 32
    assert SamplerCfg.WIDTH == 64
    assert Mxfp4Block.WIDTH == 136
    assert Mxfp8Block.WIDTH == 264

    for obj in cases:
        raw = obj.pack()
        assert 0 <= raw < (1 << obj.WIDTH)
        assert type(obj).unpack(raw) == obj


def test_struct_rejects_out_of_range_fields() -> None:
    with pytest.raises(ValueError):
        D2dFlitHdr(dst_x=8)  # 3-bit max is 7
    with pytest.raises(ValueError):
        DsaIndexEntry(local_kv_addr=32_768)  # 15-bit max is 32,767
    with pytest.raises(ValueError):
        KvRollbackCmd.unpack(1 << 32)


def test_csr_addresses_are_unique_word_aligned() -> None:
    addrs = list(CSR_MAP.values())
    assert len(addrs) == len(set(addrs))
    assert all(a % 4 == 0 for a in addrs)


def test_model_and_pod_dimensional_alignment() -> None:
    tp = POD_CONSTS["tp_dies"]
    assert MODEL_CONSTS["hidden_size"] % tp == 0
    assert MODEL_CONSTS["moe_intermediate_size"] % tp == 0
    assert MODEL_CONSTS["num_attention_heads"] % tp == 0
    assert MODEL_CONSTS["index_n_heads"] % tp == 0
    assert MODEL_CONSTS["effective_layers"] == 106


def test_perf_sim_physics_invariants() -> None:
    model = GLM54ModelConfig()
    pod = NeonLoopPodConfig()

    r_locked = simulate("locked", model, pod, mtp_tokens=4, context_len=1_048_576, hybrid_mxfp4=True)
    r_t1 = simulate("t1", model, pod, mtp_tokens=1, context_len=1_048_576, hybrid_mxfp4=True)
    r_fp8 = simulate("fp8", model, pod, mtp_tokens=4, context_len=1_048_576, hybrid_mxfp4=False)
    r_host = simulate("host", model, pod, mtp_tokens=4, context_len=1_048_576, autonomous_sampler=False)
    r_local64 = simulate("local64", model, pod, mtp_tokens=4, context_len=1_048_576, local_top64_fast=True)
    r_short = simulate("short", model, pod, mtp_tokens=4, context_len=8_192, hybrid_mxfp4=True)

    # Standard 2-MoE-layer stage fits within the locked 400 MB/die SRAM budget at 1M context
    assert r_locked.std_stage_sram_mb <= pod.sram_total_mb_per_die

    # Hybrid MXFP4-FP8 must strictly beat pure MXFP8 on both weight footprint and tok/s
    assert r_locked.total_weights_gb < r_fp8.total_weights_gb * 0.6
    assert r_locked.tok_per_sec > r_fp8.tok_per_sec

    # Hardware T=4 MTP must beat T=1 raw decode
    assert r_locked.tok_per_sec > r_t1.tok_per_sec * 1.5

    # Autonomous Stage-38 sampler must strictly beat host PCIe round-trip
    assert r_locked.tok_per_sec > r_host.tok_per_sec

    # Local-Top-64 CSR fast mode removes D2D Top-K merge latency
    assert r_local64.dsa_indexer_merge_us < r_locked.dsa_indexer_merge_us
    assert r_local64.tok_per_sec > r_locked.tok_per_sec

    # Shorter context strictly reduces indexer scan time
    assert r_short.dsa_indexer_merge_us < r_locked.dsa_indexer_merge_us
