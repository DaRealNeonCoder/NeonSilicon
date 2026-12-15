"""Unit and CLI tests for tools/neon_trace.py (Rank 10 GPT-OSS-20B trace tool)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from tools.neon_trace import (
    analyze_trace,
    generate_trace,
    load_trace,
    main,
    replay_trace,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_trace.py"

REQUIRED_METRIC_KEYS = {
    "total_tokens",
    "expert_entropy_bits",
    "max_to_mean_expert_ratio",
    "gini_imbalance",
    "hot_experts",
    "kv_bank_collision_rate",
    "estimated_imbalance_overhead_pct",
    "recommended_replicated_experts",
}


def test_deterministic_generation_and_schema(tmp_path: Path):
    out_a = tmp_path / "trace_a.jsonl"
    out_b = tmp_path / "trace_b.jsonl"
    out_c = tmp_path / "trace_c.jsonl"

    rec_a = generate_trace(
        steps=4,
        layers=6,
        streams=16,
        experts=32,
        top_k=4,
        kv_pages=256,
        expert_skew=0.5,
        kv_locality=0.3,
        seed=42,
        out=out_a,
    )
    rec_b = generate_trace(
        steps=4,
        layers=6,
        streams=16,
        experts=32,
        top_k=4,
        kv_pages=256,
        expert_skew=0.5,
        kv_locality=0.3,
        seed=42,
        out=out_b,
    )
    rec_c = generate_trace(
        steps=4,
        layers=6,
        streams=16,
        experts=32,
        top_k=4,
        kv_pages=256,
        expert_skew=0.5,
        kv_locality=0.3,
        seed=99,
        out=out_c,
    )

    assert rec_a == rec_b
    assert out_a.read_bytes() == out_b.read_bytes()
    assert rec_a != rec_c
    assert len(rec_a) == 4 * 6

    loaded = load_trace(out_a)
    assert loaded == rec_a

    idx = 0
    for step in range(4):
        for layer in range(6):
            rec = loaded[idx]
            idx += 1
            assert set(rec.keys()) == {"step", "layer", "streams", "expert_ids", "kv_pages"}
            assert rec["step"] == step
            assert rec["layer"] == layer
            assert rec["streams"] == 16
            assert len(rec["expert_ids"]) == 16
            assert len(rec["kv_pages"]) == 16


@pytest.mark.parametrize("experts,top_k", [(32, 4), (16, 2), (8, 8)])
def test_top_k_uniqueness_and_bounds(experts: int, top_k: int):
    kv_pages = 128
    records = generate_trace(
        steps=6,
        layers=4,
        streams=20,
        experts=experts,
        top_k=top_k,
        kv_pages=kv_pages,
        expert_skew=0.75,
        kv_locality=0.4,
        seed=123,
    )

    for rec in records:
        for picks in rec["expert_ids"]:
            assert len(picks) == top_k
            assert len(set(picks)) == top_k
            assert all(0 <= e < experts for e in picks)
        for page in rec["kv_pages"]:
            assert 0 <= page < kv_pages


def test_entropy_and_gini_monotonic_with_expert_skew():
    skews = [0.0, 0.5, 1.0, 1.5, 2.0]
    entropies = []
    ginis = []
    max_to_means = []
    overheads = []

    for skew in skews:
        records = generate_trace(
            steps=12,
            layers=16,
            streams=64,
            experts=32,
            top_k=4,
            kv_pages=256,
            expert_skew=skew,
            kv_locality=0.3,
            seed=42,
        )
        metrics = analyze_trace(records, tiles=64, kv_banks=16, experts=32)
        assert REQUIRED_METRIC_KEYS <= metrics.keys()
        assert metrics["total_tokens"] == 12 * 16 * 64
        entropies.append(metrics["expert_entropy_bits"])
        ginis.append(metrics["gini_imbalance"])
        max_to_means.append(metrics["max_to_mean_expert_ratio"])
        overheads.append(metrics["estimated_imbalance_overhead_pct"])

    # Uniform (skew=0) should be close to log2(32) = 5.0 bits and low Gini.
    assert entropies[0] > 4.95
    assert ginis[0] < 0.05

    for i in range(len(skews) - 1):
        assert entropies[i] > entropies[i + 1]
        assert ginis[i] < ginis[i + 1]
        assert max_to_means[i] < max_to_means[i + 1]
        assert overheads[i] < overheads[i + 1]


def test_kv_bank_collision_rate_monotonic_with_kv_banks():
    records = generate_trace(
        steps=10,
        layers=12,
        streams=64,
        experts=32,
        top_k=4,
        kv_pages=256,
        expert_skew=0.5,
        kv_locality=0.3,
        seed=7,
    )
    bank_counts = [4, 8, 16, 32, 64, 128, 256]
    rates = [
        analyze_trace(records, tiles=64, kv_banks=b)["kv_bank_collision_rate"]
        for b in bank_counts
    ]

    for r in rates:
        assert 0.0 <= r < 1.0
    for i in range(len(bank_counts) - 1):
        assert rates[i] > rates[i + 1]


def test_kv_locality_controls_page_reuse():
    fixed = generate_trace(
        steps=5,
        layers=4,
        streams=16,
        kv_pages=256,
        kv_locality=1.0,
        seed=11,
    )
    first_pages = fixed[0]["kv_pages"]
    assert all(rec["kv_pages"] == first_pages for rec in fixed)

    random_pages = generate_trace(
        steps=5,
        layers=4,
        streams=16,
        kv_pages=256,
        kv_locality=0.0,
        seed=11,
    )
    assert any(rec["kv_pages"] != random_pages[0]["kv_pages"] for rec in random_pages[1:])
    # Independent RNG substreams: expert_ids must remain identical when kv_locality changes.
    assert [r["expert_ids"] for r in fixed] == [r["expert_ids"] for r in random_pages]


def test_recommended_replicated_experts_and_exact_metrics():
    # Synthetic perfectly balanced 8-expert trace: each expert selected once per record.
    balanced = [
        {
            "step": 0,
            "layer": 0,
            "streams": 4,
            "expert_ids": [[0, 1], [2, 3], [4, 5], [6, 7]],
            "kv_pages": [0, 1, 2, 3],
        }
    ]
    bal_metrics = analyze_trace(balanced, tiles=8, kv_banks=4)
    assert bal_metrics["total_tokens"] == 4
    assert bal_metrics["expert_entropy_bits"] == pytest.approx(3.0)
    assert bal_metrics["max_to_mean_expert_ratio"] == pytest.approx(1.0)
    assert bal_metrics["gini_imbalance"] == pytest.approx(0.0)
    assert bal_metrics["kv_bank_collision_rate"] == pytest.approx(0.0)
    assert bal_metrics["estimated_imbalance_overhead_pct"] == pytest.approx(0.0)
    assert bal_metrics["recommended_replicated_experts"] == []

    # Synthetic skewed 4-expert trace: counts = {0: 6, 1: 4, 2: 1, 3: 1}, total=12, mean=3.0, 1.5x=4.5.
    skewed = [
        {
            "step": 0,
            "layer": 0,
            "streams": 6,
            "expert_ids": [[0, 1], [0, 1], [0, 1], [0, 1], [0, 2], [0, 3]],
            "kv_pages": [0, 4, 8, 12, 1, 2],
        }
    ]
    skew_metrics = analyze_trace(skewed, tiles=4, kv_banks=4)
    assert skew_metrics["total_tokens"] == 6
    assert skew_metrics["hot_experts"] == [0, 1, 2, 3]
    assert skew_metrics["max_to_mean_expert_ratio"] == pytest.approx(2.0)
    assert skew_metrics["recommended_replicated_experts"] == [0]
    # Pages [0,4,8,12,1,2] mod 4 -> banks {0,1,2} -> 3 distinct out of 6 -> 0.5 collision rate.
    assert skew_metrics["kv_bank_collision_rate"] == pytest.approx(0.5)
    assert skew_metrics["estimated_imbalance_overhead_pct"] == pytest.approx(100.0)


def test_replay_with_hot_replication_reduces_imbalance():
    records = generate_trace(
        steps=8,
        layers=8,
        streams=64,
        experts=32,
        top_k=4,
        expert_skew=1.2,
        seed=42,
    )
    base_rep = replay_trace(records, tiles=64, kv_banks=16, replicate_hot=False)
    hot_rep = replay_trace(records, tiles=64, kv_banks=16, replicate_hot=True)

    assert len(base_rep["analysis"]["recommended_replicated_experts"]) > 0
    assert hot_rep["replicated_experts"] == sorted(
        base_rep["analysis"]["recommended_replicated_experts"]
    )
    assert hot_rep["replayed_imbalance_overhead_pct"] < base_rep["replayed_imbalance_overhead_pct"]
    assert hot_rep["kv_stall_cycles"] == base_rep["kv_stall_cycles"]


def test_cli_generate_and_analyze_round_trip(tmp_path: Path):
    trace_path = tmp_path / "gpt_oss_trace.jsonl"
    report_path = tmp_path / "trace_metrics.json"

    gen_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "generate",
            "--steps",
            "16",
            "--layers",
            "24",
            "--streams",
            "64",
            "--out",
            str(trace_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Generated 384 records" in gen_proc.stdout
    assert trace_path.exists()

    ana_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "analyze",
            "--trace",
            str(trace_path),
            "--tiles",
            "64",
            "--kv-banks",
            "16",
            "--json",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "neonTrace analyze" in ana_proc.stdout
    assert report_path.exists()

    cli_metrics = json.loads(report_path.read_text(encoding="utf-8"))
    api_metrics = analyze_trace(load_trace(trace_path), tiles=64, kv_banks=16)

    assert REQUIRED_METRIC_KEYS <= cli_metrics.keys()
    assert cli_metrics == api_metrics
    assert cli_metrics["total_tokens"] == 16 * 24 * 64
    assert len(cli_metrics["hot_experts"]) == 4
    assert math.isfinite(cli_metrics["expert_entropy_bits"])
    assert 0.0 <= cli_metrics["gini_imbalance"] < 1.0
    assert 0.0 <= cli_metrics["kv_bank_collision_rate"] < 1.0

    # Also exercise main() directly for replay subcommand.
    replay_json = tmp_path / "replay.json"
    rc = main(
        [
            "replay",
            "--trace",
            str(trace_path),
            "--tiles",
            "64",
            "--kv-banks",
            "16",
            "--replicate-hot",
            "--json",
            str(replay_json),
        ]
    )
    assert rc == 0
    assert replay_json.exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(steps=0, layers=1, streams=1),
        dict(steps=1, layers=1, streams=1, experts=4, top_k=5),
        dict(steps=1, layers=1, streams=1, expert_skew=-0.1),
        dict(steps=1, layers=1, streams=1, kv_locality=1.5),
        dict(steps=1, layers=1, streams=1, kv_pages=0),
    ],
)
def test_generate_validation_errors(kwargs: dict):
    with pytest.raises(ValueError):
        generate_trace(**kwargs)


def test_analyze_validation_errors():
    with pytest.raises(ValueError):
        analyze_trace([])

    bad_dup = [
        {
            "step": 0,
            "layer": 0,
            "streams": 1,
            "expert_ids": [[2, 2]],
            "kv_pages": [0],
        }
    ]
    with pytest.raises(ValueError):
        analyze_trace(bad_dup)
