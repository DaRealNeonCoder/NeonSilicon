"""Cocotb + pytest testbench for grid_kv_sram."""

import os
from pathlib import Path
import random

import cocotb
from cocotb.triggers import Timer

from model.grid_kv_sram import GridKvSram
from tb.grid_sim import run_sim

ENGINES = 4
PAGES = 1
HEAD_MASK = (1 << 512) - 1
KV_MASK = (1 << 8192) - 1
ADDR_MASK = (1 << 38) - 1


def pack_ready(ready_bytes: list[int] | tuple[int, ...] | int) -> int:
    if isinstance(ready_bytes, int):
        return ready_bytes
    return sum((r & 0xFF) << (8 * i) for i, r in enumerate(ready_bytes))


def unpack_valid(valid_word: int) -> tuple[int, ...]:
    return tuple((valid_word >> (8 * i)) & 0xFF for i in range(ENGINES))


def make_kv(rng: random.Random) -> tuple[int, int, int]:
    """Generate a random 8192-bit KV payload and return (kv_out, keys, values)."""
    head_keys = [rng.getrandbits(512) for _ in range(8)]
    head_values = [rng.getrandbits(512) for _ in range(8)]
    keys = sum(head_keys[b] << (512 * b) for b in range(8))
    values = sum(head_values[b] << (512 * b) for b in range(8))
    kv_out = (values << 4096) | keys
    return kv_out, keys, values


class SimContext:
    def __init__(self, dut):
        self.dut = dut
        self.model = GridKvSram(engines=ENGINES, pages=PAGES)
        self.keys_known = False

    async def step(
        self,
        *,
        rst_n: int = 1,
        lookup_valid: int = 0,
        store: int = 0,
        engine: int = 0,
        kv_out: int = 0,
        lookup_hit: int = 0,
        kv_byte_offset: int = 0,
        ready: list[int] | tuple[int, ...] | int = 0,
        check_outputs: bool = True,
    ):
        self.dut.clk.value = 0
        self.dut.rst_n.value = rst_n
        self.dut.lookup_valid.value = lookup_valid
        self.dut.store.value = store
        self.dut.engine.value = engine
        self.dut.kv_out.value = kv_out & KV_MASK
        self.dut.lookup_hit.value = lookup_hit
        self.dut.kv_byte_offset.value = kv_byte_offset & ADDR_MASK
        self.dut.ready.value = pack_ready(ready)
        await Timer(5, unit="ns")

        was_read = bool(lookup_hit and not self.model.wr)
        exp = self.model.step(
            rst_n=rst_n,
            lookup_valid=lookup_valid,
            store=store,
            engine=engine,
            kv_out=kv_out,
            lookup_hit=lookup_hit,
            kv_byte_offset=kv_byte_offset,
            ready=ready,
        )

        if check_outputs:
            assert int(self.dut.lookup_stall.value) == exp.lookup_stall
            actual_valid = unpack_valid(int(self.dut.valid.value))
            assert actual_valid == exp.valid
            if self.keys_known:
                assert int(self.dut.keys.value) == exp.keys
                assert int(self.dut.values.value) == exp.values

        if was_read and not exp.lookup_stall:
            self.keys_known = True

        self.dut.clk.value = 1
        await Timer(5, unit="ns")
        return exp

    async def reset(self, cycles: int = 2) -> None:
        for idx in range(cycles):
            await self.step(rst_n=0, check_outputs=(idx > 0))
        # Initialize pipeline wr/dest registers cleanly before any lookup_hit=1.
        await self.step(rst_n=1, lookup_valid=1, store=1, engine=0, kv_out=0, lookup_hit=0)

    async def write_row(self, engine: int, offset: int, kv_out: int) -> None:
        await self.step(lookup_valid=1, store=1, engine=engine, kv_out=kv_out)
        await self.step(lookup_hit=1, kv_byte_offset=offset)


@cocotb.test()
async def test_multi_engine_store_and_read_all_heads(dut):
    rng = random.Random(2026)
    ctx = SimContext(dut)
    await ctx.reset()

    depth = ctx.model.depth
    # Distinct rows including 0, low/mid rows, max row, and nonzero ignored offset bits.
    rows = [0, 1, 17, 191, 1024, depth // 2, depth - 2, depth - 1]
    entries = []
    for idx, row in enumerate(rows):
        eng = idx % ENGINES
        off = (row << 10) | ((idx * 137) & 0x3FF) | ((idx & 3) << 36)
        kv_out, keys, values = make_kv(rng)
        entries.append((eng, off, kv_out, keys, values))

    # Overwrite row 17 to confirm latest store wins.
    kv_new, keys_new, values_new = make_kv(rng)
    entries_store = entries + [(2, entries[2][1], kv_new, keys_new, values_new)]
    entries[2] = (2, entries[2][1], kv_new, keys_new, values_new)

    # Pipelined stores across engines.
    for idx, (eng, off, kv_out, _, _) in enumerate(entries_store):
        prev_hit = 1 if idx > 0 else 0
        prev_off = entries_store[idx - 1][1] if idx > 0 else 0
        await ctx.step(
            lookup_valid=1,
            store=1,
            engine=eng,
            kv_out=kv_out,
            lookup_hit=prev_hit,
            kv_byte_offset=prev_off,
        )
    await ctx.step(lookup_hit=1, kv_byte_offset=entries_store[-1][1])

    # Miss on lookup_hit=0 must not assert valid.
    await ctx.step(lookup_valid=1, store=0, engine=1)
    miss = await ctx.step(lookup_hit=0, kv_byte_offset=entries[0][1])
    assert miss.valid == (0,) * ENGINES

    # Read each row on distinct engines and verify all 8 512-bit heads bit-exact.
    for eng, off, _, exp_keys, exp_values in entries:
        await ctx.step(lookup_valid=1, store=0, engine=eng)
        await ctx.step(lookup_hit=1, kv_byte_offset=off)
        ready = [0xFF if e == eng else 0x00 for e in range(ENGINES)]
        obs = await ctx.step(ready=ready)
        assert obs.valid[eng] == 0xFF
        assert all(obs.valid[e] == 0x00 for e in range(ENGINES) if e != eng)
        for b in range(8):
            assert ((obs.keys >> (512 * b)) & HEAD_MASK) == ((exp_keys >> (512 * b)) & HEAD_MASK)
            assert ((obs.values >> (512 * b)) & HEAD_MASK) == ((exp_values >> (512 * b)) & HEAD_MASK)

    idle = await ctx.step()
    assert idle.valid == (0,) * ENGINES


@cocotb.test()
async def test_kv_isolation_partial_ready_and_lookup_stall(dut):
    rng = random.Random(4096)
    ctx = SimContext(dut)
    await ctx.reset()

    records = []
    for e in range(ENGINES):
        off = (100 + e * 7) << 10
        kv_out, keys, values = make_kv(rng)
        await ctx.write_row(e, off, kv_out)
        records.append((e, off, kv_out, keys, values))

    for owner in range(ENGINES):
        next_owner = (owner + 1) % ENGINES
        _, off0, _, k0, v0 = records[owner]
        _, off1, _, k1, v1 = records[next_owner]
        _, off_w, kv_w, _, _ = records[(owner + 2) % ENGINES]

        # Pipeline read 0 (owner) then read 1 (next_owner).
        await ctx.step(lookup_valid=1, store=0, engine=owner)
        await ctx.step(lookup_valid=1, store=0, engine=next_owner, lookup_hit=1, kv_byte_offset=off0)

        # Partial ready[owner] != 0xFF while all other engines are 0xFF must hold outputs and stall read 1.
        for partial in (0x00, 0x01, 0x7F, 0xFE, 0x55):
            ready = [partial if e == owner else 0xFF for e in range(ENGINES)]
            stalled = await ctx.step(
                lookup_valid=1,
                store=1,
                engine=2,
                kv_out=kv_w,
                lookup_hit=1,
                kv_byte_offset=off1,
                ready=ready,
            )
            assert stalled.lookup_stall == 1
            assert stalled.valid[owner] == 0xFF
            assert all(stalled.valid[e] == 0x00 for e in range(ENGINES) if e != owner)
            assert stalled.keys == k0
            assert stalled.values == v0

        # Same-cycle consume (ready[owner]==0xFF) + read 1 hit: lookup_stall drops to 0.
        handoff = await ctx.step(
            lookup_valid=1,
            store=1,
            engine=2,
            kv_out=kv_w,
            lookup_hit=1,
            kv_byte_offset=off1,
            ready=0xFF << (8 * owner),
        )
        assert handoff.lookup_stall == 0
        assert handoff.valid[owner] == 0xFF
        assert handoff.keys == k0
        assert handoff.values == v0

        # Next cycle: zero-bubble handoff presents read 1 on next_owner, and waiting store hits.
        next_obs = await ctx.step(
            lookup_hit=1,
            kv_byte_offset=off_w,
            ready=0xFF << (8 * next_owner),
        )
        assert next_obs.lookup_stall == 0
        assert next_obs.valid[next_owner] == 0xFF
        assert all(next_obs.valid[e] == 0x00 for e in range(ENGINES) if e != next_owner)
        assert next_obs.keys == k1
        assert next_obs.values == v1

        idle = await ctx.step()
        assert idle.valid == (0,) * ENGINES


@cocotb.test()
async def test_back_to_back_handoff_and_mid_pending_reset(dut):
    rng = random.Random(8192)
    ctx = SimContext(dut)
    await ctx.reset()

    rows = [5, 19, 64, 300, 1500, 20000]
    stored = []
    for idx, row in enumerate(rows):
        off = row << 10
        kv_out, keys, values = make_kv(rng)
        await ctx.write_row(idx % ENGINES, off, kv_out)
        stored.append((off, keys, values))

    # Back-to-back zero-bubble reads across all engines with immediate ready[owner]=0xFF.
    read_seq = [(idx % ENGINES, *stored[idx % len(stored)]) for idx in range(12)]
    await ctx.step(lookup_valid=1, store=0, engine=read_seq[0][0])
    for idx, (eng, off, exp_k, exp_v) in enumerate(read_seq):
        next_valid = 1 if idx + 1 < len(read_seq) else 0
        next_eng = read_seq[idx + 1][0] if next_valid else 0
        ready = 0xFF << (8 * read_seq[idx - 1][0]) if idx > 0 else 0
        obs = await ctx.step(
            lookup_valid=next_valid,
            store=0,
            engine=next_eng,
            lookup_hit=1,
            kv_byte_offset=off,
            ready=ready,
        )
        assert obs.lookup_stall == 0
        if idx > 0:
            prev_eng, _, prev_k, prev_v = read_seq[idx - 1]
            assert obs.valid[prev_eng] == 0xFF
            assert all(obs.valid[e] == 0x00 for e in range(ENGINES) if e != prev_eng)
            assert obs.keys == prev_k
            assert obs.values == prev_v

    last_eng, _, last_k, last_v = read_seq[-1]
    last_obs = await ctx.step(ready=0xFF << (8 * last_eng))
    assert last_obs.valid[last_eng] == 0xFF
    assert last_obs.keys == last_k
    assert last_obs.values == last_v

    idle = await ctx.step()
    assert idle.valid == (0,) * ENGINES

    # Randomized traffic with random partial ready backpressure and occasional stalls.
    for cycle in range(80):
        do_lookup = 1 if rng.random() < 0.7 else 0
        is_store = 1 if rng.random() < 0.35 else 0
        eng = rng.randrange(ENGINES)
        kv_rand, _, _ = make_kv(rng)
        row = rng.choice(rows)
        off = (row << 10) | rng.randrange(1024)
        # Hold lookup_hit steady if stalled, mimicking upstream page translator.
        if cycle > 0 and int(dut.lookup_stall.value):
            hit = 1
            hit_off = prev_hit_off
        else:
            hit = 1 if (cycle > 0 and prev_valid and rng.random() < 0.85) else 0
            hit_off = off
        ready = [0xFF if rng.random() < 0.45 else rng.randrange(256) for _ in range(ENGINES)]
        obs = await ctx.step(
            lookup_valid=do_lookup,
            store=is_store,
            engine=eng,
            kv_out=kv_rand,
            lookup_hit=hit,
            kv_byte_offset=hit_off,
            ready=ready,
        )
        if not obs.lookup_stall:
            prev_valid = do_lookup
        prev_hit_off = hit_off

    # Drain any pending read, then trigger mid-pending rst_n=0 while stalled by a second read.
    await ctx.step(ready=[0xFF] * ENGINES)
    assert ctx.model.valid == (0,) * ENGINES

    await ctx.step(lookup_valid=1, store=0, engine=1)
    await ctx.step(lookup_valid=1, store=0, engine=3, lookup_hit=1, kv_byte_offset=stored[0][0])
    pre_rst = await ctx.step(
        rst_n=0,
        lookup_hit=1,
        kv_byte_offset=stored[1][0],
        ready=0xFE << 8,
    )
    assert pre_rst.lookup_stall == 1
    assert pre_rst.valid[1] == 0xFF

    await ctx.reset(cycles=2)
    clean_off = stored[2][0]
    clean_kv, clean_k, clean_v = make_kv(rng)
    await ctx.write_row(0, clean_off, clean_kv)
    await ctx.step(lookup_valid=1, store=0, engine=2)
    await ctx.step(lookup_hit=1, kv_byte_offset=clean_off)
    after = await ctx.step(ready=0xFF << (8 * 2))
    assert after.valid[2] == 0xFF
    assert after.keys == clean_k
    assert after.values == clean_v
    assert (await ctx.step()).valid == (0,) * ENGINES


def test_grid_kv_sram(tmp_path):
    root = Path(__file__).resolve().parents[1]
    sim = os.getenv("SIM", "verilator")
    build_args = ["-Wall", "-Wno-TIMESCALEMOD"] if sim == "verilator" else []
    run_sim(
        tmp_path,
        "tb.test_grid_kv_sram",
        "grid_kv_sram",
        sim=sim,
        sources=[root / "rtl/mem/grid_kv_sram.sv"],
        parameters={"ENGINES": ENGINES, "PAGES": PAGES},
        timescale=("1ns", "1ps"),
        build_args=build_args,
    )
