import pytest

from tools.neonbench import compare, projections
from tools.neon_explore import Search, explore, mapped_delays, routed_blocks, search
from tools import neon_cost


def test_explorer_matches_benchmark_and_package():
    rows = search(Search(streams=128))
    bench = projections(2048)
    for r in rows:
        if r["rtl"]["ENGINES"] == 16:
            assert r["aggregate_tps"] == bench[f"neonGrid-{r['tiles']}T-128S"]["aggregate_tps"]
        part = list(neon_cost.packages())[2 if r["tiles"] == 128 else 3]
        assert (r["area_mm2"], r["usd"]) == part.estimate(neon_cost.BASE)
        assert r["peak_seed_watts"] is None


def test_right_sizing_and_long_context():
    fixed = search(Search(streams=64))[0]
    small = search(Search(streams=64, resize=True))[0]
    assert small["rtl"]["KV_PAGES"] * small["rtl"]["C"] == 8192
    assert small["aggregate_tps"] == fixed["aggregate_tps"]
    assert small["sram_gb"] < fixed["sram_gb"]
    assert not search(Search(streams=128, context=2049))
    long = search(Search(streams=128, context=32768, resize=True))
    assert len(long) == 4
    for r in long:
        assert r["rtl"]["C"] * r["rtl"]["KV_PAGES"] == 262144
    assert {r["tiles"] for r in search(Search(streams=66))} == {128}


def test_dense_balanced_batches():
    rows = search(Search(dense=True))
    assert len(rows) == 192
    assert all(r["streams"] % r["rtl"]["C"] == 0 for r in rows)


def test_constraints_and_power():
    for limit in ("max_area", "max_usd", "max_sram"):
        assert not search(Search(**{limit: 1}))
    with pytest.raises(ValueError, match="power"):
        search(Search(max_watts=100))
    scenario = dict(streams=128, other_watts=100, pj_per_byte=1)
    assert not search(Search(**scenario, max_watts=100))
    full = search(Search(**scenario))[0]
    half = search(Search(**scenario, ghz=.75))[0]
    assert full["aggregate_tps"] == 2 * half["aggregate_tps"]
    assert full["peak_seed_watts"] - 100 == pytest.approx(2 * (half["peak_seed_watts"] - 100))


def test_seeds_and_mapping(tmp_path):
    winner = search(Search(streams=128, seeds=3))[0]
    assert len(winner["seed_tps"]) == 3
    assert winner["worst_stream_mean"] == min(winner["seed_tps"]) / 128
    assert not search(Search(streams=128, seeds=3, minimum=winner["worst_stream_mean"] + 1))
    for top in ("mxdot_fma", "grid_acc"):
        (tmp_path / f"{top}.log").write_text(
            f"ABC: WireLoad = none Delay = 2000.0 ps\nChip area for module '\\{top}': 100\n")
    assert max(mapped_delays(tmp_path).values()) == 2000
    (tmp_path / "grid_acc.log").write_text("ABC: Delay = 1 ps")
    with pytest.raises(ValueError, match="incomplete"):
        mapped_delays(tmp_path)


def test_routed_reports(tmp_path):
    for top in ("grid_acc", "mxdot_fma"):
        folder = tmp_path / top
        folder.mkdir()
        (folder / "drc.rpt").touch()
        (folder / "routed.spef").write_text("*SPEF\n*D_NET net 1\n")
        (folder / "route.log").write_text("incomplete\n")
        log = folder / "sta.log"
        log.write_text("core_clk period_min = 1000.00\n"
                       f"NEON_EXTRACTED {top}\ncore_clk period_min = 2100.00\n"
                       "worst slack max 300.000\nworst slack min 5.001\nNEON_DONE\n")
    assert routed_blocks(tmp_path)["grid_acc"]["period_ps"] == 2100
    with pytest.raises(ValueError, match="incomplete"):
        routed_blocks(tmp_path, global_only=True)
    (folder / "drc.rpt").write_text("short")
    with pytest.raises(ValueError, match="violations"):
        routed_blocks(tmp_path)
    (folder / "drc.rpt").write_text("")
    log.write_text(log.read_text().replace("5.001", "-0.001"))
    with pytest.raises(ValueError, match="hold"):
        routed_blocks(tmp_path)
    log.write_text(log.read_text().replace("NEON_DONE", ""))
    with pytest.raises(ValueError, match="incomplete"):
        routed_blocks(tmp_path)


def test_explore_constraints():
    rows = explore(2048, 680, 128)
    assert rows and rows == sorted(rows, reverse=True)
    for rate, mean, tiles, engines, streams in rows:
        assert mean == rate / streams and mean >= 680
        assert tiles == 128 and engines in (8, 16)


def test_sram_profiles():
    rows = projections(2048)
    assert len(rows) == 6
    for row in rows.values():
        assert row["aggregate_tps"] > 0
        assert row["per_stream_tps"] * row["streams"] == row["aggregate_tps"]
    assert all(delta == 0 for delta in compare(rows, rows).values())
    name = "neonGrid-256T-128S"
    baseline = {**rows, name: dict(rows[name], aggregate_tps=rows[name]["aggregate_tps"]/2)}
    assert compare(rows, baseline)[name] == 100
    baseline[name]["context"] = 512
    with pytest.raises(ValueError, match="context"):
        compare(rows, baseline)
    with pytest.raises(ValueError, match="profiles"):
        compare(rows, {})


@pytest.mark.parametrize("context", [0, 2049])
def test_invalid_context(context):
    with pytest.raises(ValueError, match="128-stream"):
        projections(context)
