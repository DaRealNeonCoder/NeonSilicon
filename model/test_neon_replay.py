import pytest
from tools.neon_gemm_trial import patch
from tools.neon_replay import audit, route_records, swaps


def test_share_flag_preserves_default():
    src = '''def librelane_synth(
    d,
    booth=False,
):
    d.run_pass("share")  # Share logic across the design

def run(d, config):
    librelane_synth(
        d,
        booth=config["SYNTH_MUL_BOOTH"],
    )
'''
    scope = {}
    exec(patch(src), scope)
    calls = []
    driver = type("Driver", (), {"run_pass": staticmethod(calls.append)})()
    for flag in [True, False]:
        scope["run"](driver, dict(SYNTH_SHARE_RESOURCES=flag, SYNTH_MUL_BOOTH=False))
    assert calls == ["share"]
    with pytest.raises(ValueError):
        patch(patch(src))
    with pytest.raises(ValueError):
        patch(src, fast_map=True)
    mapping = src + '''
def map_cells(d, abc_script, libs):
    d.run_pass(
            "abc",
            "-script",
            abc_script,
            *libs,
    )
'''
    for fast, expected in [(False, ("-script", "delay.abc")), (True, ("-fast",))]:
        exec(patch(mapping, fast_map=fast), scope)
        args = []
        driver = type("Driver", (), {"run_pass": staticmethod(lambda *a: args.extend(a))})()
        scope["map_cells"](driver, "delay.abc", ["-liberty", "cells.lib"])
        assert args == ["abc", *expected, "-liberty", "cells.lib"]


def test_swap_guard():
    cell = "sky130_fd_sc_hd__buf_"
    edit = dict(before=cell + "1", after=cell + "2")
    assert "swapMaster" in swaps({"place1": edit})
    with pytest.raises(ValueError):
        swaps({"place1": dict(edit, after="sky130_fd_sc_hd__inv_2")})
    with pytest.raises(ValueError):
        swaps({"[unsafe]": edit})


def test_guide_must_cover_escaped_bus(tmp_path):
    (tmp_path / "openroad.log").write_text("NEON_SELECTED_NET bus\\[0\\]\n")
    guide = tmp_path / "changes.guide"
    guide.write_text("bus[0]\n(\n)\n")
    with pytest.raises(ValueError):
        audit(tmp_path)
    guide.write_text("bus\\[0\\]\n(\n)\n")
    assert not audit(tmp_path)["detailed"]


def test_neighbor_routing_changes(tmp_path):
    (tmp_path / "openroad.log").write_text("NEON_SELECTED_NET a\nNEON_REPLAY_DONE\n")
    (tmp_path / "changes.guide").write_text("a\n(\n)\n")
    a = "met1 ( 1 2 ) ( 2 * )"
    b = "met2 ( 3 4 ) ( 5 * )"
    for filename, branches, endpoint in [("before", [a,b], 2), ("routed", [b,a], 3)]:
        (tmp_path / f"{filename}.def").write_text(
            f"NETS 2 ;\n- a + ROUTED {' NEW '.join(branches)} ;\n"
            f"- b + ROUTED met3 ( 1 2 ) ( {endpoint} * ) ;\nEND NETS\n")
    assert audit(tmp_path)["changed_outside_selection"] == ["b"]
    (tmp_path / "partial.def").write_text("NETS 1 ;\nEND NETS\n")
    with pytest.raises(ValueError):
        route_records(tmp_path / "partial.def")

