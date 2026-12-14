import json
import os
from types import SimpleNamespace

import pytest

from tb import grid_sim
from tb.grid_sim import cache_key


def test_cache_inputs(tmp_path):
    a, b = tmp_path / "a.sv", tmp_path / "b.sv"
    a.write_text("module a; endmodule")
    b.write_text("module b; endmodule")
    opts = {"width": 16, "version": "v1"}
    first = cache_key([a, b], opts)
    assert first and first == cache_key([a, b], opts)
    assert first != cache_key([b, a], opts)
    assert first != cache_key([a, b], dict(opts, width=32))
    assert first != cache_key([a, b], dict(opts, version="v2"))
    b.write_text("module c; endmodule")
    assert first != cache_key([a, b], opts)
    b.write_text('`include "header.svh"')
    assert cache_key([a, b], opts) is None


@pytest.fixture
def sim(tmp_path, monkeypatch):
    """Stand in for Verilator, keeping the actual cache and file operations."""
    cache = tmp_path / "cache"
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    monkeypatch.setenv("NEON_CACHE_TRACE", str(trace))
    monkeypatch.setenv("NEON_CACHE", "1")
    monkeypatch.delenv("CI", raising=False)
    # Keep the real preprocessor for dependency checks. Only stub the version.
    check_output = grid_sim.subprocess.check_output

    def command(argv, **kwargs):
        if argv == ["verilator", "--version"]:
            return "Verilator v1"
        return check_output(argv, **kwargs)

    monkeypatch.setattr(grid_sim.subprocess, "check_output", command)
    source = tmp_path / "unit.sv"
    source.write_text("module unit; endmodule")
    state = SimpleNamespace(source=source, cache=cache / "neonsilicon/v1",
                            builds=[], runs=[], edit=None, edit_target=source,
                            directory=tmp_path / "work")
    state.directory.mkdir()

    def build(*, sources, build_dir, hdl_toplevel, **kwargs):
        state.builds.append(build_dir)
        binary = build_dir / hdl_toplevel
        binary.write_text(f"build {len(state.builds)}")
        binary.chmod(0o755)
        if state.edit is not None:
            state.edit_target.write_text(state.edit)

    def test(*, build_dir, hdl_toplevel, **kwargs):
        binary = build_dir / hdl_toplevel
        state.runs.append((build_dir, binary.read_text()))
        # Mutating the private copy must never affect a later cache hit.
        binary.write_text("changed")

    def run(**kwargs):
        grid_sim.run_grid(state.directory, "tb.test_unit", "unit", [source], **kwargs)
        lines = trace.read_text().splitlines()
        assert len(lines) == len(state.runs)
        event = json.loads(lines[-1])
        assert event["top"] == "unit" and event["elapsed_s"] >= 0
        assert event["module"] == "tb.test_unit"
        return event

    state.run = run
    monkeypatch.setattr(grid_sim, "get_runner", lambda name: SimpleNamespace(build=build, test=test))
    return state


def test_warm_hit_still_runs_in_isolation(sim):
    cold, warm = sim.run(), sim.run()
    assert (cold["status"], warm["status"]) == ("miss", "hit")
    assert cold["key"] == warm["key"] and cold["key"]
    assert cold["bytes"] == warm["bytes"] == len("build 1")
    assert len(sim.builds) == 1
    assert [binary for _, binary in sim.runs] == ["build 1", "build 1"]
    assert sim.runs[0][0] != sim.runs[1][0]


def test_same_directory_miss_ignores_stale_executable(sim):
    (sim.directory / "unit").write_text("stale")
    first = sim.run()
    sim.source.write_text("module unit; wire changed; endmodule")
    second = sim.run()
    third = sim.run(parameters={"WIDTH": 32})
    assert len({first["key"], second["key"], third["key"]}) == 3
    assert [binary for _, binary in sim.runs] == ["build 1", "build 2", "build 3"]


@pytest.mark.parametrize("mode", ["CI", "NEON_CACHE", "include"])
def test_bypass_always_rebuilds(sim, monkeypatch, mode):
    sim.run()
    if mode == "include":
        sim.source.write_text('`include "header.svh"')
    else:
        monkeypatch.setenv(mode, "0" if mode == "NEON_CACHE" else "true")
    (sim.directory / "unit").write_text("stale")
    for _ in range(2):
        event = sim.run()
        assert event["status"] == "bypass" and event["key"] is None
    assert [binary for _, binary in sim.runs] == ["build 1", "build 2", "build 3"]
    assert len(list(sim.cache.glob("[0-9a-f]" * 64))) == 1


def test_source_edit_during_compilation_prevents_publication(sim):
    original = sim.source.read_text()
    sim.edit = "// edited during compilation"
    sim.run()
    sim.edit = None
    assert sim.run()["status"] == "miss"
    sim.source.write_text(original)
    assert sim.run()["status"] == "miss"
    assert len(sim.builds) == 3


def test_formal_include_obeys_verilator_defines(sim):
    sim.source.write_text('module unit;\n`ifdef FORMAL\n`include "formal.svh"\n`endif\nendmodule\n')
    options = dict(includes=[sim.source.parent], build_args=["-Wno-TIMESCALEMOD"])
    assert sim.run(**options)["status"] == "miss"
    assert sim.run(**options)["status"] == "hit"
    formal = dict(options, defines={"FORMAL": 1})
    missing = sim.run(**formal)
    assert missing["status"] == "bypass" and missing["bypass_reason"] == "dependencies"
    header = sim.source.with_name("formal.svh")
    header.write_text("wire check_a;\n")
    active = sim.run(**formal)
    assert active["status"] == "miss"
    header.write_text("wire check_b;\n")
    changed = sim.run(**formal)
    assert changed["status"] == "miss" and changed["key"] != active["key"]
    assert sim.run(**options)["status"] == "hit"


def test_nested_header_edit_shadow_and_removal(sim, tmp_path):
    first, second = tmp_path / "priority", tmp_path / "fallback"
    first.mkdir()
    second.mkdir()
    sim.source.write_text('module unit;\n`include "outer.svh"\nendmodule\n')
    (second / "outer.svh").write_text('`include "leaf.svh"\n')
    leaf = second / "leaf.svh"
    leaf.write_text("wire original;\n")
    options = dict(includes=[first, second])
    cold = sim.run(**options)
    assert cold["status"] == "miss" and sim.run(**options)["status"] == "hit"
    leaf.write_text("wire changed;\n")
    edited = sim.run(**options)
    shadow = first / "leaf.svh"
    shadow.write_text("wire preferred;\n")
    preferred = sim.run(**options)
    assert edited["status"] == preferred["status"] == "miss"
    assert len({cold["key"], edited["key"], preferred["key"]}) == 3
    shadow.unlink()
    restored = sim.run(**options)
    assert restored["status"] == "hit" and restored["key"] == edited["key"]
    leaf.unlink()
    assert sim.run(**options)["status"] == "bypass"


def test_header_edit_during_build_prevents_publication(sim):
    sim.source.write_text('module unit;\n`include "value.svh"\nendmodule\n')
    sim.edit_target = sim.source.with_name("value.svh")
    original = "wire original;\n"
    sim.edit_target.write_text(original)
    sim.edit = "wire changed;\n"
    options = dict(includes=[sim.source.parent])
    assert sim.run(**options)["status"] == "miss"
    assert not list(sim.cache.glob("[0-9a-f]" * 64))
    sim.edit = None
    assert sim.run(**options)["status"] == "miss"
    sim.edit_target.write_text(original)
    assert sim.run(**options)["status"] == "miss"


def test_unsupported_preprocessor_arguments_bypass(sim):
    sim.source.write_text('module unit;\n`include "value.svh"\nendmodule\n')
    sim.source.with_name("value.svh").write_text("wire value;\n")
    args = sim.source.with_name("files.f")
    args.write_text("+define+EXTERNAL=1\n")
    event = sim.run(includes=[sim.source.parent], build_args=["-f", str(args)])
    assert event["status"] == "bypass" and event["key"] is None
    assert event["bypass_reason"] == "dependencies"


def test_retained_executables_bounded(sim):
    sim.cache.mkdir(parents=True)
    unrelated = sim.cache / "notes.txt"
    unrelated.write_text("keep")
    oldest = sim.cache / sim.run()["key"]
    os.utime(oldest, (1, 1))
    for width in range(1, 36):
        assert sim.run(parameters={"WIDTH": width})["status"] == "miss"
    assert len(list(sim.cache.glob("[0-9a-f]" * 64))) == 32
    assert not oldest.exists()
    assert unrelated.read_text() == "keep"


@pytest.mark.parametrize("backend", ["verilator", "icarus"])
def test_run_sim_build_and_test_options(sim, monkeypatch, backend):
    builds, tests = [], []

    def build(**kwargs):
        builds.append(kwargs)
        (kwargs["build_dir"] / "unit").write_text("compiled")

    def runner(name):
        assert name == backend
        return SimpleNamespace(build=build, test=lambda **kw: tests.append(kw))

    monkeypatch.setattr(grid_sim, "get_runner", runner)
    for seed in ("1", "2"):
        grid_sim.run_sim(sim.directory, "tb.test_unit", "unit", [str(sim.source)],
                          sim=backend, parameters={"W": 8}, extra_env={"SEED": seed})
    assert len(builds) == (1 if backend == "verilator" else 2)
    assert all(b["parameters"] == {"W": 8} and "extra_env" not in b and "timescale" not in b
               for b in builds)
    assert [t["extra_env"] for t in tests] == [{"SEED": "1"}, {"SEED": "2"}]
    assert tests[0]["build_dir"] != tests[1]["build_dir"]
    if backend == "icarus":
        assert not sim.cache.exists()
