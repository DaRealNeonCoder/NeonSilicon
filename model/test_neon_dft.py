"""Pytest suite for tools/neon_dft.py (Phase D1: scan insertion, SAT-ATPG, AutoMBIST).

Covers:
- Pure-Python CDCL SAT solver & commercial-clean backend selection.
- Tseitin CNF encodings (brute-force truth-table verification).
- Scan-FF extraction, balanced chain partitioning, multi-clock scan stitching
  with lockup latches, scan SDC + STIL emission.
- SAT-ATPG (stuck-at + LOC transition-delay) with fault simulation,
  vector compaction, and real fault-coverage numbers on Yosys netlists.
- SRAM AutoMBIST March-C- generator matching tools/neon_sram_macro.py conventions,
  simulated with Icarus Verilog: healthy PASS, injected stuck-at FAIL -> BIRA ->
  BISR repair PASS, functional read/write of repaired row.
- CLI entrypoint (``python3 tools/neon_dft.py ...``).

Run from the repo root (inside WSL Ubuntu-24.04 with ``source env.sh``):
    python3 -m pytest model/test_neon_dft.py -v
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from tools import neon_dft as dft
from tools.neon_dft import (
    CDCLSolver,
    extract_comb_circuit,
    extract_flip_flops,
    generate_and_verify_mbist,
    generate_mbist_sv,
    generate_mbist_tb,
    insert_scan_chains,
    run_full_dft_flow,
    run_sat_atpg,
    solve_cnf,
    synthesize_to_gate_json,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "neon_dft.py"
BUILD_DIR = REPO_ROOT / "build" / "dft" / "tests"

HAVE_YOSYS = shutil.which("yosys") is not None
HAVE_IVERILOG = shutil.which("iverilog") is not None and shutil.which("vvp") is not None

RTL_E2M1 = REPO_ROOT / "rtl" / "mx" / "e2m1_mul.sv"


# ---------------------------------------------------------------------------
# Helpers: synthetic Yosys-JSON style gate netlists
# ---------------------------------------------------------------------------

def _two_clock_module() -> dict:
    """2-FF, 2-clock-domain toy netlist: q_a=reg(d,clk_a); q_b=reg(q_a,clk_b); y=q_a&q_b."""
    return {
        "ports": {
            "clk_a": {"direction": "input", "bits": [2]},
            "clk_b": {"direction": "input", "bits": [3]},
            "d": {"direction": "input", "bits": [4]},
            "y": {"direction": "output", "bits": [7]},
            "q_b": {"direction": "output", "bits": [6]},
        },
        "cells": {
            "ff_a": {
                "type": "$_DFF_P_",
                "connections": {"C": [2], "D": [4], "Q": [5]},
                "port_directions": {"C": "input", "D": "input", "Q": "output"},
            },
            "ff_b": {
                "type": "$_DFF_P_",
                "connections": {"C": [3], "D": [5], "Q": [6]},
                "port_directions": {"C": "input", "D": "input", "Q": "output"},
            },
            "and1": {
                "type": "$_AND_",
                "connections": {"A": [5], "B": [6], "Y": [7]},
                "port_directions": {"A": "input", "B": "input", "Y": "output"},
            },
        },
        "netnames": {
            "clk_a": {"bits": [2], "hide_name": 0},
            "clk_b": {"bits": [3], "hide_name": 0},
            "d": {"bits": [4], "hide_name": 0},
            "q_a": {"bits": [5], "hide_name": 0},
            "q_b": {"bits": [6], "hide_name": 0},
            "y": {"bits": [7], "hide_name": 0},
        },
    }


def _comb_module() -> dict:
    """Pure-comb toy netlist: y = (a & b) ^ c."""
    return {
        "ports": {
            "a": {"direction": "input", "bits": [2]},
            "b": {"direction": "input", "bits": [3]},
            "c": {"direction": "input", "bits": [4]},
            "y": {"direction": "output", "bits": [6]},
        },
        "cells": {
            "and1": {
                "type": "$_AND_",
                "connections": {"A": [2], "B": [3], "Y": [5]},
                "port_directions": {"A": "input", "B": "input", "Y": "output"},
            },
            "xor1": {
                "type": "$_XOR_",
                "connections": {"A": [5], "B": [4], "Y": [6]},
                "port_directions": {"A": "input", "B": "input", "Y": "output"},
            },
        },
        "netnames": {},
    }


def _write_gate_json(path: Path, top: str, module: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"modules": {top: module}}), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Pillar 2 core: CDCL solver & Tseitin CNF
# ---------------------------------------------------------------------------

class TestSatSolver:
    def test_cdcl_sat_simple(self) -> None:
        s = CDCLSolver(num_vars=2)
        s.add_clause([1, 2])
        s.add_clause([-1, 2])
        status, model = s.solve()
        assert status == "SAT"
        assert model[1] != 1 or model[2] == 1  # (1|2)
        sat = (model[1] or model[2]) and ((not model[1]) or model[2])
        assert sat

    def test_cdcl_unsat(self) -> None:
        s = CDCLSolver(num_vars=3)
        s.add_clause([1, 2])
        s.add_clause([-1])
        s.add_clause([-2])
        status, _ = s.solve()
        assert status == "UNSAT"

    def test_cdcl_large_chain(self) -> None:
        # x1 -> x2 -> ... -> xN, plus xN forced 0 and x1 forced 1: UNSAT
        n = 30
        s = CDCLSolver(num_vars=n, max_conflicts=100000)
        for i in range(1, n):
            s.add_clause([-i, i + 1])
        s.add_clause([1])
        s.add_clause([-n])
        status, _ = s.solve()
        assert status == "UNSAT"

    def test_solve_cnf_backend(self) -> None:
        status, model = solve_cnf(2, [[1, 2], [-1, 2]], solver="python_cdcl")
        assert status == "SAT"
        status2, _ = solve_cnf(1, [[1], [-1]], solver="python_cdcl")
        assert status2 == "UNSAT"

    def test_detect_solver_is_commercial_clean(self) -> None:
        backend = dft.detect_sat_solver("auto")
        assert backend in ("cadical", "kissat", "python_cdcl")

    @pytest.mark.parametrize(
        "ctype,in_count",
        [
            ("$_NOT_", 1), ("$_BUF_", 1), ("$_AND_", 2), ("$_OR_", 2),
            ("$_XOR_", 2), ("$_NAND_", 2), ("$_NOR_", 2), ("$_XNOR_", 2),
            ("$_ANDNOT_", 2), ("$_ORNOT_", 2), ("$_MUX_", 3),
        ],
    )
    def test_tseitin_matches_truth_table(self, ctype: str, in_count: int) -> None:
        """Brute-force verify the Tseitin encoding of every supported gate."""
        import itertools

        def gate_eval(vals: tuple[int, ...]) -> int:
            return dft._eval_gate_mask(ctype, tuple(v for v in vals), 1) & 1

        in_vars = tuple(range(1, in_count + 1))
        y = in_count + 1
        for combo in itertools.product((0, 1), repeat=in_count):
            clauses: list[list[int]] = []
            dft._tseitin_gate(clauses, ctype, in_vars, y)
            fixed = [[lit if v else -lit] for lit, v in zip(in_vars, combo)]
            # y forced to the reference truth value must be SAT, opposite UNSAT
            expect = gate_eval(combo)
            st_sat, _ = solve_cnf(y, clauses + fixed + [[y if expect else -y]], solver="python_cdcl")
            st_bad, _ = solve_cnf(y, clauses + fixed + [[-y if expect else y]], solver="python_cdcl")
            assert st_sat == "SAT", f"{ctype} {combo} y={expect}"
            assert st_bad == "UNSAT", f"{ctype} {combo} y={expect}"


# ---------------------------------------------------------------------------
# Pillar 1: FF extraction, chain partition, scan stitching
# ---------------------------------------------------------------------------

class TestScanInsertion:
    def test_extract_flip_flops(self) -> None:
        ffs = extract_flip_flops(_two_clock_module())
        assert len(ffs) == 2
        by_q = {ff.q_bit: ff for ff in ffs}
        assert by_q[5].clk_name == "clk_a"
        assert by_q[6].clk_name == "clk_b"
        assert by_q[5].clk_edge == "posedge"

    def test_partition_balanced_chains(self) -> None:
        ffs = extract_flip_flops(_two_clock_module())
        chains = dft._partition_balanced_chains(ffs, 2)
        assert len(chains) == 2
        assert sorted(len(c) for c in chains) == [1, 1]

    def test_insert_scan_chains_single_chain_lockup(self, tmp_path: Path) -> None:
        gj = _write_gate_json(tmp_path / "g.json", "tc", _two_clock_module())
        rep = insert_scan_chains(gj, "tc", tmp_path / "out", num_chains=1, pdk="generic")
        assert rep.measurement_kind == "post_synth_extracted"
        assert rep.total_ffs == 2
        assert rep.scan_ffs_inserted == 2
        assert rep.num_chains == 1
        assert rep.max_chain_length == 2
        assert rep.clock_domains == ["clk_a", "clk_b"]
        # clk_a -> clk_b crossing inside the chain requires one lockup latch
        assert rep.lockup_latches_inserted == 1
        ll = rep.chains[0].lockup_latches[0]
        assert ll.src_clk == "clk_a" and ll.dst_clk == "clk_b"
        assert ll.latch_type in ("neon_lockup_latch_n", "neon_lockup_latch_p")

        scan_v = Path(rep.files["scan_verilog"])
        text = scan_v.read_text(encoding="utf-8")
        assert "u_lockup_c0" in text
        assert "neon_sdff_p" in text
        assert "scan_en" in text and "scan_in" in text and "scan_out" in text

        sdc = Path(rep.files["scan_sdc"]).read_text(encoding="utf-8")
        assert "scan_shift" in sdc and "scan_capture" in sdc
        assert "set_case_analysis 1 [get_ports scan_en]" in sdc

        stil = Path(rep.files["scan_stil"]).read_text(encoding="utf-8")
        assert "ScanStructures" in stil
        assert "ScanChain \"chain_0\"" in stil
        assert "Lockup latches inserted at clock-domain crossings" in stil

    def test_insert_scan_chains_two_chains_balanced(self, tmp_path: Path) -> None:
        gj = _write_gate_json(tmp_path / "g.json", "tc", _two_clock_module())
        rep = insert_scan_chains(gj, "tc", tmp_path / "out2", num_chains=2, pdk="sky130")
        assert rep.num_chains == 2
        assert {ch.length for ch in rep.chains} == {1, 1}
        # one chain holds only clk_a FF, the other only clk_b FF -> no crossing
        assert rep.lockup_latches_inserted == 0
        assert rep.pdk_cell_map["sdff_p"] == "sky130_fd_sc_hd__sdfxtp_1"

    def test_comb_only_design_has_no_chains(self, tmp_path: Path) -> None:
        gj = _write_gate_json(tmp_path / "g.json", "cc", _comb_module())
        rep = insert_scan_chains(gj, "cc", tmp_path / "outc")
        assert rep.total_ffs == 0
        assert rep.num_chains == 0
        text = Path(rep.files["scan_verilog"]).read_text(encoding="utf-8")
        assert "assign scan_out = scan_in;" in text


# ---------------------------------------------------------------------------
# Pillar 2: SAT-ATPG on synthetic and real Yosys netlists
# ---------------------------------------------------------------------------

class TestAtpg:
    def _atpg_on(self, tmp_path: Path, module: dict, top: str, **kw):
        gj = _write_gate_json(tmp_path / f"{top}_g.json", top, module)
        return run_sat_atpg(gj, top, out_dir=tmp_path / f"{top}_atpg", **kw)

    @pytest.mark.parametrize("size", [1, 3, 64])
    def test_partitioned_sat_without_random_seed(self, tmp_path: Path, size: int) -> None:
        rep = self._atpg_on(tmp_path, _comb_module(), "cc", random_patterns=0,
                            partition_size=size)
        assert rep.detected_faults == rep.total_faults > 0
        evidence = json.loads((tmp_path / "cc_atpg/cc_atpg_patterns.json").read_text())
        assert evidence["sat_partitions"] == (rep.total_faults + size - 1) // size
        assert evidence["residual_faults"] == rep.total_faults

    def test_atpg_full_coverage_comb(self, tmp_path: Path) -> None:
        rep = self._atpg_on(tmp_path, _comb_module(), "cc")
        assert rep.measurement_kind == "post_synth_extracted"
        assert rep.total_faults > 0
        assert rep.detected_faults == rep.total_faults
        assert rep.fault_coverage_pct == 100.0
        assert rep.compacted_vectors >= 1
        assert rep.compacted_vectors <= rep.raw_vectors

    def test_atpg_full_coverage_sequential(self, tmp_path: Path) -> None:
        rep = self._atpg_on(tmp_path, _two_clock_module(), "tc")
        assert rep.total_faults > 0
        assert rep.fault_coverage_pct >= 99.0
        assert rep.ppi_bits == 2
        assert rep.compacted_vectors >= 1

    def test_atpg_tdf(self, tmp_path: Path) -> None:
        rep = self._atpg_on(tmp_path, _comb_module(), "cc", include_tdf=True, max_tdf_faults=16)
        assert rep.tdf_summary is not None
        assert rep.tdf_summary["fault_model"] == "transition_delay_loc"
        assert rep.tdf_summary["total_faults"] > 0
        assert rep.tdf_summary["detected_faults"] == rep.tdf_summary["total_faults"]

    def test_atpg_patterns_file(self, tmp_path: Path) -> None:
        rep = self._atpg_on(tmp_path, _comb_module(), "cc")
        pat = json.loads(Path(rep.files["patterns_json"]).read_text(encoding="utf-8"))
        assert pat["measurement_kind"] == "post_synth_extracted"
        assert len(pat["vectors"]) == rep.compacted_vectors


# ---------------------------------------------------------------------------
# End-to-end on real RTL (requires Yosys)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAVE_YOSYS, reason="yosys not available")
class TestRealRtlFlow:
    def test_e2m1_mul_scan_atpg(self, tmp_path: Path) -> None:
        assert RTL_E2M1.is_file()
        summary = run_full_dft_flow(
            rtl_files=[RTL_E2M1],
            top="e2m1_mul",
            out_dir=tmp_path / "e2m1",
            params={"W": 4},
            num_chains=1,
            include_tdf=False,
        )
        assert summary["measurement_kind"] == "post_synth_extracted"
        assert summary["scan"]["measurement_kind"] == "post_synth_extracted"
        assert summary["atpg"]["measurement_kind"] == "post_synth_extracted"
        assert summary["atpg"]["license_policy"].startswith("commercial-clean")
        assert summary["atpg"]["total_faults"] > 0
        assert summary["atpg"]["fault_coverage_pct"] >= 99.0
        assert summary["atpg"]["compacted_vectors"] >= 1
        assert Path(summary["report_json"]).is_file()

    def test_synthesize_to_gate_json(self, tmp_path: Path) -> None:
        gj, frontend, _ = synthesize_to_gate_json([RTL_E2M1], "e2m1_mul", tmp_path, params={"W": 4})
        assert gj.is_file()
        data = json.loads(gj.read_text(encoding="utf-8"))
        assert "e2m1_mul" in data["modules"]


# ---------------------------------------------------------------------------
# Pillar 3: AutoMBIST March-C- + BIRA/BISR
# ---------------------------------------------------------------------------

class TestMbist:
    MARGS = dict(macro_name="neon_sram_w64d256", depth=256, width=64, spare_rows=2)

    def test_mbist_sv_matches_sram_macro_conventions(self) -> None:
        sv = generate_mbist_sv(**self.MARGS)
        # Ports instantiated on the SRAM must match tools/neon_sram_macro.py generate_sv
        for sig in ("clk", "ce_in", "we_in", "addr_in", "wd_in", "rd_out"):
            assert sig in sv
        assert "module mbist_neon_sram_w64d256" in sv
        # March-C- elements: w0; r0,w1; r1,w0; r0,w1; r1,w0; r0
        for st in ("ST_M0_W0", "ST_M1_R0", "ST_M1_W1", "ST_M2_R1", "ST_M2_W0",
                   "ST_M3_R0", "ST_M3_W1", "ST_M4_R1", "ST_M4_W0", "ST_M5_R0"):
            assert st in sv
        # BIRA/BISR essentials
        assert "remap_valid" in sv and "spare_mem" in sv and "bira_repairable" in sv
        assert "SPARE_ROWS" in sv

    def test_mbist_tb_is_self_checking(self) -> None:
        tb = generate_mbist_tb(**self.MARGS, fault_addr=17, fault_bit=5)
        assert "MBIST_PHASE1_HEALTHY_PASS" in tb
        assert "MBIST_PHASE2_FAULT_DETECTED_AND_BIRA_REPAIRED" in tb
        assert "MBIST_PHASE3_BISR_RETEST_PASS" in tb
        assert "MBIST_PHASE4_FUNC_REPAIR_PASS" in tb
        assert "AUTOMBIST_ALL_PASS" in tb
        assert "$fatal(1" in tb
        assert "FAULT_ADDR" in tb and "FAULT_BIT" in tb

    def test_mbist_sv_generation_no_sim(self, tmp_path: Path) -> None:
        rep = generate_and_verify_mbist(
            **self.MARGS, pdk="asap7", out_dir=tmp_path, simulate=False
        )
        assert rep.measurement_kind == "rtl_generated"
        for key in ("sram_sv", "mbist_sv", "tb_sv"):
            assert Path(rep.files[key]).is_file()

    @pytest.mark.skipif(not HAVE_IVERILOG, reason="iverilog/vvp not available")
    def test_mbist_sim_healthy_fail_repair_pass(self) -> None:
        out = BUILD_DIR / "mbist_sim"
        rep = generate_and_verify_mbist(
            macro_name="neon_sram_tb32x16",
            depth=32,
            width=16,
            pdk="asap7",
            spare_rows=2,
            out_dir=out,
            simulate=True,
            simulator="iverilog",
            fault_addr=16,
            fault_bit=3,
        )
        assert rep.measurement_kind == "rtl_verified"
        assert rep.healthy_pass is True
        assert rep.fault_detected is True
        assert rep.bira_repaired is True
        assert rep.bisr_retest_pass is True
        assert rep.functional_repair_pass is True
        assert rep.sim_passed is True
        assert "AUTOMBIST_ALL_PASS" in rep.sim_log_excerpt
        assert json.loads(
            Path(rep.files["report_json"]).read_text(encoding="utf-8")
        )["measurement_kind"] == "rtl_verified"


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

class TestCli:
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT_PATH), *args],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=str(REPO_ROOT),
            check=False,
        )

    def test_cli_mbist_nosimulate(self, tmp_path: Path) -> None:
        proc = self._run_cli(
            "mbist", "--name", "neon_sram_cli", "--depth", "64", "--width", "32",
            "--no-simulate", "--out-dir", str(tmp_path),
        )
        assert proc.returncode == 0, proc.stderr
        rep = json.loads(proc.stdout)
        assert rep["measurement_kind"] == "rtl_generated"
        assert rep["algorithm"].startswith("March-C-")

    def test_cli_atpg_from_gate_json(self, tmp_path: Path) -> None:
        gj = _write_gate_json(tmp_path / "cc_g.json", "cc", _comb_module())
        out_dir = tmp_path / "atpg_out"
        json_out = tmp_path / "cli_atpg.json"
        proc = self._run_cli(
            "atpg", "--gate-json", str(gj), "--top", "cc",
            "--out-dir", str(out_dir), "--json", str(json_out),
        )
        assert proc.returncode == 0, proc.stderr
        rep = json.loads(json_out.read_text(encoding="utf-8"))
        assert rep["measurement_kind"] == "post_synth_extracted"
        assert rep["fault_coverage_pct"] == 100.0

    @pytest.mark.skipif(not HAVE_YOSYS, reason="yosys not available")
    def test_cli_scan(self, tmp_path: Path) -> None:
        rtl = tmp_path / "tc_rtl.sv"
        rtl.write_text(
            "module tc_rtl(input logic clk_a, clk_b, d, output logic y, q_b);\n"
            "  logic q_a;\n"
            "  always_ff @(posedge clk_a) q_a <= d;\n"
            "  always_ff @(posedge clk_b) q_b <= q_a;\n"
            "  assign y = q_a & q_b;\n"
            "endmodule\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "scan_out"
        proc = self._run_cli(
            "scan", "--rtl", str(rtl), "--top", "tc_rtl", "--chains", "1",
            "--out-dir", str(out_dir),
        )
        assert proc.returncode == 0, proc.stderr
        rep = json.loads(proc.stdout)
        assert rep["measurement_kind"] == "post_synth_extracted"
        assert rep["total_ffs"] == 2
        assert rep["lockup_latches_inserted"] == 1
        assert Path(rep["files"]["scan_verilog"]).is_file()
