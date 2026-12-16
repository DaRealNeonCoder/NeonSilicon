"""Tests for tools/neon_lint_cdc.py (static lint, CDC & RDC engine)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.neon_lint_cdc import analyze, lint_files


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _kinds(result):
    return {f["kind"] for f in result["findings"]}


def _find(result, kind):
    return [f for f in result["findings"] if f["kind"] == kind]


def _assert_contract(result):
    assert result["measurement_kind"] == "static_analysis"
    assert isinstance(result["findings"], list)
    for f in result["findings"]:
        assert set(["kind", "severity", "file", "line", "message"]).issubset(f)
        assert f["severity"] in ("error", "warning", "info")
        assert f["line"] > 0
        assert f["message"]


def test_cdc_without_synchronizer_is_caught(tmp_path):
    sv = _write(
        tmp_path,
        "cdc_bad.sv",
        """
module cdc_bad (
    input  logic clk_a,
    input  logic clk_b,
    input  logic d,
    output logic q
);
    logic src_q;
    always_ff @(posedge clk_a) src_q <= d;
    always_ff @(posedge clk_b) q <= src_q;
endmodule
""",
    )
    res = lint_files([str(sv)], top="cdc_bad")
    _assert_contract(res)
    cdc = _find(res, "cdc_unsynchronized")
    assert len(cdc) >= 1
    f = cdc[0]
    assert f["severity"] == "error"
    assert f["source_signal"] == "src_q"
    assert f["target_signal"] == "q"
    assert f["source_clock"] == "clk_a"
    assert f["target_clock"] == "clk_b"
    assert res["error_count"] >= 1


def test_two_ff_synchronizer_is_not_flagged(tmp_path):
    sv = _write(
        tmp_path,
        "cdc_good.sv",
        """
module cdc_good (
    input  logic clk_a,
    input  logic clk_b,
    input  logic d,
    output logic q
);
    logic src_q;
    logic sync1, sync2;
    always_ff @(posedge clk_a) src_q <= d;
    always_ff @(posedge clk_b) begin
        sync1 <= src_q;
        sync2 <= sync1;
    end
    always_ff @(posedge clk_b) q <= sync2;
endmodule
""",
    )
    res = lint_files([str(sv)], top="cdc_good")
    _assert_contract(res)
    assert not _find(res, "cdc_unsynchronized")
    assert res["error_count"] == 0


def test_rdc_generated_reset_across_clock_domains_is_caught(tmp_path):
    sv = _write(
        tmp_path,
        "rdc_bad.sv",
        """
module rdc_bad (
    input  logic clk_a,
    input  logic clk_b,
    input  logic rst_n_a,
    input  logic d,
    output logic q
);
    logic rst_a;
    always_ff @(posedge clk_a or negedge rst_n_a) begin
        if (!rst_n_a) rst_a <= 1'b0;
        else          rst_a <= 1'b1;
    end
    always_ff @(posedge clk_b or negedge rst_a) begin
        if (!rst_a) q <= 1'b0;
        else        q <= d;
    end
endmodule
""",
    )
    res = lint_files([str(sv)], top="rdc_bad")
    _assert_contract(res)
    rdc = _find(res, "rdc_unsynchronized")
    assert len(rdc) >= 1
    f = rdc[0]
    assert f["severity"] == "error"
    assert f["source_signal"] == "rst_a"
    assert f["source_clock"] == "clk_a"
    assert f["target_clock"] == "clk_b"
    assert res["error_count"] >= 1


def test_mixed_async_sync_reset_is_caught(tmp_path):
    sv = _write(
        tmp_path,
        "mixed_reset.sv",
        """
module mixed_reset (
    input  logic clk,
    input  logic rst_n,
    input  logic d,
    output logic q_sync,
    output logic q_async
);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) q_async <= 1'b0;
        else        q_async <= d;
    end
    always_ff @(posedge clk) begin
        if (!rst_n) q_sync <= 1'b0;
        else        q_sync <= d;
    end
endmodule
""",
    )
    res = lint_files([str(sv)], top="mixed_reset")
    _assert_contract(res)
    assert len(_find(res, "mixed_reset_style")) >= 1
    assert res["error_count"] >= 1


def test_inferred_latch_is_caught(tmp_path):
    sv = _write(
        tmp_path,
        "latch_bad.sv",
        """
module latch_bad (
    input  logic       en,
    input  logic [7:0] d,
    output logic [7:0] l
);
    always_comb begin
        if (en) l = d;
    end
endmodule
""",
    )
    res = lint_files([str(sv)], top="latch_bad")
    _assert_contract(res)
    latches = _find(res, "inferred_latch")
    assert len(latches) >= 1
    assert latches[0]["severity"] == "error"
    assert latches[0].get("signal") == "l"
    assert res["error_count"] >= 1


def test_width_mismatch_assignment_and_port_are_caught(tmp_path):
    sv = _write(
        tmp_path,
        "width_bad.sv",
        """
module width_leaf (
    input  logic [7:0] a,
    output logic [7:0] y
);
    assign y = a;
endmodule

module width_bad (
    input  logic [7:0] a,
    output logic [3:0] narrow,
    output logic [7:0] y
);
    assign narrow = a;
    width_leaf u_leaf (.a(a[3:0]), .y(y));
endmodule
""",
    )
    res = lint_files([str(sv)], top="width_bad")
    _assert_contract(res)
    widths = _find(res, "width_mismatch")
    assert len(widths) >= 2
    assert all(f["severity"] == "warning" for f in widths)


def test_dead_module_is_caught(tmp_path):
    sv = _write(
        tmp_path,
        "dead.sv",
        """
module used_leaf (input logic a, output logic y);
    assign y = ~a;
endmodule

module orphan_mod (input logic a, output logic y);
    assign y = ~a;
endmodule

module dead_top (input logic a, output logic y);
    used_leaf u_used (.a(a), .y(y));
endmodule
""",
    )
    res = lint_files([str(sv)], top="dead_top")
    _assert_contract(res)
    dead = _find(res, "dead_module")
    assert len(dead) == 1
    assert dead[0]["module"] == "orphan_mod"
    assert dead[0]["severity"] == "warning"
    assert res["error_count"] == 0


def test_clean_sanity_design_has_no_findings(tmp_path):
    sv = _write(
        tmp_path,
        "clean.sv",
        """
module clean_design (
    input  logic       clk_a,
    input  logic       clk_b,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] d,
    output logic [7:0] q
);
    logic [7:0] src_q;
    logic       src_toggle;
    logic       sync1, sync2;
    logic  [7:0] comb_q;
    logic  [7:0] reg_q;

    always_ff @(posedge clk_a or negedge rst_n) begin
        if (!rst_n) begin
            src_q      <= 8'h00;
            src_toggle <= 1'b0;
        end else begin
            src_q      <= d;
            src_toggle <= ~src_toggle;
        end
    end

    // Proper 2-FF synchronizer on the crossing control bit.
    always_ff @(posedge clk_b or negedge rst_n) begin
        if (!rst_n) begin
            sync1 <= 1'b0;
            sync2 <= 1'b0;
        end else begin
            sync1 <= src_toggle;
            sync2 <= sync1;
        end
    end

    // Fully assigned combinational block (no latch).
    always_comb begin
        comb_q = 8'h00;
        if (en && sync2) comb_q = d;
    end

    always_ff @(posedge clk_b or negedge rst_n) begin
        if (!rst_n) reg_q <= 8'h00;
        else        reg_q <= comb_q;
    end

    assign q = reg_q[7:4] == 4'h0 ? reg_q : reg_q;
endmodule
""",
    )
    res = lint_files([str(sv)], top="clean_design")
    _assert_contract(res)
    assert res["findings"] == []
    assert res["error_count"] == 0
    assert res["warning_count"] == 0


def test_cli_json_and_exit_status(tmp_path):
    bad = _write(
        tmp_path,
        "cli_bad.sv",
        """
module cli_bad (
    input  logic clk_a,
    input  logic clk_b,
    input  logic d,
    output logic q
);
    logic src_q;
    always_ff @(posedge clk_a) src_q <= d;
    always_ff @(posedge clk_b) q <= src_q;
endmodule
""",
    )
    tool = Path(__file__).resolve().parents[1] / "tools" / "neon_lint_cdc.py"
    r = subprocess.run(
        [sys.executable, str(tool), "--json", "--top", "cli_bad", "--", str(bad)],
        capture_output=True,
        text=True,
        cwd=str(tool.parents[1]),
    )
    assert r.returncode != 0
    data = json.loads(r.stdout)
    assert data["measurement_kind"] == "static_analysis"
    assert any(f["kind"] == "cdc_unsynchronized" for f in data["findings"])

    clean = _write(
        tmp_path,
        "cli_clean.sv",
        """
module cli_clean (input logic clk, input logic d, output logic q);
    always_ff @(posedge clk) q <= d;
endmodule
""",
    )
    r2 = subprocess.run(
        [sys.executable, str(tool), "--json", "--top", "cli_clean", "--", str(clean)],
        capture_output=True,
        text=True,
        cwd=str(tool.parents[1]),
    )
    assert r2.returncode == 0
    data2 = json.loads(r2.stdout)
    assert data2["measurement_kind"] == "static_analysis"
    assert data2["findings"] == []
