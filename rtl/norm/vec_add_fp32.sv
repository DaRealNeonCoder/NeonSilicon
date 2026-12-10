// vec_add_fp32: Synthesizable IEEE-754 binary32 (FP32) Residual Vector Adder
// for RESIDUAL_1 and RESIDUAL_2 in the gpt-oss accelerator.
//
// Features:
//   - Full IEEE-754 binary32 Round-to-Nearest-Even (RNE)
//   - Handles normal, subnormal, +/-0, +/-inf, and canonical qNaN (0x7FC0_0000)
//   - 1-cycle registered output with elastic valid/ready/last handshake
//   - Bit-exact against model/vec_add_fp32.py
`default_nettype none

module vec_add_fp32 (
    input  logic        clk,
    input  logic        rst_n,

    input  logic        in_valid,
    output logic        in_ready,
    input  logic        in_last,
    input  logic [31:0] a,
    input  logic [31:0] b,

    output logic        out_valid,
    input  logic        out_ready,
    output logic        out_last,
    output logic [31:0] y
);
    localparam logic [31:0] QNAN_U32 = 32'h7FC0_0000;

    // ------------------------------------------------------------------
    // Combinational IEEE-754 binary32 RNE addition
    // ------------------------------------------------------------------
    logic [31:0] y_comb;

    always_comb begin
        logic        sa, sb;
        logic [7:0]  ea, eb;
        logic [22:0] fa, fb;

        logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;
        logic [7:0]  exp_a, exp_b;
        logic [23:0] mant_a, mant_b;
        logic        a_ge_b;

        logic        s_l, s_s;
        logic [7:0]  e_l, e_s;
        logic [23:0] m_l, m_s;
        logic [7:0]  diff;
        logic        eff_sub;

        logic [26:0] m_s_ext, m_s_shifted, m_s_final, m_l_final;
        logic        sticky;
        logic [27:0] sum_28;

        logic [4:0]  lzc;
        logic [7:0]  max_shift, sh;
        logic [26:0] norm_m;
        logic [8:0]  norm_e;

        logic        g, r, s, lsb, round_up;
        logic [24:0] rounded_m;
        logic [8:0]  final_e;
        logic [7:0]  out_exp;
        logic [22:0] out_frac;

        y_comb    = 32'd0;
        max_shift = 8'd0;
        sh        = 8'd0;
        out_exp   = 8'd0;
        out_frac  = 23'd0;

        sa = a[31];
        ea = a[30:23];
        fa = a[22:0];

        sb = b[31];
        eb = b[30:23];
        fb = b[22:0];

        a_nan  = (ea == 8'hFF) && (fa != 23'd0);
        b_nan  = (eb == 8'hFF) && (fb != 23'd0);
        a_inf  = (ea == 8'hFF) && (fa == 23'd0);
        b_inf  = (eb == 8'hFF) && (fb == 23'd0);
        a_zero = (ea == 8'd0)  && (fa == 23'd0);
        b_zero = (eb == 8'd0)  && (fb == 23'd0);

        exp_a  = (ea == 8'd0) ? 8'd1 : ea;
        exp_b  = (eb == 8'd0) ? 8'd1 : eb;
        mant_a = {(ea != 8'd0), fa};
        mant_b = {(eb != 8'd0), fb};

        a_ge_b = ({exp_a, mant_a} >= {exp_b, mant_b});

        s_l = a_ge_b ? sa     : sb;
        e_l = a_ge_b ? exp_a  : exp_b;
        m_l = a_ge_b ? mant_a : mant_b;

        s_s = a_ge_b ? sb     : sa;
        e_s = a_ge_b ? exp_b  : exp_a;
        m_s = a_ge_b ? mant_b : mant_a;

        diff    = e_l - e_s;
        eff_sub = (s_l != s_s);

        m_s_ext = {m_s, 3'b000};
        if (diff >= 8'd27) begin
            m_s_shifted = 27'd0;
            sticky      = |m_s;
        end else begin
            m_s_shifted = m_s_ext >> diff;
            sticky      = |(m_s_ext & ((27'd1 << diff) - 27'd1));
        end
        m_s_final = {m_s_shifted[26:1], m_s_shifted[0] | sticky};
        m_l_final = {m_l, 3'b000};

        sum_28 = eff_sub ? ({1'b0, m_l_final} - {1'b0, m_s_final})
                         : ({1'b0, m_l_final} + {1'b0, m_s_final});

        // Leading-zero counter on sum_28[26:0]
        lzc = 5'd27;
        for (int i = 26; i >= 0; i--) begin
            if (sum_28[i] && (lzc == 5'd27)) begin
                lzc = 5'(26 - i);
            end
        end

        if (sum_28[27]) begin
            norm_m = {sum_28[27:2], sum_28[1] | sum_28[0]};
            norm_e = {1'b0, e_l} + 9'd1;
        end else begin
            max_shift = e_l - 8'd1;
            sh        = ({3'd0, lzc} <= max_shift) ? {3'd0, lzc} : max_shift;
            norm_m    = sum_28[26:0] << sh;
            norm_e    = {1'b0, e_l} - {1'b0, sh};
        end

        lsb       = norm_m[3];
        g         = norm_m[2];
        r         = norm_m[1];
        s         = norm_m[0];
        round_up  = g && (r || s || lsb);
        rounded_m = {1'b0, norm_m[26:3]} + {24'd0, round_up};

        if (rounded_m[24]) begin
            out_frac = rounded_m[23:1];
            final_e  = norm_e + 9'd1;
        end else begin
            out_frac = rounded_m[22:0];
            final_e  = norm_e;
        end

        if (final_e >= 9'd255) begin
            out_exp  = 8'hFF;
            out_frac = 23'd0;
        end else if ((final_e == 9'd1) && !rounded_m[23] && !rounded_m[24]) begin
            out_exp = 8'd0;
        end else begin
            out_exp = final_e[7:0];
        end

        // Special-case mux
        if (a_nan || b_nan) begin
            y_comb = QNAN_U32;
        end else if (a_inf && b_inf) begin
            y_comb = (sa != sb) ? QNAN_U32 : a;
        end else if (a_inf) begin
            y_comb = a;
        end else if (b_inf) begin
            y_comb = b;
        end else if (a_zero && b_zero) begin
            y_comb = {sa & sb, 31'd0};
        end else if (sum_28 == 28'd0) begin
            y_comb = 32'h0000_0000;
        end else begin
            y_comb = {s_l, out_exp, out_frac};
        end
    end

    // ------------------------------------------------------------------
    // 1-cycle elastic pipeline stage
    // ------------------------------------------------------------------
    assign in_ready = !out_valid || out_ready;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_last  <= 1'b0;
            y         <= 32'd0;
        end else if (in_ready) begin
            out_valid <= in_valid;
            if (in_valid) begin
                out_last <= in_last;
                y        <= y_comb;
            end
        end
    end

`ifdef FORMAL
    // Formal properties for SymbiYosys
    logic f_past_valid;
    initial f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;

    // Reset state
    always_comb begin
        if (!rst_n) begin
            assert(!out_valid);
        end
    end

    // Handshake stability under backpressure:
    // If out_valid && !out_ready on previous cycle, out_valid, out_last, and y must remain stable.
    always_ff @(posedge clk) begin
        if (f_past_valid && rst_n && $past(rst_n)) begin
            if ($past(out_valid && !out_ready)) begin
                assert(out_valid);
                assert(out_last == $past(out_last));
                assert(y == $past(y));
            end
            // Accepted input transaction appears at output on next cycle
            if ($past(in_valid && in_ready)) begin
                assert(out_valid);
                assert(out_last == $past(in_last));
            end
            // Idle output stays idle if no input accepted
            if ($past(!out_valid && !(in_valid && in_ready))) begin
                assert(!out_valid);
            end
        end
    end
`endif

endmodule
`default_nettype wire
