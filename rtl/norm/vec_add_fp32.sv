// vec_add_fp32: Synthesizable IEEE-754 binary32 (FP32) Residual Vector Adder
// for RESIDUAL_1 and RESIDUAL_2 in the gpt-oss accelerator.
//
// Features:
//   - Full IEEE-754 binary32 Round-to-Nearest-Even (RNE)
//   - Handles normal, subnormal, +/-0, +/-inf, and canonical qNaN (0x7FC0_0000)
//   - Parameterized pipeline depth (PIPE_STAGES = 1 or 2):
//       PIPE_STAGES=1: 1-cycle registered output (backwards-compatible default)
//       PIPE_STAGES=2: 2-stage elastic pipeline splitting align+add (Stage 1)
//                      from LZC+normalize+RNE-round (Stage 2) for ~1.8-2x Fmax
//   - Bit-exact against model/vec_add_fp32.py
`default_nettype none

module vec_add_fp32 #(
    parameter int PIPE_STAGES = 1
) (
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
    // Stage 1 combinational: unpack, special-case detect, swap, align, add/sub
    // ------------------------------------------------------------------
    logic        s1_special_c;
    logic [31:0] s1_special_val_c;
    logic        s1_s_l_c;
    logic [7:0]  s1_e_l_c;
    logic [27:0] s1_sum_28_c;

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

        s1_s_l_c         = s_l;
        s1_e_l_c         = e_l;
        s1_sum_28_c      = sum_28;
        s1_special_c     = 1'b0;
        s1_special_val_c = 32'd0;

        if (a_nan || b_nan) begin
            s1_special_c     = 1'b1;
            s1_special_val_c = QNAN_U32;
        end else if (a_inf && b_inf) begin
            s1_special_c     = 1'b1;
            s1_special_val_c = (sa != sb) ? QNAN_U32 : a;
        end else if (a_inf) begin
            s1_special_c     = 1'b1;
            s1_special_val_c = a;
        end else if (b_inf) begin
            s1_special_c     = 1'b1;
            s1_special_val_c = b;
        end else if (a_zero && b_zero) begin
            s1_special_c     = 1'b1;
            s1_special_val_c = {sa & sb, 31'd0};
        end else if (sum_28 == 28'd0) begin
            s1_special_c     = 1'b1;
            s1_special_val_c = 32'h0000_0000;
        end
    end

    // ------------------------------------------------------------------
    // Optional intermediate pipeline register (PIPE_STAGES == 2)
    // ------------------------------------------------------------------
    logic        s2_in_valid;
    logic        s2_in_last;
    logic        s2_special;
    logic [31:0] s2_special_val;
    logic        s2_s_l;
    logic [7:0]  s2_e_l;
    logic [27:0] s2_sum_28;
    logic        s2_ready;

    assign s2_ready = !out_valid || out_ready;

    generate
        if (PIPE_STAGES >= 2) begin : g_pipe2
            logic        mid_valid;
            logic        mid_last;
            logic        mid_special;
            logic [31:0] mid_special_val;
            logic        mid_s_l;
            logic [7:0]  mid_e_l;
            logic [27:0] mid_sum_28;

            assign in_ready = !mid_valid || s2_ready;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    mid_valid       <= 1'b0;
                    mid_last        <= 1'b0;
                    mid_special     <= 1'b0;
                    mid_special_val <= 32'd0;
                    mid_s_l         <= 1'b0;
                    mid_e_l         <= 8'd0;
                    mid_sum_28      <= 28'd0;
                end else if (in_ready) begin
                    mid_valid <= in_valid;
                    if (in_valid) begin
                        mid_last        <= in_last;
                        mid_special     <= s1_special_c;
                        mid_special_val <= s1_special_val_c;
                        mid_s_l         <= s1_s_l_c;
                        mid_e_l         <= s1_e_l_c;
                        mid_sum_28      <= s1_sum_28_c;
                    end
                end
            end

            assign s2_in_valid    = mid_valid;
            assign s2_in_last     = mid_last;
            assign s2_special     = mid_special;
            assign s2_special_val = mid_special_val;
            assign s2_s_l         = mid_s_l;
            assign s2_e_l         = mid_e_l;
            assign s2_sum_28      = mid_sum_28;
        end else begin : g_pipe1
            assign in_ready       = s2_ready;
            assign s2_in_valid    = in_valid;
            assign s2_in_last     = in_last;
            assign s2_special     = s1_special_c;
            assign s2_special_val = s1_special_val_c;
            assign s2_s_l         = s1_s_l_c;
            assign s2_e_l         = s1_e_l_c;
            assign s2_sum_28      = s1_sum_28_c;
        end
    endgenerate

    // ------------------------------------------------------------------
    // Stage 2 combinational: LZC, normalize left-shift, RNE round, pack
    // ------------------------------------------------------------------
    function automatic logic [4:0] count_leading_zeros(input logic [26:0] value);
        logic [31:0] padded;
        logic [15:0] half;
        logic [7:0] byte_value;
        logic [3:0] nibble;
        logic [1:0] pair;
        logic [4:0] count;

        // The sentinel gives an all-zero input a count of exactly 27.
        padded = {value, 5'b10000};
        count[4] = !(|padded[31:16]);
        half = count[4] ? padded[15:0] : padded[31:16];
        count[3] = !(|half[15:8]);
        byte_value = count[3] ? half[7:0] : half[15:8];
        count[2] = !(|byte_value[7:4]);
        nibble = count[2] ? byte_value[3:0] : byte_value[7:4];
        count[1] = !(|nibble[3:2]);
        pair = count[1] ? nibble[1:0] : nibble[3:2];
        count[0] = (pair == 2'b01);
        count_leading_zeros = count;
    endfunction

    function automatic logic [13:0] normalization_bounds(
        input logic [7:0] exponent,
        input logic [4:0] leading_zeros
    );
        logic full_shift;
        logic [4:0] shift;
        logic [8:0] norm_exponent;

        // Select the subnormal bound in parallel with the normal exponent
        // subtraction. A limited shift is necessarily smaller than the LZC.
        full_shift = (exponent == 8'd0) || (exponent > {3'd0, leading_zeros});
        shift = full_shift ? leading_zeros : (exponent[4:0] - 5'd1);
        norm_exponent = full_shift ? ({1'b0, exponent} - {4'd0, leading_zeros}) : 9'd1;
        normalization_bounds = {shift, norm_exponent};
    endfunction

    logic [31:0] y_comb;

    always_comb begin
        logic [4:0]  lzc;
        logic [4:0]  sh;
        logic [26:0] norm_m;
        logic [8:0]  norm_e;

        logic        g, r, s, lsb, round_up;
        logic [24:0] rounded_m;
        logic [8:0]  final_e;
        logic [7:0]  out_exp;
        logic [22:0] out_frac;

        sh        = 5'd0;
        out_exp   = 8'd0;
        out_frac  = 23'd0;

        lzc = count_leading_zeros(s2_sum_28[26:0]);

        if (s2_sum_28[27]) begin
            norm_m = {s2_sum_28[27:2], s2_sum_28[1] | s2_sum_28[0]};
            norm_e = {1'b0, s2_e_l} + 9'd1;
        end else begin
            {sh, norm_e} = normalization_bounds(s2_e_l, lzc);
            norm_m       = s2_sum_28[26:0] << sh;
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

        y_comb = s2_special ? s2_special_val : {s2_s_l, out_exp, out_frac};
    end

    // ------------------------------------------------------------------
    // Output elastic pipeline stage
    // ------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out_last  <= 1'b0;
            y         <= 32'd0;
        end else if (s2_ready) begin
            out_valid <= s2_in_valid;
            if (s2_in_valid) begin
                out_last <= s2_in_last;
                y        <= y_comb;
            end
        end
    end

`ifdef FORMAL
    (* anyconst *) logic [26:0] f_lzc_input;
    (* anyconst *) logic [7:0] f_exponent;
    always_comb begin
        logic [4:0] expected_lzc;
        logic [7:0] max_shift, ref_shift;
        logic [8:0] ref_exponent;
        expected_lzc = 5'd27;
        for (int i = 0; i < 27; i++) begin
            if (f_lzc_input[i]) expected_lzc = 5'(26 - i);
        end
        assert(count_leading_zeros(f_lzc_input) == expected_lzc);
        max_shift = f_exponent - 8'd1;
        ref_shift = ({3'd0, expected_lzc} <= max_shift) ? {3'd0, expected_lzc} : max_shift;
        ref_exponent = {1'b0, f_exponent} - {1'b0, ref_shift};
        assert({3'd0, normalization_bounds(f_exponent, expected_lzc)} == {ref_shift, ref_exponent});
    end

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
            if (PIPE_STAGES == 1) begin
                if ($past(in_valid && in_ready)) begin
                    assert(out_valid);
                    assert(out_last == $past(in_last));
                end
                if ($past(!out_valid && !(in_valid && in_ready))) begin
                    assert(!out_valid);
                end
            end
        end
    end

    if (PIPE_STAGES == 2) begin : g_formal_pipe2
        // Track accepted transactions by their last bit, independent of
        // which pipeline stage holds them.
        logic [1:0] count;
        logic head_last, tail_last;
        wire push = in_valid && in_ready;
        wire pop = out_valid && out_ready;

        initial assume(!rst_n);

        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin
                count <= 2'd0;
                head_last <= 1'b0;
                tail_last <= 1'b0;
            end else begin
                case ({push, pop})
                    2'b10: begin
                        count <= count + 2'd1;
                        if (count == 0) head_last <= in_last;
                        else tail_last <= in_last;
                    end
                    2'b01: begin
                        count <= count - 2'd1;
                        head_last <= tail_last;
                    end
                    2'b11: begin
                        head_last <= (count == 2) ? tail_last : in_last;
                        tail_last <= in_last;
                    end
                    default: ;
                endcase
            end
        end

        always_ff @(posedge clk) begin
            if (f_past_valid && rst_n) begin
                assert(count == {1'b0, out_valid} + {1'b0, s2_in_valid});
                if (s2_in_valid) begin
                    assert(s2_in_last == (out_valid ? tail_last : head_last));
                end
                assert(in_ready == ((count < 2) || pop));
                if (out_valid) begin
                    assert(count != 0);
                    assert(out_last == head_last);
                end
                if ($past(rst_n) && $past(push && (count == 0))) begin
                    assert(!out_valid);
                end
                if ($past(rst_n, 2) && $past(rst_n) &&
                    $past(push && (count == 0), 2)) begin
                    assert(out_valid);
                end
            end
        end
    end
`endif

endmodule
`default_nettype wire
