// swiglu_pwl64: Pipelined IEEE 754 FP32 Clamped SwiGLU for gpt-oss-20b.
//
// Computes:
//   gate_c = min(gate, 7.0)
//   up_c   = clip(up, -7.0, 7.0)
//   out    = (up_c + 1.0) * gate_c * sigmoid_pwl64(1.702 * gate_c)
//
// 6-stage pipeline (1 result / cycle throughput), zero FP adders, zero dividers:
//   S0: FP32 unpack & clamp to Q4.14 fixed-point (gate in (-6, +7], up in [-7, +7])
//   S1: Segment index & 10-bit fraction via constant multiply by 1.702 * 64 / 10
//   S2: 64-entry PWL sigmoid ROM on [0, 10] + linear interpolation + odd symmetry
//   S3: glu = |gate_c| * sig_q16 (17x17 -> Q4.14), up1 = up_c + 1.0
//   S4: prod = |up1| * glu (18x18 -> 34-bit unsigned Q6.28)
//   S5: Leading-one detect, normalize, RNE round, IEEE 754 FP32 pack
//
// Bit-exact against model/swiglu.py:swiglu_pwl64_step (rel_rmse = 7.4e-5 vs FP32).
`default_nettype none

module swiglu_pwl64 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [31:0] gate,
    input  logic [31:0] up,
    output logic        out_valid,
    output logic [31:0] out
);
    localparam logic [31:0] QNAN_U32            = 32'h7FC0_0000;
    localparam logic [16:0] LIMIT_Q14           = 17'd114688; // +7.0 * 2^14
    localparam logic [16:0] GATE_NEG_CUTOFF_Q14 = 17'd98304;  // -6.0 * 2^14
    localparam logic signed [18:0] ONE_Q14      = 19'sd16384; // +1.0 * 2^14
    localparam logic [15:0] K_SEG_Q12           = 16'd44617;  // round(1.702 * 6.4 * 4096)

    // ------------------------------------------------------------------ S0: FP32 -> Q4.14 clamp
    function automatic void fp32_to_q14(
        input  logic [31:0] bits,
        input  logic        is_gate,
        output logic [16:0] mag_q14,
        output logic        neg,
        output logic        zero_out,
        output logic        is_nan
    );
        logic        s;
        logic [7:0]  e;
        logic [22:0] f;
        logic [23:0] sig24;
        logic [4:0]  sh_m1;
        logic [24:0] shifted_p1;
        logic [23:0] raw_mag;
        logic        _fn_unused;
        begin
            s        = bits[31];
            e        = bits[30:23];
            f        = bits[22:0];
            mag_q14  = 17'd0;
            neg      = s;
            zero_out = 1'b0;
            is_nan   = 1'b0;
            sig24    = {1'b1, f};
            sh_m1    = 5'd0;
            shifted_p1 = 25'd0;
            raw_mag  = 24'd0;
            _fn_unused = 1'b0;

            if (e == 8'd255) begin
                if (f != 23'd0) begin
                    is_nan = 1'b1;
                end else if (!s) begin
                    mag_q14 = LIMIT_Q14;
                end else if (is_gate) begin
                    zero_out = 1'b1;
                end else begin
                    mag_q14 = LIMIT_Q14;
                end
            end else if (e <= 8'd112) begin
                mag_q14  = 17'd0;
                zero_out = is_gate;
            end else if (e >= 8'd130) begin
                if (!s) begin
                    mag_q14 = LIMIT_Q14;
                end else if (is_gate) begin
                    zero_out = 1'b1;
                end else begin
                    mag_q14 = LIMIT_Q14;
                end
            end else begin
                // 113 <= e <= 129 => shift = 136 - e in [7, 23], shift-1 in [6, 22]
                sh_m1      = 5'(8'd135 - e);
                shifted_p1 = {1'b0, (sig24 >> sh_m1)} + 25'd1;
                raw_mag    = shifted_p1[24:1];
                _fn_unused = shifted_p1[0];
                if (!s) begin
                    if (raw_mag > {7'd0, LIMIT_Q14}) begin
                        mag_q14 = LIMIT_Q14;
                    end else begin
                        mag_q14 = raw_mag[16:0];
                    end
                    zero_out = is_gate && (mag_q14 == 17'd0);
                end else begin
                    if (is_gate) begin
                        if (raw_mag >= {7'd0, GATE_NEG_CUTOFF_Q14}) begin
                            mag_q14  = 17'd0;
                            zero_out = 1'b1;
                        end else begin
                            mag_q14  = raw_mag[16:0];
                            zero_out = (mag_q14 == 17'd0);
                        end
                    end else begin
                        if (raw_mag > {7'd0, LIMIT_Q14}) begin
                            mag_q14 = LIMIT_Q14;
                        end else begin
                            mag_q14 = raw_mag[16:0];
                        end
                    end
                end
            end
        end
    endfunction

    logic [16:0] s0_g_mag, s0_u_mag;
    logic        s0_g_neg, s0_u_neg, s0_g_zero, s0_u_zero_unused, s0_g_nan, s0_u_nan;
    always_comb begin
        fp32_to_q14(gate, 1'b1, s0_g_mag, s0_g_neg, s0_g_zero, s0_g_nan);
        fp32_to_q14(up,   1'b0, s0_u_mag, s0_u_neg, s0_u_zero_unused, s0_u_nan);
    end

    // Pipeline registers S0 -> S1
    logic        v1, nan1, zero1, g_neg1, u_neg1;
    logic [16:0] g_mag1, u_mag1;

    // ------------------------------------------------------------------ S1: Segment index + frac
    logic [32:0] p_seg1;
    always_comb begin
        p_seg1 = {16'd0, g_mag1} * {17'd0, K_SEG_Q12};
    end

    // Pipeline registers S1 -> S2
    logic        v2, nan2, zero2, g_neg2, u_neg2;
    logic [16:0] g_mag2, u_mag2;
    logic        seg_sat2;
    logic [5:0]  seg_idx2;
    logic [9:0]  seg_frac2;

    // ------------------------------------------------------------------ S2: 64-entry PWL ROM + lerp
    logic [16:0] rom_val;
    logic [11:0] rom_delta;
    always_comb begin
        unique case (seg_idx2)
            6'd 0: begin rom_val = 17'd32768; rom_delta = 12'd2555; end
            6'd 1: begin rom_val = 17'd35323; rom_delta = 12'd2524; end
            6'd 2: begin rom_val = 17'd37847; rom_delta = 12'd2464; end
            6'd 3: begin rom_val = 17'd40310; rom_delta = 12'd2377; end
            6'd 4: begin rom_val = 17'd42687; rom_delta = 12'd2267; end
            6'd 5: begin rom_val = 17'd44954; rom_delta = 12'd2139; end
            6'd 6: begin rom_val = 17'd47094; rom_delta = 12'd1998; end
            6'd 7: begin rom_val = 17'd49092; rom_delta = 12'd1849; end
            6'd 8: begin rom_val = 17'd50941; rom_delta = 12'd1696; end
            6'd 9: begin rom_val = 17'd52637; rom_delta = 12'd1543; end
            6'd10: begin rom_val = 17'd54179; rom_delta = 12'd1393; end
            6'd11: begin rom_val = 17'd55572; rom_delta = 12'd1250; end
            6'd12: begin rom_val = 17'd56822; rom_delta = 12'd1114; end
            6'd13: begin rom_val = 17'd57936; rom_delta = 12'd988;  end
            6'd14: begin rom_val = 17'd58925; rom_delta = 12'd873;  end
            6'd15: begin rom_val = 17'd59797; rom_delta = 12'd767;  end
            6'd16: begin rom_val = 17'd60565; rom_delta = 12'd672;  end
            6'd17: begin rom_val = 17'd61237; rom_delta = 12'd587;  end
            6'd18: begin rom_val = 17'd61823; rom_delta = 12'd511;  end
            6'd19: begin rom_val = 17'd62334; rom_delta = 12'd444;  end
            6'd20: begin rom_val = 17'd62778; rom_delta = 12'd385;  end
            6'd21: begin rom_val = 17'd63162; rom_delta = 12'd333;  end
            6'd22: begin rom_val = 17'd63495; rom_delta = 12'd287;  end
            6'd23: begin rom_val = 17'd63782; rom_delta = 12'd248;  end
            6'd24: begin rom_val = 17'd64030; rom_delta = 12'd214;  end
            6'd25: begin rom_val = 17'd64244; rom_delta = 12'd184;  end
            6'd26: begin rom_val = 17'd64427; rom_delta = 12'd158;  end
            6'd27: begin rom_val = 17'd64585; rom_delta = 12'd136;  end
            6'd28: begin rom_val = 17'd64721; rom_delta = 12'd117;  end
            6'd29: begin rom_val = 17'd64838; rom_delta = 12'd100;  end
            6'd30: begin rom_val = 17'd64938; rom_delta = 12'd86;   end
            6'd31: begin rom_val = 17'd65024; rom_delta = 12'd74;   end
            6'd32: begin rom_val = 17'd65097; rom_delta = 12'd63;   end
            6'd33: begin rom_val = 17'd65160; rom_delta = 12'd54;   end
            6'd34: begin rom_val = 17'd65215; rom_delta = 12'd46;   end
            6'd35: begin rom_val = 17'd65261; rom_delta = 12'd40;   end
            6'd36: begin rom_val = 17'd65300; rom_delta = 12'd34;   end
            6'd37: begin rom_val = 17'd65334; rom_delta = 12'd29;   end
            6'd38: begin rom_val = 17'd65364; rom_delta = 12'd25;   end
            6'd39: begin rom_val = 17'd65388; rom_delta = 12'd21;   end
            6'd40: begin rom_val = 17'd65410; rom_delta = 12'd18;   end
            6'd41: begin rom_val = 17'd65428; rom_delta = 12'd16;   end
            6'd42: begin rom_val = 17'd65444; rom_delta = 12'd13;   end
            6'd43: begin rom_val = 17'd65457; rom_delta = 12'd11;   end
            6'd44: begin rom_val = 17'd65468; rom_delta = 12'd10;   end
            6'd45: begin rom_val = 17'd65478; rom_delta = 12'd8;    end
            6'd46: begin rom_val = 17'd65486; rom_delta = 12'd7;    end
            6'd47: begin rom_val = 17'd65494; rom_delta = 12'd6;    end
            6'd48: begin rom_val = 17'd65500; rom_delta = 12'd5;    end
            6'd49: begin rom_val = 17'd65505; rom_delta = 12'd4;    end
            6'd50: begin rom_val = 17'd65509; rom_delta = 12'd4;    end
            6'd51: begin rom_val = 17'd65513; rom_delta = 12'd3;    end
            6'd52: begin rom_val = 17'd65517; rom_delta = 12'd3;    end
            6'd53: begin rom_val = 17'd65519; rom_delta = 12'd2;    end
            6'd54: begin rom_val = 17'd65522; rom_delta = 12'd2;    end
            6'd55: begin rom_val = 17'd65524; rom_delta = 12'd2;    end
            6'd56: begin rom_val = 17'd65526; rom_delta = 12'd2;    end
            6'd57: begin rom_val = 17'd65527; rom_delta = 12'd1;    end
            6'd58: begin rom_val = 17'd65528; rom_delta = 12'd1;    end
            6'd59: begin rom_val = 17'd65530; rom_delta = 12'd1;    end
            6'd60: begin rom_val = 17'd65530; rom_delta = 12'd1;    end
            6'd61: begin rom_val = 17'd65531; rom_delta = 12'd1;    end
            6'd62: begin rom_val = 17'd65532; rom_delta = 12'd1;    end
            6'd63: begin rom_val = 17'd65533; rom_delta = 12'd1;    end
            default: begin rom_val = 17'd65536; rom_delta = 12'd0; end
        endcase
    end

    logic [21:0] lerp_prod2;
    logic [17:0] sig_raw2;
    logic [16:0] sig_pos2, sig_q16_2;
    always_comb begin
        lerp_prod2 = {10'd0, rom_delta} * {12'd0, seg_frac2} + 22'd512;
        sig_raw2   = {1'b0, rom_val} + {6'd0, lerp_prod2[21:10]};
        if (seg_sat2 || sig_raw2 > 18'd65536) begin
            sig_pos2 = 17'd65536;
        end else begin
            sig_pos2 = sig_raw2[16:0];
        end
        sig_q16_2 = g_neg2 ? (17'd65536 - sig_pos2) : sig_pos2;
    end

    // Pipeline registers S2 -> S3
    logic        v3, nan3, zero3, g_neg3, u_neg3;
    logic [16:0] g_mag3, u_mag3, sig_q16_3;

    // ------------------------------------------------------------------ S3: glu = |g|*sig, up+1
    logic [33:0]        glu_full3;
    logic [17:0]        glu_mag3;
    logic signed [18:0] u_signed3, up1_s3;
    logic               up1_neg3, out_neg3;
    logic [17:0]        up1_mag3;
    always_comb begin
        glu_full3 = {17'd0, g_mag3} * {17'd0, sig_q16_3} + 34'd32768;
        glu_mag3  = glu_full3[33:16];
        u_signed3 = u_neg3 ? -$signed({2'b00, u_mag3}) : $signed({2'b00, u_mag3});
        up1_s3    = u_signed3 + ONE_Q14;
        up1_neg3  = up1_s3[18];
        up1_mag3  = up1_neg3 ? 18'(-up1_s3) : up1_s3[17:0];
        out_neg3  = g_neg3 ^ up1_neg3;
    end

    // Pipeline registers S3 -> S4
    logic        v4, nan4, zero4, out_neg4;
    logic [17:0] glu_mag4, up1_mag4;

    // ------------------------------------------------------------------ S4: prod = |up+1| * glu
    logic [35:0] prod_full4;
    always_comb begin
        prod_full4 = {18'd0, up1_mag4} * {18'd0, glu_mag4};
    end

    // Pipeline registers S4 -> S5
    logic        v5, nan5, zero5, out_neg5;
    logic [33:0] prod_mag5;

    // ------------------------------------------------------------------ S5: Normalize & FP32 RNE pack
    logic [5:0]  msb5;
    logic [33:0] norm5;
    logic [23:0] m24_5;
    logic        guard5, sticky5, rup5;
    logic [24:0] mr5;
    logic [7:0]  exp5;
    logic [22:0] frac5;
    logic [31:0] packed5;
    always_comb begin
        msb5 = 6'd0;
        for (int i = 0; i < 34; i++) begin
            if (prod_mag5[i]) msb5 = 6'(i);
        end
        norm5   = prod_mag5 << (6'd33 - msb5);
        m24_5   = norm5[33:10];
        guard5  = norm5[9];
        sticky5 = |norm5[8:0];
        rup5    = guard5 & (sticky5 | m24_5[0]);
        mr5     = {1'b0, m24_5} + {24'd0, rup5};
        exp5    = 8'd99 + {2'b00, msb5} + {7'd0, mr5[24]};
        frac5   = mr5[24] ? mr5[23:1] : mr5[22:0];

        if (nan5) begin
            packed5 = QNAN_U32;
        end else if (zero5 || prod_mag5 == 34'd0) begin
            packed5 = 32'd0;
        end else begin
            packed5 = {out_neg5, exp5, frac5};
        end
    end

    // ------------------------------------------------------------------ Sequential pipeline
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1        <= 1'b0;
            v2        <= 1'b0;
            v3        <= 1'b0;
            v4        <= 1'b0;
            v5        <= 1'b0;
            out_valid <= 1'b0;
            out       <= 32'd0;
        end else begin
            v1        <= in_valid;
            v2        <= v1;
            v3        <= v2;
            v4        <= v3;
            v5        <= v4;
            out_valid <= v5;
            if (v5) begin
                out <= packed5;
            end
        end
    end

    always_ff @(posedge clk) begin
        // S0 -> S1
        nan1      <= s0_g_nan | s0_u_nan;
        zero1     <= s0_g_zero;
        g_neg1    <= s0_g_neg;
        u_neg1    <= s0_u_neg;
        g_mag1    <= s0_g_mag;
        u_mag1    <= s0_u_mag;
        // S1 -> S2
        nan2      <= nan1;
        zero2     <= zero1;
        g_neg2    <= g_neg1;
        u_neg2    <= u_neg1;
        g_mag2    <= g_mag1;
        u_mag2    <= u_mag1;
        seg_sat2  <= (p_seg1[32:26] >= 7'd64);
        seg_idx2  <= p_seg1[31:26];
        seg_frac2 <= p_seg1[25:16];
        // S2 -> S3
        nan3      <= nan2;
        zero3     <= zero2;
        g_neg3    <= g_neg2;
        u_neg3    <= u_neg2;
        g_mag3    <= g_mag2;
        u_mag3    <= u_mag2;
        sig_q16_3 <= sig_q16_2;
        // S3 -> S4
        nan4      <= nan3;
        zero4     <= zero3;
        out_neg4  <= out_neg3;
        glu_mag4  <= glu_mag3;
        up1_mag4  <= up1_mag3;
        // S4 -> S5
        nan5      <= nan4;
        zero5     <= zero4;
        out_neg5  <= out_neg4;
        prod_mag5 <= prod_full4[33:0];
    end

    // Sink truncated lower/upper bits cleanly for Verilator -Wall
    logic _unused_ok;
    assign _unused_ok = &{1'b0, s0_u_zero_unused, p_seg1[15:0], lerp_prod2[9:0],
                          glu_full3[15:0], prod_full4[35:34]};

`ifdef FORMAL
    // Formal properties:
    // 1. Fixed 6-cycle valid latency (no bubbles inserted or dropped)
    // 2. Output is never +/-Inf, never -0, never subnormal (only +0, finite normal, or QNaN)
    // 3. Clamped bounds: |out| <= 56.0 (biased exponent <= 132) whenever finite
    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;
    always_comb if (!f_past_valid) assume (!rst_n);

    logic [5:0] f_valid_pipe;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) f_valid_pipe <= 6'd0;
        else        f_valid_pipe <= {f_valid_pipe[4:0], in_valid};
    end

    always_comb if (f_past_valid && rst_n) begin
        assert (v1        == f_valid_pipe[0]);
        assert (v2        == f_valid_pipe[1]);
        assert (v3        == f_valid_pipe[2]);
        assert (v4        == f_valid_pipe[3]);
        assert (v5        == f_valid_pipe[4]);
        assert (out_valid == f_valid_pipe[5]);
        if (out_valid) begin
            if (out[30:23] == 8'd255) begin
                assert (out == QNAN_U32);
            end else if (out[30:23] == 8'd0) begin
                assert (out == 32'd0);
            end else begin
                assert (out[30:23] <= 8'd132);
            end
        end
    end
`endif
endmodule

`default_nettype wire
