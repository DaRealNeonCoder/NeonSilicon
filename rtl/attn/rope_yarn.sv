// rope_yarn: Pipelined IEEE 754 FP32 Rotary Position Embedding (RoPE) with YaRN phase input.
//
// Computes for 16-bit normalized phase phi representing theta = 2*pi*phi/65536:
//   y0 = x0 * cos(theta) - x1 * sin(theta)
//   y1 = x0 * sin(theta) + x1 * cos(theta)
//
// 6-stage pipeline (1 pair/cycle throughput, zero FP dividers):
//   S0: Unpack FP32 inputs (subnormals FTZ) + 64-entry quarter-wave trig ROM lookup
//   S1: PWL trig interpolation + quadrant symmetry -> signed Q1.16 (cos, sin)
//   S2: Four 24x17 unsigned mantissa*trig products
//   S3: Exponent comparison + 44-bit alignment barrel shift + sticky bit
//   S4: 45-bit signed add/subtract
//   S5: Leading-one detect, normalize, RNE round, IEEE 754 FP32 pack
//
// Bit-exact against model/rope.py:rope_yarn_step.
`default_nettype none

module rope_yarn (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [31:0] x0,
    input  logic [31:0] x1,
    input  logic [15:0] phi,
    output logic        out_valid,
    output logic [31:0] y0,
    output logic [31:0] y1
);
    localparam logic [31:0] QNAN_U32 = 32'h7FC0_0000;

    function automatic logic [15:0] sin_val_rom(input logic [5:0] idx);
        case (idx)
            6'd 0: sin_val_rom = 16'd    0; 6'd 1: sin_val_rom = 16'd 1608; 6'd 2: sin_val_rom = 16'd 3216; 6'd 3: sin_val_rom = 16'd 4821;
            6'd 4: sin_val_rom = 16'd 6424; 6'd 5: sin_val_rom = 16'd 8022; 6'd 6: sin_val_rom = 16'd 9616; 6'd 7: sin_val_rom = 16'd11204;
            6'd 8: sin_val_rom = 16'd12785; 6'd 9: sin_val_rom = 16'd14359; 6'd10: sin_val_rom = 16'd15924; 6'd11: sin_val_rom = 16'd17479;
            6'd12: sin_val_rom = 16'd19024; 6'd13: sin_val_rom = 16'd20557; 6'd14: sin_val_rom = 16'd22078; 6'd15: sin_val_rom = 16'd23586;
            6'd16: sin_val_rom = 16'd25080; 6'd17: sin_val_rom = 16'd26558; 6'd18: sin_val_rom = 16'd28020; 6'd19: sin_val_rom = 16'd29466;
            6'd20: sin_val_rom = 16'd30893; 6'd21: sin_val_rom = 16'd32303; 6'd22: sin_val_rom = 16'd33692; 6'd23: sin_val_rom = 16'd35062;
            6'd24: sin_val_rom = 16'd36410; 6'd25: sin_val_rom = 16'd37736; 6'd26: sin_val_rom = 16'd39040; 6'd27: sin_val_rom = 16'd40320;
            6'd28: sin_val_rom = 16'd41576; 6'd29: sin_val_rom = 16'd42806; 6'd30: sin_val_rom = 16'd44011; 6'd31: sin_val_rom = 16'd45190;
            6'd32: sin_val_rom = 16'd46341; 6'd33: sin_val_rom = 16'd47464; 6'd34: sin_val_rom = 16'd48559; 6'd35: sin_val_rom = 16'd49624;
            6'd36: sin_val_rom = 16'd50660; 6'd37: sin_val_rom = 16'd51665; 6'd38: sin_val_rom = 16'd52639; 6'd39: sin_val_rom = 16'd53581;
            6'd40: sin_val_rom = 16'd54491; 6'd41: sin_val_rom = 16'd55368; 6'd42: sin_val_rom = 16'd56212; 6'd43: sin_val_rom = 16'd57022;
            6'd44: sin_val_rom = 16'd57798; 6'd45: sin_val_rom = 16'd58538; 6'd46: sin_val_rom = 16'd59244; 6'd47: sin_val_rom = 16'd59914;
            6'd48: sin_val_rom = 16'd60547; 6'd49: sin_val_rom = 16'd61145; 6'd50: sin_val_rom = 16'd61705; 6'd51: sin_val_rom = 16'd62228;
            6'd52: sin_val_rom = 16'd62714; 6'd53: sin_val_rom = 16'd63162; 6'd54: sin_val_rom = 16'd63572; 6'd55: sin_val_rom = 16'd63944;
            6'd56: sin_val_rom = 16'd64277; 6'd57: sin_val_rom = 16'd64571; 6'd58: sin_val_rom = 16'd64827; 6'd59: sin_val_rom = 16'd65043;
            6'd60: sin_val_rom = 16'd65220; 6'd61: sin_val_rom = 16'd65358; 6'd62: sin_val_rom = 16'd65457; 6'd63: sin_val_rom = 16'd65516;
            default: sin_val_rom = 16'd65516;
        endcase
    endfunction

    function automatic logic [10:0] sin_delta_rom(input logic [5:0] idx);
        case (idx)
            6'd 0: sin_delta_rom = 11'd1608; 6'd 1: sin_delta_rom = 11'd1607; 6'd 2: sin_delta_rom = 11'd1605; 6'd 3: sin_delta_rom = 11'd1603;
            6'd 4: sin_delta_rom = 11'd1599; 6'd 5: sin_delta_rom = 11'd1594; 6'd 6: sin_delta_rom = 11'd1588; 6'd 7: sin_delta_rom = 11'd1581;
            6'd 8: sin_delta_rom = 11'd1574; 6'd 9: sin_delta_rom = 11'd1565; 6'd10: sin_delta_rom = 11'd1555; 6'd11: sin_delta_rom = 11'd1545;
            6'd12: sin_delta_rom = 11'd1533; 6'd13: sin_delta_rom = 11'd1521; 6'd14: sin_delta_rom = 11'd1508; 6'd15: sin_delta_rom = 11'd1493;
            6'd16: sin_delta_rom = 11'd1478; 6'd17: sin_delta_rom = 11'd1462; 6'd18: sin_delta_rom = 11'd1445; 6'd19: sin_delta_rom = 11'd1428;
            6'd20: sin_delta_rom = 11'd1409; 6'd21: sin_delta_rom = 11'd1390; 6'd22: sin_delta_rom = 11'd1369; 6'd23: sin_delta_rom = 11'd1348;
            6'd24: sin_delta_rom = 11'd1326; 6'd25: sin_delta_rom = 11'd1304; 6'd26: sin_delta_rom = 11'd1280; 6'd27: sin_delta_rom = 11'd1256;
            6'd28: sin_delta_rom = 11'd1231; 6'd29: sin_delta_rom = 11'd1205; 6'd30: sin_delta_rom = 11'd1178; 6'd31: sin_delta_rom = 11'd1151;
            6'd32: sin_delta_rom = 11'd1123; 6'd33: sin_delta_rom = 11'd1095; 6'd34: sin_delta_rom = 11'd1065; 6'd35: sin_delta_rom = 11'd1036;
            6'd36: sin_delta_rom = 11'd1005; 6'd37: sin_delta_rom = 11'd 974; 6'd38: sin_delta_rom = 11'd 942; 6'd39: sin_delta_rom = 11'd 910;
            6'd40: sin_delta_rom = 11'd 877; 6'd41: sin_delta_rom = 11'd 844; 6'd42: sin_delta_rom = 11'd 810; 6'd43: sin_delta_rom = 11'd 776;
            6'd44: sin_delta_rom = 11'd 741; 6'd45: sin_delta_rom = 11'd 705; 6'd46: sin_delta_rom = 11'd 670; 6'd47: sin_delta_rom = 11'd 634;
            6'd48: sin_delta_rom = 11'd 597; 6'd49: sin_delta_rom = 11'd 560; 6'd50: sin_delta_rom = 11'd 523; 6'd51: sin_delta_rom = 11'd 486;
            6'd52: sin_delta_rom = 11'd 448; 6'd53: sin_delta_rom = 11'd 410; 6'd54: sin_delta_rom = 11'd 372; 6'd55: sin_delta_rom = 11'd 333;
            6'd56: sin_delta_rom = 11'd 294; 6'd57: sin_delta_rom = 11'd 256; 6'd58: sin_delta_rom = 11'd 216; 6'd59: sin_delta_rom = 11'd 177;
            6'd60: sin_delta_rom = 11'd 138; 6'd61: sin_delta_rom = 11'd  99; 6'd62: sin_delta_rom = 11'd  59; 6'd63: sin_delta_rom = 11'd  20;
            default: sin_delta_rom = 11'd  20;
        endcase
    endfunction

    function automatic void align_pair(
        input  logic [39:0] p_a,
        input  logic [7:0]  e_a,
        input  logic        neg_a,
        input  logic [39:0] p_b,
        input  logic [7:0]  e_b,
        input  logic        neg_b,
        output logic        both_zero,
        output logic [7:0]  e_base,
        output logic        s_big,
        output logic        s_small,
        output logic [43:0] a44,
        output logic [43:0] b44,
        output logic        stk
    );
        logic [7:0]  e_big_l, e_small_l, diff_l;
        logic [39:0] p_big_l, p_small_l;
        logic [43:0] small44_l, mask_l;
        begin
            both_zero = 1'b0;
            e_base    = 8'd0;
            s_big     = 1'b0;
            s_small   = 1'b0;
            a44       = 44'd0;
            b44       = 44'd0;
            stk       = 1'b0;
            e_big_l   = 8'd0;
            e_small_l = 8'd0;
            diff_l    = 8'd0;
            p_big_l   = 40'd0;
            p_small_l = 40'd0;
            small44_l = 44'd0;
            mask_l    = 44'd0;

            if (p_a == 40'd0 && p_b == 40'd0) begin
                both_zero = 1'b1;
            end else if (p_a == 40'd0) begin
                e_base  = e_b;
                s_big   = neg_b;
                s_small = neg_b;
                a44     = {p_b, 4'b0000};
            end else if (p_b == 40'd0) begin
                e_base  = e_a;
                s_big   = neg_a;
                s_small = neg_a;
                a44     = {p_a, 4'b0000};
            end else begin
                if (e_a >= e_b) begin
                    e_big_l = e_a; p_big_l = p_a; s_big = neg_a;
                    e_small_l = e_b; p_small_l = p_b; s_small = neg_b;
                end else begin
                    e_big_l = e_b; p_big_l = p_b; s_big = neg_b;
                    e_small_l = e_a; p_small_l = p_a; s_small = neg_a;
                end
                e_base    = e_big_l;
                diff_l    = e_big_l - e_small_l;
                a44       = {p_big_l, 4'b0000};
                small44_l = {p_small_l, 4'b0000};
                if (diff_l == 8'd0) begin
                    b44 = small44_l;
                    stk = 1'b0;
                end else if (diff_l >= 8'd44) begin
                    b44 = 44'd0;
                    stk = 1'b1;
                end else begin
                    mask_l = (44'd1 << diff_l[5:0]) - 44'd1;
                    b44    = small44_l >> diff_l[5:0];
                    stk    = |(small44_l & mask_l);
                end
            end
        end
    endfunction

    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [5:0] msb45(input logic [44:0] v);
        logic [63:0] w;
        logic [31:0] w32;
        logic [15:0] w16;
        logic [7:0]  w8;
        logic [3:0]  w4;
        logic [1:0]  w2;
        logic        b5, b4, b3, b2, b1, b0;
        begin
            w   = {19'd0, v};
            b5  = |w[63:32];
            w32 = b5 ? w[63:32] : w[31:0];
            b4  = |w32[31:16];
            w16 = b4 ? w32[31:16] : w32[15:0];
            b3  = |w16[15:8];
            w8  = b3 ? w16[15:8] : w16[7:0];
            b2  = |w8[7:4];
            w4  = b2 ? w8[7:4] : w8[3:0];
            b1  = |w4[3:2];
            w2  = b1 ? w4[3:2] : w4[1:0];
            b0  = w2[1];
            msb45 = {b5, b4, b3, b2, b1, b0};
        end
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    function automatic void norm_shift45(
        input  logic        both_zero,
        input  logic [44:0] sum45,
        output logic        is_zero,
        output logic [5:0]  msb,
        output logic [44:0] norm45
    );
        logic [5:0] shl_l;
        begin
            if (both_zero || sum45 == 45'd0) begin
                is_zero = 1'b1;
                msb     = 6'd0;
                norm45  = 45'd0;
                shl_l   = 6'd0;
            end else begin
                is_zero = 1'b0;
                msb     = msb45(sum45);
                shl_l   = 6'd44 - msb;
                norm45  = sum45 << shl_l;
            end
        end
    endfunction

    function automatic logic [31:0] pack_fp32_rne(
        input logic        spec,
        input logic        is_zero,
        input logic [5:0]  msb,
        input logic [44:0] norm45,
        input logic        res_stk,
        input logic        res_neg,
        input logic [7:0]  e_base
    );
        logic [23:0] m24_l;
        logic        guard_l, sticky_l, rup_l;
        logic [24:0] mr_l;
        logic signed [9:0] exp_final_l;
        logic [22:0] frac_l;
        begin
            m24_l       = norm45[44:21];
            guard_l     = norm45[20];
            sticky_l    = (|norm45[19:0]) | res_stk;
            rup_l       = guard_l & (sticky_l | m24_l[0]);
            mr_l        = {1'b0, m24_l} + {24'd0, rup_l};
            exp_final_l = $signed({2'b00, e_base}) + $signed({4'b0000, msb}) - 10'sd43
                        + (mr_l[24] ? 10'sd1 : 10'sd0);
            frac_l      = mr_l[24] ? mr_l[23:1] : mr_l[22:0];

            if (spec) begin
                pack_fp32_rne = QNAN_U32;
            end else if (is_zero) begin
                pack_fp32_rne = 32'd0;
            end else if (exp_final_l <= 10'sd0) begin
                pack_fp32_rne = 32'd0;
            end else if (exp_final_l >= 10'sd255) begin
                pack_fp32_rne = QNAN_U32;
            end else begin
                pack_fp32_rne = {res_neg, exp_final_l[7:0], frac_l};
            end
        end
    endfunction

    // Valid pipeline
    logic v1, v2, v3, v4, v5, v6;

    // ------------------------------------------------------------------ S0: Unpack & ROM lookup
    logic [14:0] s0_qphase_cos_full;
    logic [13:0] s0_qphase, s0_qphase_cos;
    logic [15:0] s0_s_val, s0_c_val;
    logic [10:0] s0_s_delta, s0_c_delta;
    logic        s0_sp0, s0_sp1, s0_z0, s0_z1;
    logic [23:0] s0_sig0, s0_sig1;

    always_comb begin
        s0_qphase          = phi[13:0];
        s0_qphase_cos_full = 15'd16384 - {1'b0, s0_qphase};
        s0_qphase_cos      = s0_qphase_cos_full[13:0];
        s0_s_val      = sin_val_rom(s0_qphase[13:8]);
        s0_s_delta    = sin_delta_rom(s0_qphase[13:8]);
        s0_c_val      = sin_val_rom(s0_qphase_cos[13:8]);
        s0_c_delta    = sin_delta_rom(s0_qphase_cos[13:8]);
        s0_sp0        = (x0[30:23] == 8'd255);
        s0_sp1        = (x1[30:23] == 8'd255);
        s0_z0         = (x0[30:23] == 8'd0);
        s0_z1         = (x1[30:23] == 8'd0);
        s0_sig0       = s0_z0 ? 24'd0 : {1'b1, x0[22:0]};
        s0_sig1       = s0_z1 ? 24'd0 : {1'b1, x1[22:0]};
    end

    // S1 registers
    logic        spec1, s0_1, s1_1, z0_1, z1_1, qzero_1;
    logic [7:0]  e0_1, e1_1;
    logic [23:0] sig0_1, sig1_1;
    logic [1:0]  quad_1;
    logic [15:0] s_val_1, c_val_1;
    logic [10:0] s_delta_1, c_delta_1;
    logic [7:0]  s_frac_1, c_frac_1;

    // ------------------------------------------------------------------ S1: PWL trig + quadrant
    logic [19:0] s1_s_prod, s1_c_prod;
    logic [17:0] s1_s_sum, s1_c_sum;
    logic [16:0] s1_sq, s1_cq;
    logic [16:0] s1_cos_mag, s1_sin_mag;
    logic        s1_cos_neg, s1_sin_neg;

    always_comb begin
        s1_s_prod = ({9'd0, s_delta_1} * {12'd0, s_frac_1}) + 20'd128;
        s1_c_prod = ({9'd0, c_delta_1} * {12'd0, c_frac_1}) + 20'd128;
        s1_s_sum  = {2'b00, s_val_1} + {6'd0, s1_s_prod[19:8]};
        s1_c_sum  = {2'b00, c_val_1} + {6'd0, s1_c_prod[19:8]};
        s1_sq     = (s1_s_sum >= 18'd65536) ? 17'd65536 : s1_s_sum[16:0];
        s1_cq     = qzero_1 ? 17'd65536 : ((s1_c_sum >= 18'd65536) ? 17'd65536 : s1_c_sum[16:0]);

        unique case (quad_1)
            2'd0: begin
                s1_sin_mag = s1_sq; s1_sin_neg = 1'b0;
                s1_cos_mag = s1_cq; s1_cos_neg = 1'b0;
            end
            2'd1: begin
                s1_sin_mag = s1_cq; s1_sin_neg = 1'b0;
                s1_cos_mag = s1_sq; s1_cos_neg = (s1_sq != 17'd0);
            end
            2'd2: begin
                s1_sin_mag = s1_sq; s1_sin_neg = (s1_sq != 17'd0);
                s1_cos_mag = s1_cq; s1_cos_neg = (s1_cq != 17'd0);
            end
            default: begin
                s1_sin_mag = s1_cq; s1_sin_neg = (s1_cq != 17'd0);
                s1_cos_mag = s1_sq; s1_cos_neg = 1'b0;
            end
        endcase
    end

    // S2 registers
    logic        spec2, s0_2, s1_2, z0_2, z1_2, cos_neg2, sin_neg2;
    logic [7:0]  e0_2, e1_2;
    logic [23:0] sig0_2, sig1_2;
    logic [16:0] cos_mag2, sin_mag2;

    // ------------------------------------------------------------------ S2: 4x 24x17 products
    logic [40:0] s2_p0c_full, s2_p1s_full, s2_p0s_full, s2_p1c_full;
    always_comb begin
        s2_p0c_full = (z0_2 || cos_mag2 == 17'd0) ? 41'd0 : ({17'd0, sig0_2} * {24'd0, cos_mag2});
        s2_p1s_full = (z1_2 || sin_mag2 == 17'd0) ? 41'd0 : ({17'd0, sig1_2} * {24'd0, sin_mag2});
        s2_p0s_full = (z0_2 || sin_mag2 == 17'd0) ? 41'd0 : ({17'd0, sig0_2} * {24'd0, sin_mag2});
        s2_p1c_full = (z1_2 || cos_mag2 == 17'd0) ? 41'd0 : ({17'd0, sig1_2} * {24'd0, cos_mag2});
    end

    // S3 registers
    logic        spec3;
    logic [7:0]  e0_3, e1_3;
    logic [39:0] p0c_3, p1s_3, p0s_3, p1c_3;
    logic        n0c_3, n1s_3, n0s_3, n1c_3;

    // ------------------------------------------------------------------ S3: Align
    logic        s3_y0_bz, s3_y0_sb, s3_y0_ss, s3_y0_stk;
    logic [7:0]  s3_y0_ebase;
    logic [43:0] s3_y0_a44, s3_y0_b44;
    logic        s3_y1_bz, s3_y1_sb, s3_y1_ss, s3_y1_stk;
    logic [7:0]  s3_y1_ebase;
    logic [43:0] s3_y1_a44, s3_y1_b44;

    always_comb begin
        align_pair(p0c_3, e0_3, n0c_3, p1s_3, e1_3, n1s_3,
                   s3_y0_bz, s3_y0_ebase, s3_y0_sb, s3_y0_ss, s3_y0_a44, s3_y0_b44, s3_y0_stk);
        align_pair(p0s_3, e0_3, n0s_3, p1c_3, e1_3, n1c_3,
                   s3_y1_bz, s3_y1_ebase, s3_y1_sb, s3_y1_ss, s3_y1_a44, s3_y1_b44, s3_y1_stk);
    end

    // S4 registers
    logic        spec4;
    logic        y0_bz4, y0_sb4, y0_ss4, y0_stk4;
    logic [7:0]  y0_ebase4;
    logic [43:0] y0_a44_4, y0_b44_4;
    logic        y1_bz4, y1_sb4, y1_ss4, y1_stk4;
    logic [7:0]  y1_ebase4;
    logic [43:0] y1_a44_4, y1_b44_4;

    // ------------------------------------------------------------------ S4: Signed add/sub
    logic [44:0] s4_y0_sum, s4_y1_sum;
    logic        s4_y0_rstk, s4_y0_rneg, s4_y1_rstk, s4_y1_rneg;

    always_comb begin
        if (y0_bz4) begin
            s4_y0_sum = 45'd0; s4_y0_rstk = 1'b0; s4_y0_rneg = 1'b0;
        end else if (y0_sb4 == y0_ss4) begin
            s4_y0_sum = {1'b0, y0_a44_4} + {1'b0, y0_b44_4}; s4_y0_rstk = y0_stk4; s4_y0_rneg = y0_sb4;
        end else if (y0_a44_4 > y0_b44_4) begin
            s4_y0_sum = {1'b0, y0_a44_4} - {1'b0, y0_b44_4} - {44'd0, y0_stk4}; s4_y0_rstk = y0_stk4; s4_y0_rneg = y0_sb4;
        end else if (y0_b44_4 > y0_a44_4) begin
            s4_y0_sum = {1'b0, y0_b44_4} - {1'b0, y0_a44_4}; s4_y0_rstk = y0_stk4; s4_y0_rneg = y0_ss4;
        end else begin
            s4_y0_sum = 45'd0; s4_y0_rstk = 1'b0; s4_y0_rneg = 1'b0;
        end

        if (y1_bz4) begin
            s4_y1_sum = 45'd0; s4_y1_rstk = 1'b0; s4_y1_rneg = 1'b0;
        end else if (y1_sb4 == y1_ss4) begin
            s4_y1_sum = {1'b0, y1_a44_4} + {1'b0, y1_b44_4}; s4_y1_rstk = y1_stk4; s4_y1_rneg = y1_sb4;
        end else if (y1_a44_4 > y1_b44_4) begin
            s4_y1_sum = {1'b0, y1_a44_4} - {1'b0, y1_b44_4} - {44'd0, y1_stk4}; s4_y1_rstk = y1_stk4; s4_y1_rneg = y1_sb4;
        end else if (y1_b44_4 > y1_a44_4) begin
            s4_y1_sum = {1'b0, y1_b44_4} - {1'b0, y1_a44_4}; s4_y1_rstk = y1_stk4; s4_y1_rneg = y1_ss4;
        end else begin
            s4_y1_sum = 45'd0; s4_y1_rstk = 1'b0; s4_y1_rneg = 1'b0;
        end
    end

    // S5 registers
    logic        spec5, y0_bz5, y0_rstk5, y0_rneg5, y1_bz5, y1_rstk5, y1_rneg5;
    logic [7:0]  y0_ebase5, y1_ebase5;
    logic [44:0] y0_sum5, y1_sum5;

    // ------------------------------------------------------------------ S5: CLZ + barrel shift
    logic        s5_y0_zero, s5_y1_zero;
    logic [5:0]  s5_y0_msb, s5_y1_msb;
    logic [44:0] s5_y0_norm, s5_y1_norm;
    always_comb begin
        norm_shift45(y0_bz5, y0_sum5, s5_y0_zero, s5_y0_msb, s5_y0_norm);
        norm_shift45(y1_bz5, y1_sum5, s5_y1_zero, s5_y1_msb, s5_y1_norm);
    end

    // S6 registers
    logic        spec6, y0_zero6, y0_rstk6, y0_rneg6, y1_zero6, y1_rstk6, y1_rneg6;
    logic [5:0]  y0_msb6, y1_msb6;
    logic [7:0]  y0_ebase6, y1_ebase6;
    logic [44:0] y0_norm6, y1_norm6;

    // ------------------------------------------------------------------ S6: RNE round & pack
    logic [31:0] s6_y0_packed, s6_y1_packed;
    always_comb begin
        s6_y0_packed = pack_fp32_rne(spec6, y0_zero6, y0_msb6, y0_norm6, y0_rstk6, y0_rneg6, y0_ebase6);
        s6_y1_packed = pack_fp32_rne(spec6, y1_zero6, y1_msb6, y1_norm6, y1_rstk6, y1_rneg6, y1_ebase6);
    end

    // Sequential pipeline
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1        <= 1'b0;
            v2        <= 1'b0;
            v3        <= 1'b0;
            v4        <= 1'b0;
            v5        <= 1'b0;
            v6        <= 1'b0;
            out_valid <= 1'b0;
            y0        <= 32'd0;
            y1        <= 32'd0;
        end else begin
            v1        <= in_valid;
            v2        <= v1;
            v3        <= v2;
            v4        <= v3;
            v5        <= v4;
            v6        <= v5;
            out_valid <= v6;
            if (v6) begin
                y0 <= s6_y0_packed;
                y1 <= s6_y1_packed;
            end
        end
    end

    always_ff @(posedge clk) begin
        // S0 -> S1
        spec1     <= s0_sp0 | s0_sp1;
        s0_1      <= x0[31];
        s1_1      <= x1[31];
        z0_1      <= s0_z0;
        z1_1      <= s0_z1;
        e0_1      <= x0[30:23];
        e1_1      <= x1[30:23];
        sig0_1    <= s0_sig0;
        sig1_1    <= s0_sig1;
        quad_1    <= phi[15:14];
        qzero_1   <= (s0_qphase == 14'd0);
        s_val_1   <= s0_s_val;
        s_delta_1 <= s0_s_delta;
        s_frac_1  <= s0_qphase[7:0];
        c_val_1   <= s0_c_val;
        c_delta_1 <= s0_c_delta;
        c_frac_1  <= s0_qphase_cos[7:0];

        // S1 -> S2
        spec2     <= spec1;
        s0_2      <= s0_1;
        s1_2      <= s1_1;
        z0_2      <= z0_1;
        z1_2      <= z1_1;
        e0_2      <= e0_1;
        e1_2      <= e1_1;
        sig0_2    <= sig0_1;
        sig1_2    <= sig1_1;
        cos_mag2  <= s1_cos_mag;
        cos_neg2  <= s1_cos_neg;
        sin_mag2  <= s1_sin_mag;
        sin_neg2  <= s1_sin_neg;

        // S2 -> S3
        spec3     <= spec2;
        e0_3      <= e0_2;
        e1_3      <= e1_2;
        p0c_3     <= s2_p0c_full[39:0];
        p1s_3     <= s2_p1s_full[39:0];
        p0s_3     <= s2_p0s_full[39:0];
        p1c_3     <= s2_p1c_full[39:0];
        n0c_3     <= s0_2 ^ cos_neg2;
        n1s_3     <= (s1_2 ^ sin_neg2) ^ 1'b1;
        n0s_3     <= s0_2 ^ sin_neg2;
        n1c_3     <= s1_2 ^ cos_neg2;

        // S3 -> S4
        spec4     <= spec3;
        y0_bz4    <= s3_y0_bz;
        y0_ebase4 <= s3_y0_ebase;
        y0_sb4    <= s3_y0_sb;
        y0_ss4    <= s3_y0_ss;
        y0_a44_4  <= s3_y0_a44;
        y0_b44_4  <= s3_y0_b44;
        y0_stk4   <= s3_y0_stk;
        y1_bz4    <= s3_y1_bz;
        y1_ebase4 <= s3_y1_ebase;
        y1_sb4    <= s3_y1_sb;
        y1_ss4    <= s3_y1_ss;
        y1_a44_4  <= s3_y1_a44;
        y1_b44_4  <= s3_y1_b44;
        y1_stk4   <= s3_y1_stk;

        // S4 -> S5
        spec5     <= spec4;
        y0_bz5    <= y0_bz4;
        y0_ebase5 <= y0_ebase4;
        y0_sum5   <= s4_y0_sum;
        y0_rstk5  <= s4_y0_rstk;
        y0_rneg5  <= s4_y0_rneg;
        y1_bz5    <= y1_bz4;
        y1_ebase5 <= y1_ebase4;
        y1_sum5   <= s4_y1_sum;
        y1_rstk5  <= s4_y1_rstk;
        y1_rneg5  <= s4_y1_rneg;

        // S5 -> S6
        spec6     <= spec5;
        y0_zero6  <= s5_y0_zero;
        y0_msb6   <= s5_y0_msb;
        y0_norm6  <= s5_y0_norm;
        y0_rstk6  <= y0_rstk5;
        y0_rneg6  <= y0_rneg5;
        y0_ebase6 <= y0_ebase5;
        y1_zero6  <= s5_y1_zero;
        y1_msb6   <= s5_y1_msb;
        y1_norm6  <= s5_y1_norm;
        y1_rstk6  <= y1_rstk5;
        y1_rneg6  <= y1_rneg5;
        y1_ebase6 <= y1_ebase5;
    end

    logic _unused_ok;
    assign _unused_ok = &{1'b0, s0_qphase_cos_full[14], s1_s_prod[7:0], s1_c_prod[7:0],
                          s2_p0c_full[40], s2_p1s_full[40], s2_p0s_full[40], s2_p1c_full[40]};

`ifdef FORMAL
    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;
    always_comb if (!f_past_valid) assume (!rst_n);

    logic [6:0] f_valid_pipe;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) f_valid_pipe <= 7'd0;
        else        f_valid_pipe <= {f_valid_pipe[5:0], in_valid};
    end

    always_comb if (f_past_valid && rst_n) begin
        assert (v1        == f_valid_pipe[0]);
        assert (v2        == f_valid_pipe[1]);
        assert (v3        == f_valid_pipe[2]);
        assert (v4        == f_valid_pipe[3]);
        assert (v5        == f_valid_pipe[4]);
        assert (v6        == f_valid_pipe[5]);
        assert (out_valid == f_valid_pipe[6]);
        if (out_valid) begin
            if (y0[30:23] == 8'd255) assert (y0 == QNAN_U32);
            if (y0[30:23] == 8'd0)   assert (y0 == 32'd0);
            if (y1[30:23] == 8'd255) assert (y1 == QNAN_U32);
            if (y1[30:23] == 8'd0)   assert (y1 == 32'd0);
        end
    end
`endif
endmodule

`default_nettype wire
