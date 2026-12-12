// rmsnorm_scale_pipe: 4-Stage Pipelined IEEE-754 FP32 (FTZ, RNE) RMSNorm Scaler.
//
// Computes out = fp32_mul_ftz(fp32_mul_ftz(x_in, w_in), inv_rms) at 1 element/cycle
// throughput (5x faster per lane than rmsnorm_lut's serialized 5-cycle OP_SCALE FSM).
//
// Pipeline stages:
//   S0: x * w mantissa product (24x24 -> 48b) + special-case flags
//   S1: x * w normalize, RNE round, FTZ pack -> xw_fp32
//   S2: xw * inv_rms mantissa product (24x24 -> 48b) + special-case flags
//   S3: normalize, RNE round, FTZ pack -> out
//
// Bit-exact against model/rmsnorm.py:fp32_mul_ftz and rtl/norm/rmsnorm_lut.sv OP_SCALE.
`default_nettype none

module rmsnorm_scale_pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [31:0] x_in,
    input  logic [31:0] w_in,
    input  logic [31:0] inv_rms,
    output logic        out_valid,
    output logic [31:0] out
);
    localparam logic [31:0] QNAN_U32 = 32'h7FC0_0000;
    localparam logic [31:0] PINF_U32 = 32'h7F80_0000;

    // Helper: normalize + RNE round + FTZ pack from 48-bit mantissa product
    function automatic logic [31:0] pack_fp32_mul_ftz(
        input logic        s_out,
        input logic [7:0]  ea,
        input logic [7:0]  eb,
        input logic        special,
        input logic [31:0] special_val,
        input logic [47:0] prod
    );
        logic [23:0] m24;
        logic        guard, sticky, rup;
        logic [24:0] mr;
        logic signed [9:0] e_base, e_final;
        logic [22:0] frac;
        begin
            if (prod[47]) begin
                m24    = prod[47:24];
                guard  = prod[23];
                sticky = |prod[22:0];
                e_base = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd126;
            end else begin
                m24    = prod[46:23];
                guard  = prod[22];
                sticky = |prod[21:0];
                e_base = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd127;
            end
            rup     = guard & (sticky | m24[0]);
            mr      = {1'b0, m24} + {24'd0, rup};
            e_final = e_base + (mr[24] ? 10'sd1 : 10'sd0);
            frac    = mr[24] ? mr[23:1] : mr[22:0];

            if (special) begin
                pack_fp32_mul_ftz = special_val;
            end else if (e_final >= 10'sd255) begin
                pack_fp32_mul_ftz = {s_out, PINF_U32[30:0]};
            end else if (e_final <= 10'sd0) begin
                pack_fp32_mul_ftz = 32'd0;
            end else begin
                pack_fp32_mul_ftz = {s_out, e_final[7:0], frac};
            end
        end
    endfunction

    // ------------------------------------------------------------------ Stage 0: x * w multiply
    logic        s0_valid;
    logic        s0_sign;
    logic [7:0]  s0_ea, s0_eb;
    logic        s0_special;
    logic [31:0] s0_special_val;
    logic [47:0] s0_prod;
    logic [31:0] s0_inv_rms;

    logic        x_s, w_s, x_nan, w_nan, x_inf, w_inf, x_zero, w_zero;
    logic [7:0]  x_e, w_e;
    logic [22:0] x_f, w_f;
    logic        xw_special_c;
    logic [31:0] xw_special_val_c;
    logic [47:0] xw_prod_c;

    always_comb begin
        x_s    = x_in[31]; x_e = x_in[30:23]; x_f = x_in[22:0];
        w_s    = w_in[31]; w_e = w_in[30:23]; w_f = w_in[22:0];
        x_nan  = (x_e == 8'd255) && (x_f != 23'd0);
        w_nan  = (w_e == 8'd255) && (w_f != 23'd0);
        x_inf  = (x_e == 8'd255) && (x_f == 23'd0);
        w_inf  = (w_e == 8'd255) && (w_f == 23'd0);
        x_zero = (x_e == 8'd0);
        w_zero = (w_e == 8'd0);

        xw_special_c     = 1'b0;
        xw_special_val_c = 32'd0;
        if (x_nan || w_nan || (x_inf && w_zero) || (w_inf && x_zero)) begin
            xw_special_c     = 1'b1;
            xw_special_val_c = QNAN_U32;
        end else if (x_inf || w_inf) begin
            xw_special_c     = 1'b1;
            xw_special_val_c = {x_s ^ w_s, PINF_U32[30:0]};
        end else if (x_zero || w_zero) begin
            xw_special_c     = 1'b1;
            xw_special_val_c = 32'd0;
        end

        xw_prod_c = {24'd0, 1'b1, x_f} * {24'd0, 1'b1, w_f};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_valid       <= 1'b0;
            s0_sign        <= 1'b0;
            s0_ea          <= 8'd0;
            s0_eb          <= 8'd0;
            s0_special     <= 1'b0;
            s0_special_val <= 32'd0;
            s0_prod        <= 48'd0;
            s0_inv_rms     <= 32'd0;
        end else begin
            s0_valid <= in_valid;
            if (in_valid) begin
                s0_sign        <= x_s ^ w_s;
                s0_ea          <= x_e;
                s0_eb          <= w_e;
                s0_special     <= xw_special_c;
                s0_special_val <= xw_special_val_c;
                s0_prod        <= xw_prod_c;
                s0_inv_rms     <= inv_rms;
            end
        end
    end

    // ------------------------------------------------------------------ Stage 1: pack xw_fp32
    logic        s1_valid;
    logic [31:0] s1_xw;
    logic [31:0] s1_inv_rms;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid   <= 1'b0;
            s1_xw      <= 32'd0;
            s1_inv_rms <= 32'd0;
        end else begin
            s1_valid <= s0_valid;
            if (s0_valid) begin
                s1_xw      <= pack_fp32_mul_ftz(s0_sign, s0_ea, s0_eb, s0_special, s0_special_val, s0_prod);
                s1_inv_rms <= s0_inv_rms;
            end
        end
    end

    // ------------------------------------------------------------------ Stage 2: xw * inv_rms multiply
    logic        s2_valid;
    logic        s2_sign;
    logic [7:0]  s2_ea, s2_eb;
    logic        s2_special;
    logic [31:0] s2_special_val;
    logic [47:0] s2_prod;

    logic        p_s, r_s, p_nan, r_nan, p_inf, r_inf, p_zero, r_zero;
    logic [7:0]  p_e, r_e;
    logic [22:0] p_f, r_f;
    logic        fin_special_c;
    logic [31:0] fin_special_val_c;
    logic [47:0] fin_prod_c;

    always_comb begin
        p_s    = s1_xw[31];      p_e = s1_xw[30:23];      p_f = s1_xw[22:0];
        r_s    = s1_inv_rms[31]; r_e = s1_inv_rms[30:23]; r_f = s1_inv_rms[22:0];
        p_nan  = (p_e == 8'd255) && (p_f != 23'd0);
        r_nan  = (r_e == 8'd255) && (r_f != 23'd0);
        p_inf  = (p_e == 8'd255) && (p_f == 23'd0);
        r_inf  = (r_e == 8'd255) && (r_f == 23'd0);
        p_zero = (p_e == 8'd0);
        r_zero = (r_e == 8'd0);

        fin_special_c     = 1'b0;
        fin_special_val_c = 32'd0;
        if (p_nan || r_nan || (p_inf && r_zero) || (r_inf && p_zero)) begin
            fin_special_c     = 1'b1;
            fin_special_val_c = QNAN_U32;
        end else if (p_inf || r_inf) begin
            fin_special_c     = 1'b1;
            fin_special_val_c = {p_s ^ r_s, PINF_U32[30:0]};
        end else if (p_zero || r_zero) begin
            fin_special_c     = 1'b1;
            fin_special_val_c = 32'd0;
        end

        fin_prod_c = {24'd0, 1'b1, p_f} * {24'd0, 1'b1, r_f};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s2_valid       <= 1'b0;
            s2_sign        <= 1'b0;
            s2_ea          <= 8'd0;
            s2_eb          <= 8'd0;
            s2_special     <= 1'b0;
            s2_special_val <= 32'd0;
            s2_prod        <= 48'd0;
        end else begin
            s2_valid <= s1_valid;
            if (s1_valid) begin
                s2_sign        <= p_s ^ r_s;
                s2_ea          <= p_e;
                s2_eb          <= r_e;
                s2_special     <= fin_special_c;
                s2_special_val <= fin_special_val_c;
                s2_prod        <= fin_prod_c;
            end
        end
    end

    // ------------------------------------------------------------------ Stage 3: pack final output
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            out       <= 32'd0;
        end else begin
            out_valid <= s2_valid;
            if (s2_valid) begin
                out <= pack_fp32_mul_ftz(s2_sign, s2_ea, s2_eb, s2_special, s2_special_val, s2_prod);
            end
        end
    end

endmodule
`default_nettype wire
