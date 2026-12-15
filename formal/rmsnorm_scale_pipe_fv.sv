`default_nettype none

module rmsnorm_scale_pipe_fv (
    input logic        clk,
    input logic        rst_n,
    input logic        in_valid,
    input logic [31:0] x_in,
    input logic [31:0] w_in,
    input logic [31:0] inv_rms
);
    localparam logic [31:0] QNAN_U32 = 32'h7FC0_0000;
    localparam logic [31:0] PINF_U32 = 32'h7F80_0000;
    localparam logic [31:0] ONE_U32  = 32'h3F80_0000;

    logic        out_valid;
    logic [31:0] out;

    rmsnorm_scale_pipe dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (in_valid),
        .x_in      (x_in),
        .w_in      (w_in),
        .inv_rms   (inv_rms),
        .out_valid (out_valid),
        .out       (out)
    );

    function automatic logic is_nan(input logic [31:0] v);
        is_nan = (v[30:23] == 8'hFF) && (v[22:0] != 23'd0);
    endfunction

    function automatic logic is_inf(input logic [31:0] v);
        is_inf = (v[30:23] == 8'hFF) && (v[22:0] == 23'd0);
    endfunction

    // ------------------------------------------------------------------
    // 4-stage shadow pipeline tracking valid + inputs
    // ------------------------------------------------------------------
    logic [3:0]  f_valid_pipe;
    logic [31:0] f_x_pipe [0:3];
    logic [31:0] f_w_pipe [0:3];
    logic [31:0] f_r_pipe [0:3];

    logic [3:0]  f_rst_hist;
    logic        f_past_valid;
    logic        f_saw_active;
    logic        f_saw_reset_drop;

    initial begin
        f_past_valid     = 1'b0;
        f_rst_hist       = 4'b0000;
        f_saw_active     = 1'b0;
        f_saw_reset_drop = 1'b0;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            f_valid_pipe <= 4'b0000;
            for (int i = 0; i < 4; i++) begin
                f_x_pipe[i] <= 32'd0;
                f_w_pipe[i] <= 32'd0;
                f_r_pipe[i] <= 32'd0;
            end
        end else begin
            f_valid_pipe <= {f_valid_pipe[2:0], in_valid};
            f_x_pipe[0]  <= x_in;
            f_w_pipe[0]  <= w_in;
            f_r_pipe[0]  <= inv_rms;
            for (int i = 1; i < 4; i++) begin
                f_x_pipe[i] <= f_x_pipe[i-1];
                f_w_pipe[i] <= f_w_pipe[i-1];
                f_r_pipe[i] <= f_r_pipe[i-1];
            end
        end
    end

    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;
        f_rst_hist   <= {f_rst_hist[2:0], rst_n};
        if (!rst_n && f_saw_active)
            f_saw_reset_drop <= 1'b1;
        if (rst_n && in_valid)
            f_saw_active <= 1'b1;
    end

    // Start in reset
    always_comb begin
        if (!f_past_valid)
            assume(!rst_n);
    end

    // Reset contract: async !rst_n immediately clears out_valid and out
    always_comb begin
        if (!rst_n) begin
            assert(!out_valid);
            assert(out == 32'd0);
        end
    end

    // Sequential formal assertions & cover properties
    always_ff @(posedge clk) begin
        // Reset contract on clock boundary after !rst_n
        if (f_past_valid && $past(!rst_n)) begin
            assert(!out_valid);
            assert(out == 32'd0);
        end

        // Exact 4-cycle valid pipeline latency
        assert(out_valid == f_valid_pipe[3]);
        if (f_rst_hist == 4'b1111 && rst_n) begin
            assert(out_valid == $past(in_valid, 4));
        end

        // Note: rmsnorm_scale_pipe is a free-running valid-only pipeline (no ready/backpressure).
        // Verify data retention across idle cycles when out_valid is deasserted.
        if (f_past_valid && rst_n && $past(rst_n) && !out_valid) begin
            assert(out == $past(out));
        end

        // Arithmetic invariants and corner cases when output is valid
        if (rst_n && out_valid) begin
            logic [31:0] fx, fw, fr;
            logic [7:0]  fxe, fwe, fre;
            logic [9:0]  exp_sum_xw, exp_sum_all;
            fx          = f_x_pipe[3];
            fw          = f_w_pipe[3];
            fr          = f_r_pipe[3];
            fxe         = fx[30:23];
            fwe         = fw[30:23];
            fre         = fr[30:23];
            exp_sum_xw  = {2'b00, fxe} + {2'b00, fwe};
            exp_sum_all = exp_sum_xw + {2'b00, fre};

            // 1. FTZ invariant: never emits a subnormal value
            assert(!(out[30:23] == 8'd0 && out[22:0] != 23'd0));

            // 2. Zero / subnormal input -> +0.0 (when other operands are finite and non-overflowing)
            if ((fxe == 8'd0 || fwe == 8'd0) && fxe != 8'hFF && fwe != 8'hFF && fre != 8'hFF) begin
                assert(out == 32'd0);
            end
            if (fre == 8'd0 && fxe != 8'hFF && fwe != 8'hFF && (exp_sum_xw <= 10'd379)) begin
                assert(out == 32'd0);
            end

            // 3. NaN propagation and Inf*0 -> canonical QNaN
            if (is_nan(fx) || is_nan(fw) || is_nan(fr)) begin
                assert(out == QNAN_U32);
            end
            if ((is_inf(fx) && fwe == 8'd0) || (is_inf(fw) && fxe == 8'd0)) begin
                assert(out == QNAN_U32);
            end
            if ((is_inf(fx) || is_inf(fw)) && !is_nan(fx) && !is_nan(fw) &&
                fxe != 8'd0 && fwe != 8'd0 && fre == 8'd0) begin
                assert(out == QNAN_U32);
            end

            // 4. Infinity propagation with finite non-zero multipliers
            if ((is_inf(fx) || is_inf(fw)) && !is_nan(fx) && !is_nan(fw) &&
                fxe != 8'd0 && fwe != 8'd0 && !is_nan(fr) && fre != 8'd0) begin
                assert(out == {fx[31] ^ fw[31] ^ fr[31], PINF_U32[30:0]});
            end

            // 5. Stage-1 underflow (FTZ) and overflow bounds
            if (fxe >= 8'd1 && fwe >= 8'd1 && fxe != 8'hFF && fwe != 8'hFF &&
                exp_sum_xw <= 10'd125 && fre != 8'hFF) begin
                assert(out == 32'd0);
            end
            if (fxe >= 8'd1 && fwe >= 8'd1 && fxe != 8'hFF && fwe != 8'hFF &&
                exp_sum_xw >= 10'd382 && !is_nan(fr) && fre != 8'd0) begin
                assert(out == {fx[31] ^ fw[31] ^ fr[31], PINF_U32[30:0]});
            end

            // 6. Multiplicative identity (w_in == 1.0, inv_rms == 1.0)
            if (fw == ONE_U32 && fr == ONE_U32 && fxe >= 8'd1 && fxe <= 8'd254) begin
                assert(out == fx);
            end

            // 7. Exact power-of-2 scaling across all 23 mantissa bits of x_in
            if (fxe >= 8'd1 && fxe <= 8'd254 &&
                fwe >= 8'd1 && fwe <= 8'd254 && fw[22:0] == 23'd0 &&
                fre >= 8'd1 && fre <= 8'd254 && fr[22:0] == 23'd0 &&
                exp_sum_xw >= 10'd128 && exp_sum_xw <= 10'd381 &&
                exp_sum_all >= 10'd255 && exp_sum_all <= 10'd508) begin
                logic [9:0] exp_res;
                exp_res = exp_sum_all - 10'd254;
                assert(out == {fx[31] ^ fw[31] ^ fr[31], exp_res[7:0], fx[22:0]});
            end

            // 8. Sign bit consistency for non-zero, non-NaN outputs
            if (out != 32'd0 && out != QNAN_U32) begin
                assert(out[31] == (fx[31] ^ fw[31] ^ fr[31]));
            end

            // ----------------------------------------------------------
            // Cover properties
            // ----------------------------------------------------------
            // Valid non-zero normal output from non-zero normal inputs
            cover(fx != 32'd0 && fw != 32'd0 && fr != 32'd0 &&
                  out != 32'd0 && out[30:23] >= 8'd1 && out[30:23] <= 8'd254);

            // Back-to-back pipeline operation with distinct non-zero outputs
            cover(f_past_valid && $past(rst_n && out_valid) &&
                  out != 32'd0 && $past(out) != 32'd0 && out != $past(out));

            // Zero input -> zero output
            cover(fx == 32'd0 && fw != 32'd0 && fr != 32'd0 && out == 32'd0);

            // Non-zero normal inputs underflowing to zero (FTZ)
            cover(fxe >= 8'd1 && fxe <= 8'd254 &&
                  fwe >= 8'd1 && fwe <= 8'd254 &&
                  fre >= 8'd1 && fre <= 8'd254 &&
                  out == 32'd0);

            // Finite normal inputs overflowing to Inf
            cover(fxe <= 8'd254 && fwe <= 8'd254 && fre <= 8'd254 &&
                  out[30:0] == PINF_U32[30:0]);

            // Inf * 0 -> QNaN
            cover(is_inf(fx) && fwe == 8'd0 && out == QNAN_U32);

            // Pipeline recovery after mid-flight reset
            cover(f_saw_reset_drop);
        end
    end

endmodule

`default_nettype wire
