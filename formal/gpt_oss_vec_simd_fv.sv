// Formal verification harness for rtl/top/gpt_oss_vec_simd.sv (LANES = 2).
`default_nettype none

module gpt_oss_vec_simd_fv (
    input  logic        clk,
    input  logic        rst_n,

    // 1. Shared RMSNorm rsqrt unit
    input  logic        rsqrt_in_valid,
    input  logic [31:0] rsqrt_mean_sq,

    // 2. LANES-wide pipelined RMSNorm scaler
    input  logic        norm_scale_valid,
    input  logic [63:0] norm_x_flat,
    input  logic [63:0] norm_w_flat,

    // 3. LANES-wide Clamped SwiGLU PWL64
    input  logic        swiglu_in_valid,
    input  logic [63:0] swiglu_gate_flat,
    input  logic [63:0] swiglu_up_flat,

    // 4. LANES-wide YaRN RoPE
    input  logic        rope_in_valid,
    input  logic [63:0] rope_x0_flat,
    input  logic [63:0] rope_x1_flat,
    input  logic [31:0] rope_phi_flat,

    // 5. LANES-wide 2-stage pipelined FP32 Residual Adder
    input  logic        res_in_valid,
    input  logic        res_in_last,
    input  logic [63:0] res_a_flat,
    input  logic [63:0] res_b_flat,
    input  logic        res_out_ready
);
    localparam int LANES = 2;
    localparam logic [31:0] ONE_F32 = 32'h3F80_0000;

    // ------------------------------------------------------------------
    // DUT instantiation (LANES = 2)
    // ------------------------------------------------------------------
    logic        rsqrt_in_ready;
    logic        rsqrt_out_valid;
    logic [31:0] rsqrt_inv_rms;

    logic        norm_out_valid;
    logic [63:0] norm_y_flat;

    logic        swiglu_out_valid;
    logic [63:0] swiglu_out_flat;

    logic        rope_out_valid;
    logic [63:0] rope_y0_flat;
    logic [63:0] rope_y1_flat;

    logic        res_in_ready;
    logic        res_out_valid;
    logic        res_out_last;
    logic [63:0] res_y_flat;

    gpt_oss_vec_simd #(
        .LANES (LANES)
    ) dut (
        .clk              (clk),
        .rst_n            (rst_n),
        .rsqrt_in_valid   (rsqrt_in_valid),
        .rsqrt_in_ready   (rsqrt_in_ready),
        .rsqrt_mean_sq    (rsqrt_mean_sq),
        .rsqrt_out_valid  (rsqrt_out_valid),
        .rsqrt_inv_rms    (rsqrt_inv_rms),
        .norm_scale_valid (norm_scale_valid),
        .norm_x_flat      (norm_x_flat),
        .norm_w_flat      (norm_w_flat),
        .norm_out_valid   (norm_out_valid),
        .norm_y_flat      (norm_y_flat),
        .swiglu_in_valid  (swiglu_in_valid),
        .swiglu_gate_flat (swiglu_gate_flat),
        .swiglu_up_flat   (swiglu_up_flat),
        .swiglu_out_valid (swiglu_out_valid),
        .swiglu_out_flat  (swiglu_out_flat),
        .rope_in_valid    (rope_in_valid),
        .rope_x0_flat     (rope_x0_flat),
        .rope_x1_flat     (rope_x1_flat),
        .rope_phi_flat    (rope_phi_flat),
        .rope_out_valid   (rope_out_valid),
        .rope_y0_flat     (rope_y0_flat),
        .rope_y1_flat     (rope_y1_flat),
        .res_in_valid     (res_in_valid),
        .res_in_ready     (res_in_ready),
        .res_in_last      (res_in_last),
        .res_a_flat       (res_a_flat),
        .res_b_flat       (res_b_flat),
        .res_out_valid    (res_out_valid),
        .res_out_ready    (res_out_ready),
        .res_out_last     (res_out_last),
        .res_y_flat       (res_y_flat)
    );

    // ------------------------------------------------------------------
    // Cross-lane isolation reference (LANES = 1 mirroring Lane 0)
    // Proves Lane 1 arbitrary inputs cannot interfere with Lane 0 outputs.
    // ------------------------------------------------------------------
    logic        ref_rsqrt_in_ready;
    logic        ref_rsqrt_out_valid;
    logic [31:0] ref_rsqrt_inv_rms;
    logic        ref_norm_out_valid;
    logic [31:0] ref_norm_y;
    logic        ref_swiglu_out_valid;
    logic [31:0] ref_swiglu_out;
    logic        ref_rope_out_valid;
    logic [31:0] ref_rope_y0;
    logic [31:0] ref_rope_y1;
    logic        ref_res_in_ready;
    logic        ref_res_out_valid;
    logic        ref_res_out_last;
    logic [31:0] ref_res_y;

    gpt_oss_vec_simd #(
        .LANES (1)
    ) ref_lane (
        .clk              (clk),
        .rst_n            (rst_n),
        .rsqrt_in_valid   (rsqrt_in_valid),
        .rsqrt_in_ready   (ref_rsqrt_in_ready),
        .rsqrt_mean_sq    (rsqrt_mean_sq),
        .rsqrt_out_valid  (ref_rsqrt_out_valid),
        .rsqrt_inv_rms    (ref_rsqrt_inv_rms),
        .norm_scale_valid (norm_scale_valid),
        .norm_x_flat      (norm_x_flat[31:0]),
        .norm_w_flat      (norm_w_flat[31:0]),
        .norm_out_valid   (ref_norm_out_valid),
        .norm_y_flat      (ref_norm_y),
        .swiglu_in_valid  (swiglu_in_valid),
        .swiglu_gate_flat (swiglu_gate_flat[31:0]),
        .swiglu_up_flat   (swiglu_up_flat[31:0]),
        .swiglu_out_valid (ref_swiglu_out_valid),
        .swiglu_out_flat  (ref_swiglu_out),
        .rope_in_valid    (rope_in_valid),
        .rope_x0_flat     (rope_x0_flat[31:0]),
        .rope_x1_flat     (rope_x1_flat[31:0]),
        .rope_phi_flat    (rope_phi_flat[15:0]),
        .rope_out_valid   (ref_rope_out_valid),
        .rope_y0_flat     (ref_rope_y0),
        .rope_y1_flat     (ref_rope_y1),
        .res_in_valid     (res_in_valid),
        .res_in_ready     (ref_res_in_ready),
        .res_in_last      (res_in_last),
        .res_a_flat       (res_a_flat[31:0]),
        .res_b_flat       (res_b_flat[31:0]),
        .res_out_valid    (ref_res_out_valid),
        .res_out_ready    (res_out_ready),
        .res_out_last     (ref_res_out_last),
        .res_y_flat       (ref_res_y)
    );

    // ------------------------------------------------------------------
    // Shadow tracking for mode-dispatch & idle invariants
    // ------------------------------------------------------------------
    logic       f_past_valid;
    logic [3:0] f_rsqrt_cnt;
    logic       f_rsqrt_expect_out;
    logic [3:0] f_norm_pipe;
    logic [5:0] f_swiglu_pipe;
    logic [6:0] f_rope_pipe;
    logic       f_res_s1_v, f_res_s2_v;
    logic       f_res_s1_last, f_res_s2_last;
    logic [4:0] f_mode_seen;
    logic       f_saw_active;

    initial begin
        f_past_valid       = 1'b0;
        f_rsqrt_cnt        = 4'd0;
        f_rsqrt_expect_out = 1'b0;
        f_norm_pipe        = 4'd0;
        f_swiglu_pipe      = 6'd0;
        f_rope_pipe        = 7'd0;
        f_res_s1_v         = 1'b0;
        f_res_s2_v         = 1'b0;
        f_res_s1_last      = 1'b0;
        f_res_s2_last      = 1'b0;
        f_mode_seen        = 5'd0;
        f_saw_active       = 1'b0;
    end

    wire f_rsqrt_special = (rsqrt_mean_sq[30:23] == 8'hFF) ||
                           (rsqrt_mean_sq[30:23] == 8'd0)  ||
                           rsqrt_mean_sq[31];
    wire f_res_s2_rdy    = !f_res_s2_v || res_out_ready;
    wire f_res_in_rdy    = !f_res_s1_v || f_res_s2_rdy;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            f_rsqrt_cnt        <= 4'd0;
            f_rsqrt_expect_out <= 1'b0;
            f_norm_pipe        <= 4'd0;
            f_swiglu_pipe      <= 6'd0;
            f_rope_pipe        <= 7'd0;
            f_res_s1_v         <= 1'b0;
            f_res_s2_v         <= 1'b0;
            f_res_s1_last      <= 1'b0;
            f_res_s2_last      <= 1'b0;
            f_mode_seen        <= 5'd0;
        end else begin
            // 1. rsqrt shadow state
            if (rsqrt_in_valid && rsqrt_in_ready) begin
                if (f_rsqrt_special) begin
                    f_rsqrt_cnt        <= 4'd0;
                    f_rsqrt_expect_out <= 1'b1;
                end else begin
                    f_rsqrt_cnt        <= 4'd1;
                    f_rsqrt_expect_out <= 1'b0;
                end
            end else if (f_rsqrt_cnt != 4'd0) begin
                if (f_rsqrt_cnt == 4'd12) begin
                    f_rsqrt_cnt        <= 4'd0;
                    f_rsqrt_expect_out <= 1'b1;
                end else begin
                    f_rsqrt_cnt        <= f_rsqrt_cnt + 4'd1;
                    f_rsqrt_expect_out <= 1'b0;
                end
            end else begin
                f_rsqrt_expect_out <= 1'b0;
            end

            // 2-4. Fixed-latency valid pipelines
            f_norm_pipe   <= {f_norm_pipe[2:0],   norm_scale_valid};
            f_swiglu_pipe <= {f_swiglu_pipe[4:0], swiglu_in_valid};
            f_rope_pipe   <= {f_rope_pipe[5:0],   rope_in_valid};

            // 5. Elastic 2-stage residual adder
            if (f_res_in_rdy) begin
                f_res_s1_v <= res_in_valid;
                if (res_in_valid)
                    f_res_s1_last <= res_in_last;
            end
            if (f_res_s2_rdy) begin
                f_res_s2_v <= f_res_s1_v;
                if (f_res_s1_v)
                    f_res_s2_last <= f_res_s1_last;
            end

            // Mode activation history since reset
            if (rsqrt_in_valid && rsqrt_in_ready) f_mode_seen[0] <= 1'b1;
            if (norm_scale_valid)                 f_mode_seen[1] <= 1'b1;
            if (swiglu_in_valid)                  f_mode_seen[2] <= 1'b1;
            if (rope_in_valid)                    f_mode_seen[3] <= 1'b1;
            if (res_in_valid && res_in_ready)     f_mode_seen[4] <= 1'b1;
        end
    end

    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;
        if (rst_n && (rsqrt_in_valid || norm_scale_valid || swiglu_in_valid ||
                      rope_in_valid || res_in_valid)) begin
            f_saw_active <= 1'b1;
        end
    end

    // Start in reset
    always_comb begin
        if (!f_past_valid)
            assume (!rst_n);
    end

    wire f_rsqrt_active  = (f_rsqrt_cnt != 4'd0) || f_rsqrt_expect_out;
    wire f_norm_active   = (f_norm_pipe != 4'd0);
    wire f_swiglu_active = (f_swiglu_pipe != 6'd0);
    wire f_rope_active   = (f_rope_pipe != 7'd0);
    wire f_res_active    = f_res_s1_v || f_res_s2_v;
    wire f_any_active    = f_rsqrt_active || f_norm_active || f_swiglu_active ||
                           f_rope_active  || f_res_active;

    // ------------------------------------------------------------------
    // Reset contract, mode-dispatch, and lane-isolation invariants
    // ------------------------------------------------------------------
    always_comb begin
        if (!rst_n) begin
            // Reset clears all valid & busy outputs (ready=1 means idle/not busy)
            assert (!rsqrt_out_valid);
            assert (rsqrt_in_ready);
            assert (rsqrt_inv_rms == ONE_F32);
            assert (!norm_out_valid);
            assert (norm_y_flat == 64'd0);
            assert (!swiglu_out_valid);
            assert (swiglu_out_flat == 64'd0);
            assert (!rope_out_valid);
            assert (rope_y0_flat == 64'd0);
            assert (rope_y1_flat == 64'd0);
            assert (!res_out_valid);
            assert (!res_out_last);
            assert (res_in_ready);
            assert (res_y_flat == 64'd0);
        end else if (f_past_valid) begin
            // Exact per-mode valid/ready dispatch tracking
            assert (rsqrt_out_valid == f_rsqrt_expect_out);
            assert (rsqrt_in_ready  == (f_rsqrt_cnt == 4'd0));
            assert (norm_out_valid  == f_norm_pipe[3]);
            assert (swiglu_out_valid == f_swiglu_pipe[5]);
            assert (rope_out_valid  == f_rope_pipe[6]);
            assert (res_in_ready    == f_res_in_rdy);
            assert (res_out_valid   == f_res_s2_v);
            if (res_out_valid) begin
                assert (res_out_last == f_res_s2_last);
            end

            // No spurious valid outputs while idle (per-mode & global)
            if (!f_rsqrt_active)  assert (!rsqrt_out_valid);
            if (!f_norm_active)   assert (!norm_out_valid);
            if (!f_swiglu_active) assert (!swiglu_out_valid);
            if (!f_rope_active)   assert (!rope_out_valid);
            if (!f_res_active)    assert (!res_out_valid);
            if (!f_any_active) begin
                assert ({rsqrt_out_valid, norm_out_valid, swiglu_out_valid,
                         rope_out_valid, res_out_valid} == 5'b00000);
            end

            // Valid outputs only assert for modes activated since reset
            if (!f_mode_seen[0]) assert (!rsqrt_out_valid && rsqrt_in_ready);
            if (!f_mode_seen[1]) assert (!norm_out_valid);
            if (!f_mode_seen[2]) assert (!swiglu_out_valid);
            if (!f_mode_seen[3]) assert (!rope_out_valid);
            if (!f_mode_seen[4]) assert (!res_out_valid);

            // Cross-lane data & control isolation against independent 1-lane ref
            assert (rsqrt_in_ready   == ref_rsqrt_in_ready);
            assert (rsqrt_out_valid  == ref_rsqrt_out_valid);
            assert (rsqrt_inv_rms    == ref_rsqrt_inv_rms);
            assert (norm_out_valid   == ref_norm_out_valid);
            assert (swiglu_out_valid == ref_swiglu_out_valid);
            assert (rope_out_valid   == ref_rope_out_valid);
            assert (res_in_ready     == ref_res_in_ready);
            assert (res_out_valid    == ref_res_out_valid);
            assert (res_out_last     == ref_res_out_last);

            assert (norm_y_flat[31:0]     == ref_norm_y);
            assert (swiglu_out_flat[31:0] == ref_swiglu_out);
            assert (rope_y0_flat[31:0]    == ref_rope_y0);
            assert (rope_y1_flat[31:0]    == ref_rope_y1);
            assert (res_y_flat[31:0]      == ref_res_y);

            // Inductive invariants tying shadow & reference internal pipeline state
            // (all reset identically on !rst_n; needed for unbounded k-induction
            // when res_out_ready stalls arbitrarily long).
            assert (dut.u_rsqrt.cnt <= 4'd12);
            assert (dut.u_rsqrt.cnt == f_rsqrt_cnt);
            assert (dut.u_rsqrt.cnt == ref_lane.u_rsqrt.cnt);
            assert (dut.u_rsqrt.latched_x == ref_lane.u_rsqrt.latched_x);
            assert (dut.g_lane[0].u_norm_scale.v_pipe == f_norm_pipe);
            assert (dut.g_lane[0].u_norm_scale.v_pipe == ref_lane.g_lane[0].u_norm_scale.v_pipe);
            assert (dut.g_lane[0].u_norm_scale.d_pipe[0] == ref_lane.g_lane[0].u_norm_scale.d_pipe[0]);
            assert (dut.g_lane[0].u_norm_scale.d_pipe[1] == ref_lane.g_lane[0].u_norm_scale.d_pipe[1]);
            assert (dut.g_lane[0].u_norm_scale.d_pipe[2] == ref_lane.g_lane[0].u_norm_scale.d_pipe[2]);
            assert (dut.g_lane[0].u_swiglu.v_pipe == f_swiglu_pipe);
            assert (dut.g_lane[0].u_swiglu.v_pipe == ref_lane.g_lane[0].u_swiglu.v_pipe);
            for (int k = 0; k < 5; k++) begin
                assert (dut.g_lane[0].u_swiglu.d_pipe[k] == ref_lane.g_lane[0].u_swiglu.d_pipe[k]);
            end
            assert (dut.g_lane[0].u_rope.v_pipe == f_rope_pipe);
            assert (dut.g_lane[0].u_rope.v_pipe == ref_lane.g_lane[0].u_rope.v_pipe);
            for (int k = 0; k < 6; k++) begin
                assert (dut.g_lane[0].u_rope.y0_pipe[k] == ref_lane.g_lane[0].u_rope.y0_pipe[k]);
                assert (dut.g_lane[0].u_rope.y1_pipe[k] == ref_lane.g_lane[0].u_rope.y1_pipe[k]);
            end
            assert (dut.g_lane[0].u_vec_add.g_pipe2.s1_v == f_res_s1_v);
            assert (dut.g_lane[0].u_vec_add.g_pipe2.s1_v == ref_lane.g_lane[0].u_vec_add.g_pipe2.s1_v);
            assert (dut.g_lane[0].u_vec_add.g_pipe2.s1_last == f_res_s1_last);
            assert (dut.g_lane[0].u_vec_add.g_pipe2.s1_last == ref_lane.g_lane[0].u_vec_add.g_pipe2.s1_last);
            assert (dut.g_lane[0].u_vec_add.g_pipe2.s1_y == ref_lane.g_lane[0].u_vec_add.g_pipe2.s1_y);
            // Lockstep synchronization across Lane 0 and Lane 1
            assert (dut.g_lane[1].u_norm_scale.v_pipe == f_norm_pipe);
            assert (dut.g_lane[1].u_swiglu.v_pipe == f_swiglu_pipe);
            assert (dut.g_lane[1].u_rope.v_pipe == f_rope_pipe);
            assert (dut.g_lane[1].u_vec_add.g_pipe2.s1_v == f_res_s1_v);
            assert (dut.g_lane[1].u_vec_add.g_pipe2.s1_last == f_res_s1_last);
            assert (dut.g_lane[1].u_vec_add.out_valid == f_res_s2_v);
            assert (dut.g_lane[1].u_vec_add.out_last == f_res_s2_last);
            // Active state implies the corresponding mode was activated since reset
            if (f_rsqrt_active)  assert (f_mode_seen[0]);
            if (f_norm_active)   assert (f_mode_seen[1]);
            if (f_swiglu_active) assert (f_mode_seen[2]);
            if (f_rope_active)   assert (f_mode_seen[3]);
            if (f_res_active)    assert (f_mode_seen[4]);
        end
    end

    // Sequential reset-boundary, retention, backpressure, and cover checks
    always_ff @(posedge clk) begin
        if (f_past_valid && $past(!rst_n)) begin
            assert (!rsqrt_out_valid);
            assert (rsqrt_in_ready);
            assert (rsqrt_inv_rms == ONE_F32);
            assert (!norm_out_valid);
            assert (norm_y_flat == 64'd0);
            assert (!swiglu_out_valid);
            assert (swiglu_out_flat == 64'd0);
            assert (!rope_out_valid);
            assert (rope_y0_flat == 64'd0);
            assert (rope_y1_flat == 64'd0);
            assert (!res_out_valid);
            assert (!res_out_last);
            assert (res_in_ready);
            assert (res_y_flat == 64'd0);
        end

        if (f_past_valid && rst_n && $past(rst_n)) begin
            // Idle output data retention on valid-only pipelines
            if (!norm_out_valid)   assert (norm_y_flat == $past(norm_y_flat));
            if (!swiglu_out_valid) assert (swiglu_out_flat == $past(swiglu_out_flat));
            if (!rope_out_valid)   assert (rope_y0_flat == $past(rope_y0_flat) &&
                                           rope_y1_flat == $past(rope_y1_flat));

            // Backpressure hold on residual adder
            if ($past(res_out_valid && !res_out_ready)) begin
                assert (res_out_valid);
                assert (res_out_last == $past(res_out_last));
                assert (res_y_flat   == $past(res_y_flat));
            end
        end

        // --------------------------------------------------------------
        // Cover properties: valid output reachable for every vector mode
        // --------------------------------------------------------------
        if (f_past_valid && rst_n) begin
            // Mode 1: Shared rsqrt valid output & busy state
            cover (rsqrt_out_valid && (f_mode_seen == 5'b00001));
            cover (!rsqrt_in_ready);

            // Mode 2: RMSNorm scale valid output with distinct non-zero lanes
            cover (norm_out_valid && (f_mode_seen == 5'b00010) &&
                   (norm_y_flat[31:0] != 32'd0) && (norm_y_flat[63:32] != 32'd0) &&
                   (norm_y_flat[31:0] != norm_y_flat[63:32]));

            // Mode 3: SwiGLU valid output with distinct non-zero lanes
            cover (swiglu_out_valid && (f_mode_seen == 5'b00100) &&
                   (swiglu_out_flat[31:0] != 32'd0) && (swiglu_out_flat[63:32] != 32'd0) &&
                   (swiglu_out_flat[31:0] != swiglu_out_flat[63:32]));

            // Mode 4: RoPE valid output with distinct non-zero lanes
            cover (rope_out_valid && (f_mode_seen == 5'b01000) &&
                   (rope_y0_flat[31:0] != 32'd0) && (rope_y0_flat[63:32] != 32'd0) &&
                   (rope_y0_flat[31:0] != rope_y0_flat[63:32]));

            // Mode 5: Residual VecAdd valid + last output with distinct non-zero lanes
            cover (res_out_valid && res_out_last && (f_mode_seen == 5'b10000) &&
                   (res_y_flat[31:0] != 32'd0) && (res_y_flat[63:32] != 32'd0) &&
                   (res_y_flat[31:0] != res_y_flat[63:32]));

            // Simultaneous multi-mode valid outputs and backpressure
            cover (norm_out_valid && swiglu_out_valid && rope_out_valid && res_out_valid);
            cover (res_out_valid && !res_out_ready);
        end

        // Mid-flight reset recovery cover
        cover (f_past_valid && !rst_n && f_saw_active);
    end

endmodule

`default_nettype wire
