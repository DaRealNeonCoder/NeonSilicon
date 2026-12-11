// Formal verification wrapper for rtl/top/gpt_oss_top.sv
`default_nettype none

module gpt_oss_top_fv #(
    parameter int MAX_LAYERS  = 4,
    parameter int LAYER_W     = $clog2(MAX_LAYERS),
    parameter int POS_W       = 8,
    parameter int WINDOW_SIZE = 4,
    parameter int WIN_W       = 2,
    parameter int FULL_DEPTH  = 8,
    parameter int ADDR_W      = 3,
    parameter int ROUTER_W    = 32,
    parameter int ROUTER_ID_W = 5
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Top-level token-pass control
    input  logic                    start,
    input  logic [LAYER_W-1:0]      num_layers,
    input  logic [POS_W-1:0]        token_pos_in,

    // External GEMV / Weight-DMA interface
    input  logic                    gemv_req_ready,
    input  logic                    gemv_done,

    // RMSNorm streaming interface
    input  logic                    rmsnorm_in_valid,
    input  logic                    rmsnorm_op,
    input  logic [31:0]             rmsnorm_x_in,
    input  logic [31:0]             rmsnorm_w_in,
    input  logic                    rmsnorm_stage_done,

    // RoPE (YaRN) streaming interface
    input  logic                    rope_in_valid,
    input  logic [31:0]             rope_x0,
    input  logic [31:0]             rope_x1,
    input  logic [15:0]             rope_phi,
    input  logic                    rope_stage_done,

    // KV Cache Ring interface
    input  logic                    kv_clear_all,
    input  logic                    kv_layer_clear_valid,
    input  logic [LAYER_W-1:0]      kv_layer_clear_id,
    input  logic                    kv_sliding_en,
    input  logic                    kv_iter_start,
    input  logic                    kv_iter_next,

    // Online Softmax with Sink interface
    input  logic                    softmax_start,
    input  logic                    softmax_use_sink,
    input  logic                    softmax_score_valid,
    input  logic                    softmax_finalize,
    input  logic [31:0]             softmax_score_in,
    input  logic                    attn_stage_done,

    // MoE Router Top-4 interface
    input  logic                    router_clear,
    input  logic                    router_in_valid,
    input  logic [ROUTER_W-1:0]     router_in_logit,
    input  logic [ROUTER_ID_W-1:0]  router_in_id,
    input  logic                    router_stage_done,

    // SwiGLU PWL64 interface
    input  logic                    swiglu_in_valid,
    input  logic [31:0]             swiglu_gate,
    input  logic [31:0]             swiglu_up,

    // Residual FP32 Vector Add interface
    input  logic                    res_in_valid,
    input  logic                    res_in_last,
    input  logic [31:0]             res_a,
    input  logic [31:0]             res_b,
    input  logic                    res_out_ready
);

    logic                    busy, done;
    logic [3:0]              state_out;
    logic [LAYER_W-1:0]      layer_idx;
    logic [POS_W-1:0]        token_pos;
    logic [1:0]              expert_slot;

    logic                    gemv_req_valid;
    logic [2:0]              gemv_req_op;
    logic [LAYER_W-1:0]      gemv_req_layer;
    logic [1:0]              gemv_req_expert_slot;

    logic                    rmsnorm_req_valid;
    logic                    rmsnorm_in_ready;
    logic                    rmsnorm_out_valid;
    logic [31:0]             rmsnorm_out;
    logic [31:0]             rmsnorm_inv_rms_out;

    logic                    rope_req_valid;
    logic                    rope_out_valid;
    logic [31:0]             rope_y0;
    logic [31:0]             rope_y1;

    logic                    kv_wr_valid;
    logic [LAYER_W-1:0]      kv_wr_layer;
    logic [ADDR_W-1:0]       kv_wr_slot_idx;
    logic [15:0]             kv_wr_token_pos;
    logic                    kv_wr_evicted;
    logic                    kv_iter_busy;
    logic                    kv_rd_valid;
    logic [LAYER_W-1:0]      kv_rd_layer;
    logic [ADDR_W-1:0]       kv_rd_slot_idx;
    logic [15:0]             kv_rd_token_pos;
    logic                    kv_rd_is_first;
    logic                    kv_rd_is_last;

    logic                    attn_req_valid;
    logic                    softmax_ready;
    logic                    softmax_step_valid;
    logic [31:0]             softmax_scale_old;
    logic [31:0]             softmax_weight_t;
    logic [31:0]             softmax_m_out;
    logic [31:0]             softmax_l_out;
    logic                    softmax_inv_l_valid;
    logic [31:0]             softmax_inv_l;

    logic                    router_req_valid;
    logic [4*ROUTER_W-1:0]   router_top_logit_flat;
    logic [4*ROUTER_ID_W-1:0] router_top_id_flat;
    logic [3:0]              router_top_valid;

    logic                    swiglu_out_valid;
    logic [31:0]             swiglu_out;

    logic                    res_req_valid;
    logic                    res_in_ready;
    logic                    res_out_valid;
    logic                    res_out_last;
    logic [31:0]             res_y;

    gpt_oss_top #(
        .MAX_LAYERS  (MAX_LAYERS),
        .LAYER_W     (LAYER_W),
        .POS_W       (POS_W),
        .WINDOW_SIZE (WINDOW_SIZE),
        .WIN_W       (WIN_W),
        .FULL_DEPTH  (FULL_DEPTH),
        .ADDR_W      (ADDR_W),
        .ROUTER_W    (ROUTER_W),
        .ROUTER_ID_W (ROUTER_ID_W)
    ) dut (.*);

    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;
    end

    // Keep reset asserted on cycle 0 so induction starts from a valid state
    always_comb begin
        if (!f_past_valid) assume (!rst_n);
    end

    wire [5:0] all_req_valids = {
        gemv_req_valid,
        rmsnorm_req_valid,
        rope_req_valid,
        attn_req_valid,
        router_req_valid,
        res_req_valid
    };

    always_comb begin
        // Valid enum state (0..14)
        assert (state_out <= 4'd14);
        // Mutual exclusion of busy and done
        assert (!(busy && done));
        // At most one external stage request valid at a time
        assert ($onehot0(all_req_valids));
        // expert_slot bounds (0..3)
        assert (expert_slot <= 2'd3);
        // GEMV op encoding is 0, 1, or 2 when valid
        if (gemv_req_valid) begin
            assert (gemv_req_op <= 3'd2);
        end
    end

    always_ff @(posedge clk) begin
        if (f_past_valid && !$past(rst_n)) begin
            // Reset behavior: outputs are idle after reset
            assert (!busy);
            assert (!done);
            assert (state_out == 4'd0);
            assert (all_req_valids == 6'b0);
        end

        if (f_past_valid && rst_n && $past(rst_n)) begin
            // No deadlock in DONE: always returns to IDLE
            if ($past(state_out) == 4'd14) begin
                assert (state_out == 4'd0);
            end
        end
    end

endmodule
`default_nettype wire
