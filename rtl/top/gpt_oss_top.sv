// gpt_oss_top: Top-level accelerator integration for the gpt-oss architecture.
//
// Integrates:
//   - layer_sequencer      (multi-layer token-pass FSM)
//   - rmsnorm_lut          (shared attention/MLP RMSNorm)
//   - rope_yarn            (YaRN rotary position embedding)
//   - kv_cache_ring        (sliding/full KV cache ring buffer)
//   - online_softmax_sink  (FlashAttention-style online softmax with sink)
//   - router_top4          (streaming Top-4 MoE router)
//   - swiglu_pwl64         (clamped SwiGLU activation)
//   - vec_add_fp32         (shared FP32 residual adder)
//
// Exposes clean external GEMV / weight-DMA request-done handshakes and
// streaming datapath ports for each sub-block.
// Bit-exact against model/gpt_oss_top.py:GptOssTopModel.
`default_nettype none

module gpt_oss_top #(
    parameter int MAX_LAYERS  = 32,
    parameter int LAYER_W     = $clog2(MAX_LAYERS),
    parameter int POS_W       = 16,
    parameter int WINDOW_SIZE = 128,
    parameter int WIN_W       = 7,
    parameter int FULL_DEPTH  = 4096,
    parameter int ADDR_W      = 12,
    parameter int ROUTER_W    = 32,
    parameter int ROUTER_ID_W = 5
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Top-level token-pass control
    input  logic                    start,
    input  logic [LAYER_W-1:0]      num_layers,
    input  logic [POS_W-1:0]        token_pos_in,
    output logic                    busy,
    output logic                    done,

    // Sequencer observability
    output logic [3:0]              state_out,
    output logic [LAYER_W-1:0]      layer_idx,
    output logic [POS_W-1:0]        token_pos,
    output logic [1:0]              expert_slot,

    // External GEMV / Weight-DMA interface (QKV_PROJ, O_PROJ, EXPERT_LOOP)
    output logic                    gemv_req_valid,
    input  logic                    gemv_req_ready,
    output logic [2:0]              gemv_req_op,      // 0=QKV, 1=O_PROJ, 2=EXPERT
    output logic [LAYER_W-1:0]      gemv_req_layer,
    output logic [1:0]              gemv_req_expert_slot,
    input  logic                    gemv_done,

    // RMSNorm streaming interface (shared: S_RMSNORM_ATTN / S_RMSNORM_MLP)
    output logic                    rmsnorm_req_valid,
    input  logic                    rmsnorm_in_valid,
    output logic                    rmsnorm_in_ready,
    input  logic                    rmsnorm_op,
    input  logic [31:0]             rmsnorm_x_in,
    input  logic [31:0]             rmsnorm_w_in,
    output logic                    rmsnorm_out_valid,
    output logic [31:0]             rmsnorm_out,
    output logic [31:0]             rmsnorm_inv_rms_out,
    input  logic                    rmsnorm_stage_done,

    // RoPE (YaRN) streaming interface (S_ROPE)
    output logic                    rope_req_valid,
    input  logic                    rope_in_valid,
    input  logic [31:0]             rope_x0,
    input  logic [31:0]             rope_x1,
    input  logic [15:0]             rope_phi,
    output logic                    rope_out_valid,
    output logic [31:0]             rope_y0,
    output logic [31:0]             rope_y1,
    input  logic                    rope_stage_done,

    // KV Cache Ring interface (S_KV_UPDATE auto-append, S_ATTN_SCORE_SOFTMAX read-iter)
    input  logic                    kv_clear_all,
    input  logic                    kv_layer_clear_valid,
    input  logic [LAYER_W-1:0]      kv_layer_clear_id,
    input  logic                    kv_sliding_en,
    output logic                    kv_wr_valid,
    output logic [LAYER_W-1:0]      kv_wr_layer,
    output logic [ADDR_W-1:0]       kv_wr_slot_idx,
    output logic [15:0]             kv_wr_token_pos,
    output logic                    kv_wr_evicted,
    input  logic                    kv_iter_start,
    input  logic                    kv_iter_next,
    output logic                    kv_iter_busy,
    output logic                    kv_rd_valid,
    output logic [LAYER_W-1:0]      kv_rd_layer,
    output logic [ADDR_W-1:0]       kv_rd_slot_idx,
    output logic [15:0]             kv_rd_token_pos,
    output logic                    kv_rd_is_first,
    output logic                    kv_rd_is_last,

    // Online Softmax with Sink interface (S_ATTN_SCORE_SOFTMAX)
    output logic                    attn_req_valid,
    output logic                    softmax_ready,
    input  logic                    softmax_start,
    input  logic                    softmax_use_sink,
    input  logic                    softmax_score_valid,
    input  logic                    softmax_finalize,
    input  logic [31:0]             softmax_score_in,
    output logic                    softmax_step_valid,
    output logic [31:0]             softmax_scale_old,
    output logic [31:0]             softmax_weight_t,
    output logic [31:0]             softmax_m_out,
    output logic [31:0]             softmax_l_out,
    output logic                    softmax_inv_l_valid,
    output logic [31:0]             softmax_inv_l,
    input  logic                    attn_stage_done,

    // MoE Router Top-4 interface (S_ROUTER_TOP4)
    output logic                    router_req_valid,
    input  logic                    router_clear,
    input  logic                    router_in_valid,
    input  logic [ROUTER_W-1:0]     router_in_logit,
    input  logic [ROUTER_ID_W-1:0]  router_in_id,
    output logic [4*ROUTER_W-1:0]   router_top_logit_flat,
    output logic [4*ROUTER_ID_W-1:0] router_top_id_flat,
    output logic [3:0]              router_top_valid,
    input  logic                    router_stage_done,

    // SwiGLU PWL64 interface (S_EXPERT_LOOP)
    input  logic                    swiglu_in_valid,
    input  logic [31:0]             swiglu_gate,
    input  logic [31:0]             swiglu_up,
    output logic                    swiglu_out_valid,
    output logic [31:0]             swiglu_out,

    // Residual FP32 Vector Add interface (shared: S_RESIDUAL_1 / S_RESIDUAL_2)
    output logic                    res_req_valid,
    input  logic                    res_in_valid,
    output logic                    res_in_ready,
    input  logic                    res_in_last,
    input  logic [31:0]             res_a,
    input  logic [31:0]             res_b,
    output logic                    res_out_valid,
    input  logic                    res_out_ready,
    output logic                    res_out_last,
    output logic [31:0]             res_y
);

    // Sequencer state encoding (mirrors layer_sequencer.sv)
    localparam logic [3:0] S_RMSNORM_ATTN       = 4'd2;
    localparam logic [3:0] S_QKV_PROJ           = 4'd3;
    localparam logic [3:0] S_ROPE               = 4'd4;
    localparam logic [3:0] S_KV_UPDATE          = 4'd5;
    localparam logic [3:0] S_ATTN_SCORE_SOFTMAX = 4'd6;
    localparam logic [3:0] S_O_PROJ             = 4'd7;
    localparam logic [3:0] S_RESIDUAL_1         = 4'd8;
    localparam logic [3:0] S_RMSNORM_MLP        = 4'd9;
    localparam logic [3:0] S_ROUTER_TOP4        = 4'd10;
    localparam logic [3:0] S_EXPERT_LOOP        = 4'd11;
    localparam logic [3:0] S_RESIDUAL_2         = 4'd12;

    // Sequencer handshake wires
    logic rmsnorm_attn_valid, rmsnorm_attn_done;
    logic qkv_proj_valid,     qkv_proj_done;
    logic rope_valid,         rope_done;
    logic kv_update_valid,    kv_update_done;
    logic attn_score_valid,   attn_score_done;
    logic o_proj_valid,       o_proj_done;
    logic residual_1_valid,   residual_1_done;
    logic rmsnorm_mlp_valid,  rmsnorm_mlp_done;
    logic router_top4_valid,  router_top4_done;
    logic expert_valid,       expert_done;
    logic residual_2_valid,   residual_2_done;

    // ------------------------------------------------------------------
    // 1. Layer Sequencer FSM
    // ------------------------------------------------------------------
    layer_sequencer #(
        .MAX_LAYERS (MAX_LAYERS),
        .LAYER_W    (LAYER_W),
        .POS_W      (POS_W)
    ) u_layer_sequencer (
        .clk                (clk),
        .rst_n              (rst_n),
        .start              (start),
        .num_layers         (num_layers),
        .token_pos_in       (token_pos_in),
        .busy               (busy),
        .done               (done),
        .state_out          (state_out),
        .layer_idx          (layer_idx),
        .token_pos          (token_pos),
        .expert_slot        (expert_slot),
        .rmsnorm_attn_valid (rmsnorm_attn_valid),
        .rmsnorm_attn_ready (rmsnorm_in_ready),
        .rmsnorm_attn_done  (rmsnorm_attn_done),
        .qkv_proj_valid     (qkv_proj_valid),
        .qkv_proj_ready     (gemv_req_ready),
        .qkv_proj_done      (qkv_proj_done),
        .rope_valid         (rope_valid),
        .rope_ready         (1'b1),
        .rope_done          (rope_done),
        .kv_update_valid    (kv_update_valid),
        .kv_update_ready    (1'b1),
        .kv_update_done     (kv_update_done),
        .attn_score_valid   (attn_score_valid),
        .attn_score_ready   (softmax_ready),
        .attn_score_done    (attn_score_done),
        .o_proj_valid       (o_proj_valid),
        .o_proj_ready       (gemv_req_ready),
        .o_proj_done        (o_proj_done),
        .residual_1_valid   (residual_1_valid),
        .residual_1_ready   (res_in_ready),
        .residual_1_done    (residual_1_done),
        .rmsnorm_mlp_valid  (rmsnorm_mlp_valid),
        .rmsnorm_mlp_ready  (rmsnorm_in_ready),
        .rmsnorm_mlp_done   (rmsnorm_mlp_done),
        .router_top4_valid  (router_top4_valid),
        .router_top4_ready  (1'b1),
        .router_top4_done   (router_top4_done),
        .expert_valid       (expert_valid),
        .expert_ready       (gemv_req_ready),
        .expert_done        (expert_done),
        .residual_2_valid   (residual_2_valid),
        .residual_2_ready   (res_in_ready),
        .residual_2_done    (residual_2_done)
    );

    // Multiplexed request & done routing
    assign rmsnorm_req_valid = rmsnorm_attn_valid | rmsnorm_mlp_valid;
    assign rmsnorm_attn_done = rmsnorm_stage_done && (state_out == S_RMSNORM_ATTN);
    assign rmsnorm_mlp_done  = rmsnorm_stage_done && (state_out == S_RMSNORM_MLP);

    assign gemv_req_valid       = qkv_proj_valid | o_proj_valid | expert_valid;
    assign gemv_req_op          = qkv_proj_valid ? 3'd0 :
                                  o_proj_valid   ? 3'd1 : 3'd2;
    assign gemv_req_layer       = layer_idx;
    assign gemv_req_expert_slot = expert_slot;
    assign qkv_proj_done        = gemv_done && (state_out == S_QKV_PROJ);
    assign o_proj_done          = gemv_done && (state_out == S_O_PROJ);
    assign expert_done          = gemv_done && (state_out == S_EXPERT_LOOP);

    assign rope_req_valid   = rope_valid;
    assign rope_done        = rope_stage_done && (state_out == S_ROPE);

    assign kv_update_done   = kv_wr_valid && (state_out == S_KV_UPDATE);

    assign attn_req_valid   = attn_score_valid;
    assign attn_score_done  = attn_stage_done && (state_out == S_ATTN_SCORE_SOFTMAX);

    assign router_req_valid = router_top4_valid;
    assign router_top4_done = router_stage_done && (state_out == S_ROUTER_TOP4);

    assign res_req_valid    = residual_1_valid | residual_2_valid;
    logic res_last_fire;
    assign res_last_fire    = res_out_valid && res_out_ready && res_out_last;
    assign residual_1_done  = res_last_fire && (state_out == S_RESIDUAL_1);
    assign residual_2_done  = res_last_fire && (state_out == S_RESIDUAL_2);

    // ------------------------------------------------------------------
    // 2. Shared RMSNorm (Attention & MLP)
    // ------------------------------------------------------------------
    rmsnorm_lut u_rmsnorm (
        .clk         (clk),
        .rst_n       (rst_n),
        .in_valid    (rmsnorm_in_valid),
        .in_ready    (rmsnorm_in_ready),
        .op          (rmsnorm_op),
        .x_in        (rmsnorm_x_in),
        .w_in        (rmsnorm_w_in),
        .out_valid   (rmsnorm_out_valid),
        .out         (rmsnorm_out),
        .inv_rms_out (rmsnorm_inv_rms_out)
    );

    // ------------------------------------------------------------------
    // 3. RoPE (YaRN)
    // ------------------------------------------------------------------
    rope_yarn u_rope (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (rope_in_valid),
        .x0        (rope_x0),
        .x1        (rope_x1),
        .phi       (rope_phi),
        .out_valid (rope_out_valid),
        .y0        (rope_y0),
        .y1        (rope_y1)
    );

    // ------------------------------------------------------------------
    // 4. KV Cache Ring
    // ------------------------------------------------------------------
    kv_cache_ring #(
        .NUM_LAYERS  (MAX_LAYERS),
        .LAYER_W     (LAYER_W),
        .WINDOW_SIZE (WINDOW_SIZE),
        .WIN_W       (WIN_W),
        .FULL_DEPTH  (FULL_DEPTH),
        .ADDR_W      (ADDR_W)
    ) u_kv_cache (
        .clk               (clk),
        .rst_n             (rst_n),
        .clear_all         (kv_clear_all),
        .layer_clear_valid (kv_layer_clear_valid),
        .layer_clear_id    (kv_layer_clear_id),
        .append_valid      (kv_update_valid),
        .append_layer      (layer_idx),
        .append_sliding_en (kv_sliding_en),
        .wr_valid          (kv_wr_valid),
        .wr_layer          (kv_wr_layer),
        .wr_slot_idx       (kv_wr_slot_idx),
        .wr_token_pos      (kv_wr_token_pos),
        .wr_evicted        (kv_wr_evicted),
        .iter_start        (kv_iter_start),
        .iter_layer        (layer_idx),
        .iter_sliding_en   (kv_sliding_en),
        .iter_next         (kv_iter_next),
        .iter_busy         (kv_iter_busy),
        .rd_valid          (kv_rd_valid),
        .rd_layer          (kv_rd_layer),
        .rd_slot_idx       (kv_rd_slot_idx),
        .rd_token_pos      (kv_rd_token_pos),
        .rd_is_first       (kv_rd_is_first),
        .rd_is_last        (kv_rd_is_last)
    );

    // ------------------------------------------------------------------
    // 5. Online Softmax with Sink
    // ------------------------------------------------------------------
    online_softmax_sink u_softmax (
        .clk         (clk),
        .rst_n       (rst_n),
        .ready       (softmax_ready),
        .start       (softmax_start),
        .use_sink    (softmax_use_sink),
        .score_valid (softmax_score_valid),
        .finalize    (softmax_finalize),
        .score_in    (softmax_score_in),
        .step_valid  (softmax_step_valid),
        .scale_old   (softmax_scale_old),
        .weight_t    (softmax_weight_t),
        .m_out       (softmax_m_out),
        .l_out       (softmax_l_out),
        .inv_l_valid (softmax_inv_l_valid),
        .inv_l       (softmax_inv_l)
    );

    // ------------------------------------------------------------------
    // 6. MoE Router Top-4
    // ------------------------------------------------------------------
    router_top4 #(
        .W    (ROUTER_W),
        .ID_W (ROUTER_ID_W)
    ) u_router (
        .clk            (clk),
        .rst_n          (rst_n),
        .clear          (router_clear),
        .in_valid       (router_in_valid),
        .in_logit       (router_in_logit),
        .in_id          (router_in_id),
        .top_logit_flat (router_top_logit_flat),
        .top_id_flat    (router_top_id_flat),
        .top_valid      (router_top_valid)
    );

    // ------------------------------------------------------------------
    // 7. SwiGLU PWL64
    // ------------------------------------------------------------------
    swiglu_pwl64 u_swiglu (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (swiglu_in_valid),
        .gate      (swiglu_gate),
        .up        (swiglu_up),
        .out_valid (swiglu_out_valid),
        .out       (swiglu_out)
    );

    // ------------------------------------------------------------------
    // 8. Shared FP32 Residual Vector Adder
    // ------------------------------------------------------------------
    vec_add_fp32 u_vec_add (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (res_in_valid),
        .in_ready  (res_in_ready),
        .in_last   (res_in_last),
        .a         (res_a),
        .b         (res_b),
        .out_valid (res_out_valid),
        .out_ready (res_out_ready),
        .out_last  (res_out_last),
        .y         (res_y)
    );

endmodule
`default_nettype wire
