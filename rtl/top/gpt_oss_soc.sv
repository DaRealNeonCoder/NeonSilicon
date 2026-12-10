`timescale 1ns/1ps
`default_nettype none

// gpt_oss_soc: Full-system SoC wrapper integrating:
//   - gpt_oss_top (multi-layer token-pass accelerator)
//   - weight_dma  (weight-streaming DMA)
//   - sdram_ctrl  (SDR SDRAM controller)
//
// Translates gpt_oss_top GEMV requests (op, layer, expert_slot) into weight_dma
// descriptors, streams 32-bit weight words from SDRAM, and pulses gemv_done
// back to gpt_oss_top when out_last is consumed.

module gpt_oss_soc #(
    parameter int MAX_LAYERS         = 32,
    parameter int LAYER_W            = $clog2(MAX_LAYERS),
    parameter int POS_W              = 16,
    parameter int WINDOW_SIZE        = 128,
    parameter int WIN_W              = 7,
    parameter int FULL_DEPTH         = 4096,
    parameter int ADDR_W             = 12,
    parameter int ROUTER_W           = 32,
    parameter int ROUTER_ID_W        = 5,
    parameter int SDRAM_ADDR_W       = 25,
    parameter int COUNT_W            = 16,
    parameter int STRIDE_W           = 16,
    parameter int BANK_W             = 2,
    parameter int ROW_W              = 13,
    parameter int COL_W              = 9,
    parameter int DQ_W               = 16,
    parameter int GEMV_ROWS          = 1,
    parameter logic [COUNT_W-1:0]      QKV_NUM_WORDS      = 16'd8,
    parameter logic [COUNT_W-1:0]      O_PROJ_NUM_WORDS   = 16'd4,
    parameter logic [COUNT_W-1:0]      EXPERT_NUM_WORDS   = 16'd4,
    parameter logic [STRIDE_W-1:0]     WEIGHT_STRIDE      = 16'd4,
    parameter logic [SDRAM_ADDR_W-1:0] LAYER_ADDR_STRIDE  = 25'h001000,
    parameter logic [SDRAM_ADDR_W-1:0] QKV_ADDR_OFFSET    = 25'h000000,
    parameter logic [SDRAM_ADDR_W-1:0] O_PROJ_ADDR_OFFSET = 25'h000400,
    parameter logic [SDRAM_ADDR_W-1:0] EXPERT_ADDR_OFFSET = 25'h000800,
    parameter logic [SDRAM_ADDR_W-1:0] EXPERT_SLOT_STRIDE = 25'h000100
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

    // Weight stream observability / backpressure
    output logic                    weight_out_valid,
    input  logic                    weight_out_ready,
    output logic [31:0]             weight_out_data,
    output logic                    weight_out_last,

    // MXFP4 x INT8 GEMV datapath (mxdot_wide_array)
    input  logic [255:0]            gemv_xq_blk,
    input  logic [GEMV_ROWS*8-1:0]  gemv_e_flat,
    output logic                    gemv_dot_valid,
    output logic [GEMV_ROWS*17-1:0] gemv_dot_flat,
    output logic [GEMV_ROWS*8-1:0]  gemv_e_out_flat,

    // RMSNorm streaming interface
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

    // RoPE (YaRN) streaming interface
    output logic                    rope_req_valid,
    input  logic                    rope_in_valid,
    input  logic [31:0]             rope_x0,
    input  logic [31:0]             rope_x1,
    input  logic [15:0]             rope_phi,
    output logic                    rope_out_valid,
    output logic [31:0]             rope_y0,
    output logic [31:0]             rope_y1,
    input  logic                    rope_stage_done,

    // KV Cache Ring interface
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

    // Online Softmax with Sink interface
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

    // MoE Router Top-4 interface
    output logic                    router_req_valid,
    input  logic                    router_clear,
    input  logic                    router_in_valid,
    input  logic [ROUTER_W-1:0]     router_in_logit,
    input  logic [ROUTER_ID_W-1:0]  router_in_id,
    output logic [4*ROUTER_W-1:0]   router_top_logit_flat,
    output logic [4*ROUTER_ID_W-1:0] router_top_id_flat,
    output logic [3:0]              router_top_valid,
    input  logic                    router_stage_done,

    // SwiGLU PWL64 interface
    input  logic                    swiglu_in_valid,
    input  logic [31:0]             swiglu_gate,
    input  logic [31:0]             swiglu_up,
    output logic                    swiglu_out_valid,
    output logic [31:0]             swiglu_out,

    // Residual FP32 Vector Add interface
    output logic                    res_req_valid,
    input  logic                    res_in_valid,
    output logic                    res_in_ready,
    input  logic                    res_in_last,
    input  logic [31:0]             res_a,
    input  logic [31:0]             res_b,
    output logic                    res_out_valid,
    input  logic                    res_out_ready,
    output logic                    res_out_last,
    output logic [31:0]             res_y,

    // External SDR SDRAM pins
    output logic [3:0]              sdram_cmd,
    output logic [BANK_W-1:0]       sdram_ba,
    output logic [ROW_W-1:0]        sdram_a,
    output logic [1:0]              sdram_dqm,
    output logic [DQ_W-1:0]         sdram_dq_out,
    input  logic [DQ_W-1:0]         sdram_dq_in,
    output logic                    sdram_dq_oe,
    output logic                    sdram_cke
);

    // GEMV <-> weight_dma bridge signals
    logic                    gemv_req_valid;
    logic                    gemv_req_ready;
    logic [2:0]              gemv_req_op;
    logic [LAYER_W-1:0]      gemv_req_layer;
    logic [1:0]              gemv_req_expert_slot;
    logic                    gemv_done;

    logic                    dma_desc_valid;
    logic                    dma_desc_ready;
    logic [SDRAM_ADDR_W-1:0] dma_desc_base_addr;
    logic [COUNT_W-1:0]      dma_desc_num_words;
    logic                    dma_done;
    logic                    gemv_active;

    // weight_dma <-> sdram_ctrl signals
    logic                    mem_req_valid;
    logic                    mem_req_ready;
    logic                    mem_req_we;
    logic [SDRAM_ADDR_W-1:0] mem_req_addr;
    logic [31:0]             mem_req_wdata;
    logic [3:0]              mem_req_be;
    logic                    mem_rsp_valid;
    logic [31:0]             mem_rsp_rdata;

    // Descriptor address & word count calculation
    logic [SDRAM_ADDR_W-1:0] layer_base;
    logic [SDRAM_ADDR_W-1:0] op_offset;

    assign layer_base = {{(SDRAM_ADDR_W-LAYER_W){1'b0}}, gemv_req_layer} * LAYER_ADDR_STRIDE;

    always_comb begin
        unique case (gemv_req_op)
            3'd0: begin
                op_offset          = QKV_ADDR_OFFSET;
                dma_desc_num_words = QKV_NUM_WORDS;
            end
            3'd1: begin
                op_offset          = O_PROJ_ADDR_OFFSET;
                dma_desc_num_words = O_PROJ_NUM_WORDS;
            end
            default: begin
                op_offset          = EXPERT_ADDR_OFFSET +
                                     ({{(SDRAM_ADDR_W-2){1'b0}}, gemv_req_expert_slot} * EXPERT_SLOT_STRIDE);
                dma_desc_num_words = EXPERT_NUM_WORDS;
            end
        endcase
    end

    assign dma_desc_base_addr = layer_base + op_offset;
    assign gemv_req_ready     = dma_desc_ready && !gemv_active && !gemv_done;
    assign dma_desc_valid     = gemv_req_valid && !gemv_active && !gemv_done;

    wire weight_last_beat = weight_out_valid && weight_out_ready && weight_out_last;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            gemv_active <= 1'b0;
            gemv_done   <= 1'b0;
        end else begin
            gemv_done <= 1'b0;

            if (dma_desc_valid && dma_desc_ready && (dma_desc_num_words != '0)) begin
                gemv_active <= 1'b1;
            end else if (weight_last_beat) begin
                gemv_active <= 1'b0;
                gemv_done   <= 1'b1;
            end else if (dma_done && !gemv_active) begin
                gemv_done   <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------------
    // 1. gpt_oss_top
    // ------------------------------------------------------------------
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
    ) u_gpt_oss_top (
        .clk                  (clk),
        .rst_n                (rst_n),
        .start                (start),
        .num_layers           (num_layers),
        .token_pos_in         (token_pos_in),
        .busy                 (busy),
        .done                 (done),
        .state_out            (state_out),
        .layer_idx            (layer_idx),
        .token_pos            (token_pos),
        .expert_slot          (expert_slot),
        .gemv_req_valid       (gemv_req_valid),
        .gemv_req_ready       (gemv_req_ready),
        .gemv_req_op          (gemv_req_op),
        .gemv_req_layer       (gemv_req_layer),
        .gemv_req_expert_slot (gemv_req_expert_slot),
        .gemv_done            (gemv_done),
        .rmsnorm_req_valid    (rmsnorm_req_valid),
        .rmsnorm_in_valid     (rmsnorm_in_valid),
        .rmsnorm_in_ready     (rmsnorm_in_ready),
        .rmsnorm_op           (rmsnorm_op),
        .rmsnorm_x_in         (rmsnorm_x_in),
        .rmsnorm_w_in         (rmsnorm_w_in),
        .rmsnorm_out_valid    (rmsnorm_out_valid),
        .rmsnorm_out          (rmsnorm_out),
        .rmsnorm_inv_rms_out  (rmsnorm_inv_rms_out),
        .rmsnorm_stage_done   (rmsnorm_stage_done),
        .rope_req_valid       (rope_req_valid),
        .rope_in_valid        (rope_in_valid),
        .rope_x0              (rope_x0),
        .rope_x1              (rope_x1),
        .rope_phi             (rope_phi),
        .rope_out_valid       (rope_out_valid),
        .rope_y0              (rope_y0),
        .rope_y1              (rope_y1),
        .rope_stage_done      (rope_stage_done),
        .kv_clear_all         (kv_clear_all),
        .kv_layer_clear_valid (kv_layer_clear_valid),
        .kv_layer_clear_id    (kv_layer_clear_id),
        .kv_sliding_en        (kv_sliding_en),
        .kv_wr_valid          (kv_wr_valid),
        .kv_wr_layer          (kv_wr_layer),
        .kv_wr_slot_idx       (kv_wr_slot_idx),
        .kv_wr_token_pos      (kv_wr_token_pos),
        .kv_wr_evicted        (kv_wr_evicted),
        .kv_iter_start        (kv_iter_start),
        .kv_iter_next         (kv_iter_next),
        .kv_iter_busy         (kv_iter_busy),
        .kv_rd_valid          (kv_rd_valid),
        .kv_rd_layer          (kv_rd_layer),
        .kv_rd_slot_idx       (kv_rd_slot_idx),
        .kv_rd_token_pos      (kv_rd_token_pos),
        .kv_rd_is_first       (kv_rd_is_first),
        .kv_rd_is_last        (kv_rd_is_last),
        .attn_req_valid       (attn_req_valid),
        .softmax_ready        (softmax_ready),
        .softmax_start        (softmax_start),
        .softmax_use_sink     (softmax_use_sink),
        .softmax_score_valid  (softmax_score_valid),
        .softmax_finalize     (softmax_finalize),
        .softmax_score_in     (softmax_score_in),
        .softmax_step_valid   (softmax_step_valid),
        .softmax_scale_old    (softmax_scale_old),
        .softmax_weight_t     (softmax_weight_t),
        .softmax_m_out        (softmax_m_out),
        .softmax_l_out        (softmax_l_out),
        .softmax_inv_l_valid  (softmax_inv_l_valid),
        .softmax_inv_l        (softmax_inv_l),
        .attn_stage_done      (attn_stage_done),
        .router_req_valid     (router_req_valid),
        .router_clear         (router_clear),
        .router_in_valid      (router_in_valid),
        .router_in_logit      (router_in_logit),
        .router_in_id         (router_in_id),
        .router_top_logit_flat(router_top_logit_flat),
        .router_top_id_flat   (router_top_id_flat),
        .router_top_valid     (router_top_valid),
        .router_stage_done    (router_stage_done),
        .swiglu_in_valid      (swiglu_in_valid),
        .swiglu_gate          (swiglu_gate),
        .swiglu_up            (swiglu_up),
        .swiglu_out_valid     (swiglu_out_valid),
        .swiglu_out           (swiglu_out),
        .res_req_valid        (res_req_valid),
        .res_in_valid         (res_in_valid),
        .res_in_ready         (res_in_ready),
        .res_in_last          (res_in_last),
        .res_a                (res_a),
        .res_b                (res_b),
        .res_out_valid        (res_out_valid),
        .res_out_ready        (res_out_ready),
        .res_out_last         (res_out_last),
        .res_y                (res_y)
    );

    // ------------------------------------------------------------------
    // 2. weight_dma
    // ------------------------------------------------------------------
    weight_dma #(
        .ADDR_W   (SDRAM_ADDR_W),
        .DATA_W   (32),
        .COUNT_W  (COUNT_W),
        .STRIDE_W (STRIDE_W)
    ) u_weight_dma (
        .clk            (clk),
        .rst_n          (rst_n),
        .desc_valid     (dma_desc_valid),
        .desc_ready     (dma_desc_ready),
        .desc_base_addr (dma_desc_base_addr),
        .desc_num_words (dma_desc_num_words),
        .desc_stride    (WEIGHT_STRIDE),
        .done           (dma_done),
        .req_valid      (mem_req_valid),
        .req_ready      (mem_req_ready),
        .req_we         (mem_req_we),
        .req_addr       (mem_req_addr),
        .req_wdata      (mem_req_wdata),
        .req_be         (mem_req_be),
        .rsp_valid      (mem_rsp_valid),
        .rsp_rdata      (mem_rsp_rdata),
        .out_valid      (weight_out_valid),
        .out_ready      (weight_out_ready),
        .out_data       (weight_out_data),
        .out_last       (weight_out_last)
    );

    // ------------------------------------------------------------------
    // 3. sdram_ctrl
    // ------------------------------------------------------------------
    sdram_ctrl #(
        .BANK_W (BANK_W),
        .ROW_W  (ROW_W),
        .COL_W  (COL_W),
        .DQ_W   (DQ_W),
        .ADDR_W (SDRAM_ADDR_W)
    ) u_sdram_ctrl (
        .clk       (clk),
        .rst_n     (rst_n),
        .req_valid (mem_req_valid),
        .req_ready (mem_req_ready),
        .req_we    (mem_req_we),
        .req_addr  (mem_req_addr),
        .req_wdata (mem_req_wdata),
        .req_be    (mem_req_be),
        .rsp_valid (mem_rsp_valid),
        .rsp_rdata (mem_rsp_rdata),
        .sd_cmd    (sdram_cmd),
        .sd_ba     (sdram_ba),
        .sd_a      (sdram_a),
        .sd_dqm    (sdram_dqm),
        .sd_dq_out (sdram_dq_out),
        .sd_dq_in  (sdram_dq_in),
        .sd_dq_oe  (sdram_dq_oe),
        .sd_cke    (sdram_cke)
    );

    // ------------------------------------------------------------------
    // 4. mxdot_wide_array (consumes 32-bit weight_dma stream)
    // ------------------------------------------------------------------
    localparam int GEMV_WORDS_PER_BLK = GEMV_ROWS * 4;
    localparam int GEMV_WORD_IDX_W    = (GEMV_WORDS_PER_BLK > 1) ? $clog2(GEMV_WORDS_PER_BLK) : 1;

    logic [GEMV_WORD_IDX_W-1:0]   mxdot_word_idx;
    logic [GEMV_ROWS*128-1:0]     mxdot_codes_buf;
    logic [GEMV_ROWS*128-1:0]     mxdot_codes_flat;
    logic                         mxdot_in_valid;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            mxdot_word_idx   <= '0;
            mxdot_codes_buf  <= '0;
            mxdot_codes_flat <= '0;
            mxdot_in_valid   <= 1'b0;
        end else begin
            mxdot_in_valid <= 1'b0;

            if (dma_desc_valid && dma_desc_ready) begin
                mxdot_word_idx <= '0;
            end else if (weight_out_valid && weight_out_ready) begin
                if (mxdot_word_idx == GEMV_WORD_IDX_W'(GEMV_WORDS_PER_BLK - 1)) begin
                    mxdot_codes_flat <= mxdot_codes_buf;
                    mxdot_codes_flat[32*(GEMV_WORDS_PER_BLK-1) +: 32] <= weight_out_data;
                    mxdot_in_valid   <= 1'b1;
                    mxdot_word_idx   <= '0;
                end else begin
                    mxdot_codes_buf[32*mxdot_word_idx +: 32] <= weight_out_data;
                    mxdot_word_idx <= weight_out_last ? '0 : (mxdot_word_idx + 1'b1);
                end
            end
        end
    end

    mxdot_wide_array #(
        .ROWS (GEMV_ROWS)
    ) u_mxdot_wide_array (
        .clk        (clk),
        .rst_n      (rst_n),
        .in_valid   (mxdot_in_valid),
        .xq_blk     (gemv_xq_blk),
        .codes_flat (mxdot_codes_flat),
        .e_flat     (gemv_e_flat),
        .out_valid  (gemv_dot_valid),
        .dots_flat  (gemv_dot_flat),
        .e_out_flat (gemv_e_out_flat)
    );

endmodule
`default_nettype wire
