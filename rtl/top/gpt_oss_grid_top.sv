// Host-scheduled NeonGrid cluster. Ports expose the logical memory/controller
// boundary, not a PCIe or HBM PHY. See docs/NEONGRID.md for transaction order.
`default_nettype none
module gpt_oss_grid_top #(
    parameter int TOKENS=8, ROWS=16, TILES=1, KV=8, GROUP=8, LANES=64, PAGES=262144,
    parameter int GROUPS=1, WIDTH=1,
    localparam int H=KV*GROUP,
    localparam int R=ROWS*TILES,
    localparam int N=TOKENS*R*GROUPS
) (
    input logic clk,rst_n,
    // Router logits and externally normalized top-four probabilities
    input logic router_clear,router_valid,use_router,
    input logic [4:0] router_id,
    input logic [31:0] router_logit,
    output logic [19:0] top_ids,
    output logic [127:0] top_logits,
    output logic [3:0] top_valid,
    input logic route_valid,route_last,
    output logic route_ready,
    input logic [6:0] route_stream,
    input logic [19:0] route_ids,
    input logic [127:0] route_prob,
    output logic group_valid,
    output logic [4:0] expert,
    output logic [TOKENS-1:0] group_mask,
    output logic [TOKENS*7-1:0] group_stream,
    output logic expert_last,batch_done,
    input logic act_write,act_bank,act_pair,
    input logic [255:0] act_xq_hi,
    input logic [31:0] act_dx_hi,
    input logic [6:0] act_stream,
    input logic [7:0] act_block,
    input logic [255:0] act_xq,
    input logic [31:0] act_dx,
    input logic desc_valid,
    output logic desc_ready,
    input logic [37:0] desc_base,
    input logic [8:0] desc_blocks,
    input logic [4:0] desc_layer,
    output logic [3:0] req_valid,
    input logic [3:0] req_ready,
    output logic [151:0] req_addr,
    input logic [3:0] rsp_valid,
    input logic [R*136-1:0] rsp_data,
    input logic run_valid,run_dense,run_bank,run_replay,run_release,run_scatter,run_rewind,
    input logic [11:0] run_channel,
    input logic [TOKENS-1:0] dense_mask,
    input logic [TOKENS*7-1:0] dense_stream,
    output logic run_ready,
    output logic result_valid,
    input logic result_ready,
    output logic [4:0] result_layer,
    output logic [N*32-1:0] result,
    output logic [N-1:0] overflow,
    output logic sum_valid,
    output logic [WIDTH*32-1:0] sum_value,
    output logic [18:0] sum_addr,
    // Continuous batching and KV translation
    input logic cmd_valid,
    output logic cmd_ready,
    input logic [1:0] cmd_op, // 0=open, 1=reserve next token, 2=retire
    input logic [6:0] cmd_stream,
    output logic cmd_done,cmd_error,
    output logic [6:0] done_stream,
    output logic [15:0] done_length,
    input logic lookup_valid,lookup_stall,
    input logic [6:0] lookup_stream,
    input logic [4:0] lookup_layer,
    input logic [14:0] lookup_pos,
    output logic lookup_done,lookup_hit,
    output logic [37:0] kv_byte_offset,
    input logic [KV*128*16-1:0] kv_in,
    output logic [KV*128*8-1:0] kv_out,
    // GQA
    input logic attn_valid,
    output logic attn_ready,
    input logic [6:0] attn_stream,
    input logic [15:0] context_len,
    input logic [H*512-1:0] query,
    input logic [H*32-1:0] sinks,
    input logic [KV-1:0] kv_valid,
    output logic [KV-1:0] kv_ready,
    input logic [KV*512-1:0] keys,values,
    output logic context_valid,
    input logic context_ready,
    output logic [6:0] context_stream,
    output logic [2:0] context_chunk,
    output logic [H*128-1:0] context_data,

    // 1. Shared RMSNorm rsqrt unit (1x OP_RSQRT per 2880-d vector)
    input  logic                    rsqrt_in_valid,
    output logic                    rsqrt_in_ready,
    input  logic [31:0]             rsqrt_mean_sq,
    output logic                    rsqrt_out_valid,
    output logic [31:0]             rsqrt_inv_rms,

    // 2. LANES-wide pipelined RMSNorm scaler (1 vector of LANES elems/cycle)
    input  logic                    norm_scale_valid,
    input  logic [LANES*32-1:0]     norm_x_flat,
    input  logic [LANES*32-1:0]     norm_w_flat,
    output logic                    norm_out_valid,
    output logic [LANES*32-1:0]     norm_y_flat,

    // 3. LANES-wide Clamped SwiGLU PWL64 (1 vector of LANES elems/cycle)
    input  logic                    swiglu_in_valid,
    input  logic [LANES*32-1:0]     swiglu_gate_flat,
    input  logic [LANES*32-1:0]     swiglu_up_flat,
    output logic                    swiglu_out_valid,
    output logic [LANES*32-1:0]     swiglu_out_flat,

    // 4. LANES-wide YaRN RoPE (LANES complex pairs = 2*LANES elems/cycle)
    input  logic                    rope_in_valid,
    input  logic [LANES*32-1:0]     rope_x0_flat,
    input  logic [LANES*32-1:0]     rope_x1_flat,
    input  logic [LANES*16-1:0]     rope_phi_flat,
    output logic                    rope_out_valid,
    output logic [LANES*32-1:0]     rope_y0_flat,
    output logic [LANES*32-1:0]     rope_y1_flat,

    // 5. LANES-wide 2-stage pipelined FP32 Residual Adder (1 vector of LANES elems/cycle)
    input  logic                    res_in_valid,
    output logic                    res_in_ready,
    input  logic                    res_in_last,
    input  logic [LANES*32-1:0]     res_a_flat,
    input  logic [LANES*32-1:0]     res_b_flat,
    output logic                    res_out_valid,
    input  logic                    res_out_ready,
    output logic                    res_out_last,
    output logic [LANES*32-1:0]     res_y_flat
);
    router_top4 router(.clk,.rst_n,.clear(router_clear),.in_valid(router_valid),
        .in_id(router_id),.in_logit(router_logit),.top_id_flat(top_ids),
        .top_logit_flat(top_logits),.top_valid);
    grid_experts #(.TOKENS(TOKENS),.ROWS(ROWS),.TILES(TILES),.GROUPS(GROUPS),.WIDTH(WIDTH)) projections(
        .route_ids(use_router ? top_ids : route_ids),.*);
    paged_kv_ctrl #(.PAGES(PAGES)) kv_controller(.*);
    kv_quant_int8 #(.N(KV*128)) quantizer(.*);
    gqa_batched_attn #(.KV(KV),.GROUP(GROUP)) attention(.*);
    gpt_oss_vec_simd #(.LANES(LANES)) vectors(.*);
endmodule
`default_nettype wire
