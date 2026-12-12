// Partition streams over 64-tile clusters and multicast
// the common weight schedule. KV address spaces are local to each cluster.
`default_nettype none
module neongrid_fabric #(
    parameter int C=2, ENGINES=8, ALL_SRAM=0, WIDTH=128,
    parameter int KV_PAGES=ALL_SRAM!=0 ? 16384/C : 262144
) (
    input logic clk,rst_n,
    input logic [C-1:0] host_valid,
    output logic [C-1:0] host_ready,invalid_cmd,
    input logic [C-1:0][127:0] host_data,
    output logic [3:0][16:0] arvalid,
    input logic [3:0][16:0] arready,
    output logic [3:0][37:0] araddr,
    output logic [3:0][7:0] arlen,
    output logic [3:0][2:0] arsize,
    output logic [3:0][1:0] arburst,
    input logic [3:0][16:0] rvalid,rlast,
    output logic [3:0][16:0] rready,
    input logic [3:0][33:0] rresp,
    input logic [3:0][17*512-1:0] rdata,
    output logic [3:0] fault,
    // SRAM-only programming and cache controls.
    input logic weight_load,
    input logic [1:0] load_stack,
    input logic [19:0] load_stripe,
    input logic [4:0] load_bank,
    input logic [2047:0] load_data,
    input logic [C-1:0] kv_store,
    input logic [C-1:0][$clog2(ENGINES)-1:0] kv_engine,
    output logic [C-1:0] lookup_ready,
    input logic [C-1:0] router_clear,
    input logic [C-1:0] router_valid,
    input logic [C-1:0] use_router,
    input logic [C-1:0][4:0] router_id,
    input logic [C-1:0][31:0] router_logit,
    output logic [C-1:0][19:0] top_ids,
    output logic [C-1:0][127:0] top_logits,
    output logic [C-1:0][3:0] top_valid,
    input logic [C-1:0] route_valid,
    input logic [C-1:0] route_last,
    output logic [C-1:0] route_ready,
    input logic [C-1:0][6:0] route_stream,
    input logic [C-1:0][19:0] route_ids,
    input logic [C-1:0][127:0] route_prob,
    output logic [C-1:0] group_valid,
    output logic [C-1:0][4:0] expert,
    output logic [C-1:0][8-1:0] group_mask,
    output logic [C-1:0][8*7-1:0] group_stream,
    output logic [C-1:0] expert_last,
    output logic [C-1:0] batch_done,
    input logic [C-1:0] act_write,
    input logic [C-1:0] act_pair,
    input logic [C-1:0][255:0] act_xq_hi,
    input logic [C-1:0][31:0] act_dx_hi,
    input logic [C-1:0] act_bank,
    input logic [C-1:0][6:0] act_stream,
    input logic [C-1:0][7:0] act_block,
    input logic [C-1:0][255:0] act_xq,
    input logic [C-1:0][31:0] act_dx,
    output logic [C-1:0] result_valid,
    input logic [C-1:0] result_ready,
    output logic [C-1:0][4:0] result_layer,
    output logic [C-1:0][24576*32-1:0] result,
    output logic [C-1:0][24576-1:0] overflow,
    output logic [C-1:0] sum_valid,
    output logic [C-1:0][WIDTH*32-1:0] sum_value,
    output logic [C-1:0][18:0] sum_addr,
    output logic [C-1:0] cmd_done,
    output logic [C-1:0] cmd_error,
    output logic [C-1:0][6:0] done_stream,
    output logic [C-1:0][15:0] done_length,
    input logic [C-1:0] lookup_valid,
    input logic [C-1:0][6:0] lookup_stream,
    input logic [C-1:0][4:0] lookup_layer,
    input logic [C-1:0][14:0] lookup_pos,
    output logic [C-1:0] lookup_done,
    output logic [C-1:0] lookup_hit,
    output logic [C-1:0][37:0] kv_byte_offset,
    input logic [C-1:0][8*128*16-1:0] kv_in,
    output logic [C-1:0][8*128*8-1:0] kv_out,
    input logic [C-1:0][ENGINES-1:0] attn_valid,
    output logic [C-1:0][ENGINES-1:0] attn_ready,
    input logic [C-1:0][ENGINES-1:0][6:0] attn_stream,
    input logic [C-1:0][ENGINES-1:0][15:0] context_len,
    input logic [C-1:0][ENGINES-1:0][64*512-1:0] query,
    input logic [C-1:0][ENGINES-1:0][64*32-1:0] sinks,
    input logic [C-1:0][ENGINES-1:0][8-1:0] kv_valid,
    output logic [C-1:0][ENGINES-1:0][8-1:0] kv_ready,
    input logic [C-1:0][ENGINES-1:0][8*512-1:0] keys,
    input logic [C-1:0][ENGINES-1:0][8*512-1:0] values,
    output logic [C-1:0][ENGINES-1:0] context_valid,
    input logic [C-1:0][ENGINES-1:0] context_ready,
    output logic [C-1:0][ENGINES-1:0][6:0] context_stream,
    output logic [C-1:0][ENGINES-1:0][2:0] context_chunk,
    output logic [C-1:0][ENGINES-1:0][64*128-1:0] context_data,
    input logic [C-1:0] rsqrt_in_valid,
    output logic [C-1:0] rsqrt_in_ready,
    input logic [C-1:0][31:0] rsqrt_mean_sq,
    output logic [C-1:0] rsqrt_out_valid,
    output logic [C-1:0][31:0] rsqrt_inv_rms,
    input logic [C-1:0] norm_scale_valid,
    input logic [C-1:0][64*32-1:0] norm_x_flat,
    input logic [C-1:0][64*32-1:0] norm_w_flat,
    output logic [C-1:0] norm_out_valid,
    output logic [C-1:0][64*32-1:0] norm_y_flat,
    input logic [C-1:0] swiglu_in_valid,
    input logic [C-1:0][64*32-1:0] swiglu_gate_flat,
    input logic [C-1:0][64*32-1:0] swiglu_up_flat,
    output logic [C-1:0] swiglu_out_valid,
    output logic [C-1:0][64*32-1:0] swiglu_out_flat,
    input logic [C-1:0] rope_in_valid,
    input logic [C-1:0][64*32-1:0] rope_x0_flat,
    input logic [C-1:0][64*32-1:0] rope_x1_flat,
    input logic [C-1:0][64*16-1:0] rope_phi_flat,
    output logic [C-1:0] rope_out_valid,
    output logic [C-1:0][64*32-1:0] rope_y0_flat,
    output logic [C-1:0][64*32-1:0] rope_y1_flat,
    input logic [C-1:0] res_in_valid,
    output logic [C-1:0] res_in_ready,
    input logic [C-1:0] res_in_last,
    input logic [C-1:0][64*32-1:0] res_a_flat,
    input logic [C-1:0][64*32-1:0] res_b_flat,
    output logic [C-1:0] res_out_valid,
    input logic [C-1:0] res_out_ready,
    output logic [C-1:0] res_out_last,
    output logic [C-1:0][64*32-1:0] res_y_flat
);
    logic [3:0][C-1:0] requests,grants;
    logic [3:0][C*38-1:0] addresses;
    logic [3:0] rsp_valid;
    logic [1024*136-1:0] rsp_data;
    for (genvar s=0;s<4;s++) begin : stack
        logic valid,ready,mismatch,error;
        logic [37:0] addr;
        grid_multicast #(.C(C)) join_req(.clk,.rst_n,.valid(requests[s]),
            .addr(addresses[s]),.ready(grants[s]),.req_valid(valid),
            .req_ready(ready),.req_addr(addr),.mismatch);
        if (ALL_SRAM!=0) begin : resident
            grid_weight_sram #(.STACK(s)) storage(.clk,.rst_n,
                .load(weight_load && load_stack==s),.load_stripe,.load_bank,.load_data,
                .req_valid(valid),.req_ready(ready),.req_addr(addr),
                .rsp_valid(rsp_valid[s]),.rsp_data(rsp_data[s*34816+:34816]),.fault(error));
            assign arvalid[s]='0;
            assign araddr[s]='0;
            assign arlen[s]='0;
            assign arsize[s]='0;
            assign arburst[s]='0;
            assign rready[s]='0;
        end else begin : hbm
            grid_axi_read bridge(.clk,.rst_n,.req_valid(valid),.req_ready(ready),.req_addr(addr),
                .rsp_valid(rsp_valid[s]),.rsp_data(rsp_data[s*34816+:34816]),
                .arvalid(arvalid[s]),.arready(arready[s]),.araddr(araddr[s]),
                .arlen(arlen[s]),.arsize(arsize[s]),.arburst(arburst[s]),
                .rvalid(rvalid[s]),.rlast(rlast[s]),.rready(rready[s]),
                .rdata(rdata[s]),.rresp(rresp[s]),.fault(error));
        end
        assign fault[s]=error || mismatch;
    end
    for (genvar i=0;i<C;i++) begin : cluster
        logic  desc_valid;
        logic  desc_ready;
        logic [37:0] desc_base;
        logic [8:0] desc_blocks;
        logic [4:0] desc_layer;
        logic [3:0] req_valid;
        logic [3:0] req_ready;
        logic [151:0] req_addr;
        logic  run_valid;
        logic  run_dense;
        logic  run_bank;
        logic  run_replay;
        logic  run_release;
        logic  run_scatter;
        logic  run_rewind;
        logic [11:0] run_channel;
        logic [8-1:0] dense_mask;
        logic [8*7-1:0] dense_stream;
        logic  run_ready;
        logic  cmd_valid;
        logic  cmd_ready;
        logic [1:0] cmd_op;
        logic [6:0] cmd_stream;
        grid_commands #(.WIDTH(WIDTH)) commands(.host_valid(host_valid[i]),.host_ready(host_ready[i]),
            .host_data(host_data[i]),.invalid_cmd(invalid_cmd[i]),.*);
        for (genvar s=0;s<4;s++) begin : link
            assign requests[s][i]=req_valid[s];
            assign addresses[s][38*i+:38]=req_addr[s*38+:38];
            assign req_ready[s]=grants[s][i];
        end
        logic [ENGINES-1:0][7:0] feed_valid;
        logic [ENGINES-1:0][4095:0] feed_keys,feed_values;
        logic lookup_stall;
        assign lookup_ready[i]=!lookup_stall;
        if (ALL_SRAM!=0) begin : cache
            logic [4095:0] k,v;
            grid_kv_sram #(.ENGINES(ENGINES),.PAGES(KV_PAGES)) cache_ram(
                .clk,.rst_n,.lookup_valid(lookup_valid[i]),.store(kv_store[i]),
                .engine(kv_engine[i]),.kv_out(kv_out[i]),.lookup_stall,
                .lookup_hit(lookup_hit[i]),.kv_byte_offset(kv_byte_offset[i]),
                .ready(kv_ready[i]),.valid(feed_valid),.keys(k),.values(v));
            assign feed_keys={ENGINES{k}};
            assign feed_values={ENGINES{v}};
        end else begin : external_cache
            assign lookup_stall=0;
            assign feed_valid=kv_valid[i];
            assign feed_keys=keys[i];
            assign feed_values=values[i];
        end
        gpt_oss_grid_top #(.TILES(64),.GROUPS(3),.WIDTH(WIDTH),.PAGES(KV_PAGES)) core(
            .router_clear(router_clear[i]),
            .router_valid(router_valid[i]),
            .use_router(use_router[i]),
            .router_id(router_id[i]),
            .router_logit(router_logit[i]),
            .top_ids(top_ids[i]),
            .top_logits(top_logits[i]),
            .top_valid(top_valid[i]),
            .route_valid(route_valid[i]),
            .route_last(route_last[i]),
            .route_ready(route_ready[i]),
            .route_stream(route_stream[i]),
            .route_ids(route_ids[i]),
            .route_prob(route_prob[i]),
            .group_valid(group_valid[i]),
            .expert(expert[i]),
            .group_mask(group_mask[i]),
            .group_stream(group_stream[i]),
            .expert_last(expert_last[i]),
            .batch_done(batch_done[i]),
            .act_write(act_write[i]),
            .act_pair(act_pair[i]),.act_xq_hi(act_xq_hi[i]),.act_dx_hi(act_dx_hi[i]),
            .act_bank(act_bank[i]),
            .act_stream(act_stream[i]),
            .act_block(act_block[i]),
            .act_xq(act_xq[i]),
            .act_dx(act_dx[i]),
            .result_valid(result_valid[i]),
            .result_ready(result_ready[i]),
            .result_layer(result_layer[i]),
            .result(result[i]),
            .overflow(overflow[i]),
            .sum_valid(sum_valid[i]),
            .sum_value(sum_value[i]),
            .sum_addr(sum_addr[i]),
            .cmd_done(cmd_done[i]),
            .cmd_error(cmd_error[i]),
            .done_stream(done_stream[i]),
            .done_length(done_length[i]),
            .lookup_valid(lookup_valid[i]),
            .lookup_stream(lookup_stream[i]),
            .lookup_layer(lookup_layer[i]),
            .lookup_pos(lookup_pos[i]),
            .lookup_done(lookup_done[i]),
            .lookup_hit(lookup_hit[i]),
            .kv_byte_offset(kv_byte_offset[i]),
            .kv_in(kv_in[i]),
            .kv_out(kv_out[i]),
            .attn_valid(attn_valid[i][0]),
            .attn_ready(attn_ready[i][0]),
            .attn_stream(attn_stream[i][0]),
            .context_len(context_len[i][0]),
            .query(query[i][0]),
            .sinks(sinks[i][0]),
            .kv_valid(feed_valid[0]),
            .kv_ready(kv_ready[i][0]),
            .keys(feed_keys[0]),
            .values(feed_values[0]),
            .context_valid(context_valid[i][0]),
            .context_ready(context_ready[i][0]),
            .context_stream(context_stream[i][0]),
            .context_chunk(context_chunk[i][0]),
            .context_data(context_data[i][0]),
            .rsqrt_in_valid(rsqrt_in_valid[i]),
            .rsqrt_in_ready(rsqrt_in_ready[i]),
            .rsqrt_mean_sq(rsqrt_mean_sq[i]),
            .rsqrt_out_valid(rsqrt_out_valid[i]),
            .rsqrt_inv_rms(rsqrt_inv_rms[i]),
            .norm_scale_valid(norm_scale_valid[i]),
            .norm_x_flat(norm_x_flat[i]),
            .norm_w_flat(norm_w_flat[i]),
            .norm_out_valid(norm_out_valid[i]),
            .norm_y_flat(norm_y_flat[i]),
            .swiglu_in_valid(swiglu_in_valid[i]),
            .swiglu_gate_flat(swiglu_gate_flat[i]),
            .swiglu_up_flat(swiglu_up_flat[i]),
            .swiglu_out_valid(swiglu_out_valid[i]),
            .swiglu_out_flat(swiglu_out_flat[i]),
            .rope_in_valid(rope_in_valid[i]),
            .rope_x0_flat(rope_x0_flat[i]),
            .rope_x1_flat(rope_x1_flat[i]),
            .rope_phi_flat(rope_phi_flat[i]),
            .rope_out_valid(rope_out_valid[i]),
            .rope_y0_flat(rope_y0_flat[i]),
            .rope_y1_flat(rope_y1_flat[i]),
            .res_in_valid(res_in_valid[i]),
            .res_in_ready(res_in_ready[i]),
            .res_in_last(res_in_last[i]),
            .res_a_flat(res_a_flat[i]),
            .res_b_flat(res_b_flat[i]),
            .res_out_valid(res_out_valid[i]),
            .res_out_ready(res_out_ready[i]),
            .res_out_last(res_out_last[i]),
            .res_y_flat(res_y_flat[i]),
            .*);
        for (genvar a=1;a<ENGINES;a++) begin : extra_attention
            gqa_batched_attn engine(.clk,.rst_n,
                .attn_valid(attn_valid[i][a]),
                .attn_ready(attn_ready[i][a]),
                .attn_stream(attn_stream[i][a]),
                .context_len(context_len[i][a]),
                .query(query[i][a]),
                .sinks(sinks[i][a]),
                .kv_valid(feed_valid[a]),
                .kv_ready(kv_ready[i][a]),
                .keys(feed_keys[a]),
                .values(feed_values[a]),
                .context_valid(context_valid[i][a]),
                .context_ready(context_ready[i][a]),
                .context_stream(context_stream[i][a]),
                .context_chunk(context_chunk[i][a]),
                .context_data(context_data[i][a]));
        end
    end
endmodule
`default_nettype wire
