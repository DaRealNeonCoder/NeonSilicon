// Small weight slice, two full-attention pages and four destinations.
`default_nettype none
module grid_sram_tb (
    input logic clk,rst_n,
    input logic load,
    input logic [19:0] load_stripe,
    input logic [4:0] load_bank,
    input logic [2047:0] load_data,
    input logic req_valid,
    output logic req_ready,
    input logic [37:0] req_addr,
    output logic rsp_valid,
    output logic [34815:0] rsp_data,
    output logic fault,
    input logic cmd_valid,
    output logic cmd_ready,
    input logic [1:0] cmd_op,
    input logic [6:0] cmd_stream,
    output logic cmd_done,cmd_error,
    output logic [6:0] done_stream,
    output logic [15:0] done_length,
    input logic lookup_valid,store,
    input logic [6:0] lookup_stream,
    input logic [4:0] lookup_layer,
    input logic [14:0] lookup_pos,
    output logic lookup_done,lookup_hit,lookup_stall,
    output logic [37:0] kv_byte_offset,
    input logic [1:0] engine,
    input logic [16383:0] kv_in,
    input logic [3:0][7:0] ready,
    output logic [3:0][7:0] valid,
    output logic [4095:0] keys,values
);
    logic [8191:0] kv_out;
    grid_weight_sram #(.STACK(2),.STRIPES(5)) weights(.*);
    paged_kv_ctrl #(.PAGES(2)) pages_ctrl(.*);
    kv_quant_int8 quant(.*);
    grid_kv_sram #(.ENGINES(4),.PAGES(2)) cache(.*);
endmodule
`default_nettype wire
