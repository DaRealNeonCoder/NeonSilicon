`timescale 1ns/1ps
`default_nettype none
// One shared, full-width stack with independent reader backpressure.
module grid_dma_sram_tb (
    input wire clk, rst_n, desc_valid,
    input wire [19:0] count,
    input wire [1:0] out_ready,
    input wire load,
    input wire [19:0] load_stripe,
    input wire [4:0] load_bank,
    input wire [2047:0] load_data,
    output wire [1:0] desc_ready, req_valid, grant, out_valid, out_last, done,
    output wire [37:0] req_addr,
    output wire read_valid, read_ready, rsp_valid, mismatch, fault,
    output wire [34815:0] rsp_data, data0, data1
);
    wire launch = desc_valid && (&desc_ready);
    wire [75:0] addresses;
    wire [34815:0] stream [2];
    assign data0 = stream[0];
    assign data1 = stream[1];

    for (genvar i = 0; i < 2; i++) begin : reader
        weight_dma_burst #(.ADDR_W(38), .DATA_W(34816), .MAX_OUTSTANDING(4)) dma (
            .clk, .rst_n, .desc_valid(launch), .desc_ready(desc_ready[i]),
            .desc_base_addr(38'd4352), .desc_num_beats(count), .desc_stride(16'd17408),
            .done(done[i]), .req_valid(req_valid[i]), .req_ready(grant[i]),
            .req_addr(addresses[38*i+:38]), .rsp_valid, .rsp_rdata(rsp_data),
            .out_valid(out_valid[i]), .out_ready(out_ready[i]),
            .out_data(stream[i]), .out_last(out_last[i])
        );
    end

    grid_multicast #(.C(2)) fanout (
        .clk, .rst_n, .valid(req_valid), .addr(addresses), .ready(grant),
        .req_valid(read_valid), .req_ready(read_ready), .req_addr, .mismatch
    );

    grid_weight_sram #(.STACK(1), .STRIPES(8)) weights (
        .clk, .rst_n, .load, .load_stripe, .load_bank, .load_data,
        .req_valid(read_valid), .req_ready(read_ready), .req_addr,
        .rsp_valid, .rsp_data, .fault
    );
endmodule
`default_nettype wire
