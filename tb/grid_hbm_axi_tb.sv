`timescale 1ns/1ps
`default_nettype none
// Integrated 4-stack HBM DMA + 4x grid_axi_read testbench wrapper.
module grid_hbm_axi_tb #(
    parameter int ROWS = 16,
    parameter int GROUPS = 1,
    parameter int PORTS = 1,
    parameter int DATA_W = 512,
    localparam int W = ROWS * 136 / 4
) (
    input  wire                      clk,
    input  wire                      rst_n,

    // DMA descriptor & weight stream
    input  wire                      desc_valid,
    output wire                      desc_ready,
    input  wire [37:0]               desc_base,
    input  wire [8:0]                desc_blocks,
    input  wire [4:0]                desc_layer,
    output wire                      weight_valid,
    input  wire                      weight_ready,
    input  wire                      replay,
    output wire                      weight_last,
    output wire [4:0]                weight_layer,
    output wire [4*W-1:0]            weights,

    // Internal DMA <-> AXI bridge taps
    output wire [3:0]                req_valid,
    output wire [3:0]                req_ready,
    output wire [151:0]              req_addr,
    output wire [3:0]                rsp_valid,
    output wire [4*PORTS*2048-1:0]   rsp_data,

    // 4-stack AXI4 read-only master ports
    output wire [4*PORTS-1:0]        arvalid,
    input  wire [4*PORTS-1:0]        arready,
    output wire [4*38-1:0]           araddr,
    output wire [4*8-1:0]            arlen,
    output wire [4*3-1:0]            arsize,
    output wire [4*2-1:0]            arburst,
    input  wire [4*PORTS-1:0]        rvalid,
    input  wire [4*PORTS-1:0]        rlast,
    input  wire [4*PORTS*2-1:0]      rresp,
    output wire [4*PORTS-1:0]        rready,
    input  wire [4*PORTS*DATA_W-1:0] rdata,
    output wire [3:0]                fault
);
    wire [4*W-1:0] dma_rsp_data;

    grid_hbm_dma #(
        .ROWS(ROWS),
        .GROUPS(GROUPS)
    ) dma (
        .clk,
        .rst_n,
        .desc_valid,
        .desc_ready,
        .desc_base,
        .desc_blocks,
        .desc_layer,
        .req_valid,
        .req_ready,
        .req_addr,
        .rsp_valid,
        .rsp_data(dma_rsp_data),
        .weight_valid,
        .weight_ready,
        .replay,
        .weight_last,
        .weight_layer,
        .weights
    );

    for (genvar c = 0; c < 4; c++) begin : stack
        wire [PORTS*2048-1:0] stack_rsp_data;
        assign rsp_data[c*PORTS*2048 +: PORTS*2048] = stack_rsp_data;
        assign dma_rsp_data[c*W +: W] = stack_rsp_data[W-1:0];

        grid_axi_read #(
            .PORTS(PORTS),
            .DATA_W(DATA_W)
        ) axi (
            .clk,
            .rst_n,
            .req_valid(req_valid[c]),
            .req_ready(req_ready[c]),
            .req_addr(req_addr[c*38 +: 38]),
            .rsp_valid(rsp_valid[c]),
            .rsp_data(stack_rsp_data),
            .arvalid(arvalid[c*PORTS +: PORTS]),
            .arready(arready[c*PORTS +: PORTS]),
            .araddr(araddr[c*38 +: 38]),
            .arlen(arlen[c*8 +: 8]),
            .arsize(arsize[c*3 +: 3]),
            .arburst(arburst[c*2 +: 2]),
            .rvalid(rvalid[c*PORTS +: PORTS]),
            .rlast(rlast[c*PORTS +: PORTS]),
            .rresp(rresp[c*PORTS*2 +: PORTS*2]),
            .rready(rready[c*PORTS +: PORTS]),
            .rdata(rdata[c*PORTS*DATA_W +: PORTS*DATA_W]),
            .fault(fault[c])
        );
    end
endmodule
`default_nettype wire
