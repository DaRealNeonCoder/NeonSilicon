`timescale 1ns/1ps

// Testbench top-level connecting weight_dma to sdram_ctrl.
module weight_dma_top #(
    parameter int ADDR_W   = 25,
    parameter int DATA_W   = 32,
    parameter int COUNT_W  = 16,
    parameter int STRIDE_W = 16
) (
    input  logic                clk,
    input  logic                rst_n,

    // Descriptor interface
    input  logic                desc_valid,
    output logic                desc_ready,
    input  logic [ADDR_W-1:0]   desc_base_addr,
    input  logic [COUNT_W-1:0]  desc_num_words,
    input  logic [STRIDE_W-1:0] desc_stride,
    output logic                done,

    // Output weight stream
    output logic                out_valid,
    input  logic                out_ready,
    output logic [DATA_W-1:0]   out_data,
    output logic                out_last,

    // SDR SDRAM pins
    output logic [3:0]          sd_cmd,
    output logic [1:0]          sd_ba,
    output logic [12:0]         sd_a,
    output logic [1:0]          sd_dqm,
    output logic [15:0]         sd_dq_out,
    input  logic [15:0]         sd_dq_in,
    output logic                sd_dq_oe,
    output logic                sd_cke
);

    logic                req_valid;
    logic                req_ready;
    logic                req_we;
    logic [ADDR_W-1:0]   req_addr;
    logic [DATA_W-1:0]   req_wdata;
    logic [3:0]          req_be;
    logic                rsp_valid;
    logic [DATA_W-1:0]   rsp_rdata;

    weight_dma
`ifndef WEIGHT_DMA_GLS
    #(
        .ADDR_W   (ADDR_W),
        .DATA_W   (DATA_W),
        .COUNT_W  (COUNT_W),
        .STRIDE_W (STRIDE_W)
    )
`endif
    u_dma (
        .clk            (clk),
        .rst_n          (rst_n),
        .desc_valid     (desc_valid),
        .desc_ready     (desc_ready),
        .desc_base_addr (desc_base_addr),
        .desc_num_words (desc_num_words),
        .desc_stride    (desc_stride),
        .done           (done),
        .req_valid      (req_valid),
        .req_ready      (req_ready),
        .req_we         (req_we),
        .req_addr       (req_addr),
        .req_wdata      (req_wdata),
        .req_be         (req_be),
        .rsp_valid      (rsp_valid),
        .rsp_rdata      (rsp_rdata),
        .out_valid      (out_valid),
        .out_ready      (out_ready),
        .out_data       (out_data),
        .out_last       (out_last)
    );

    sdram_ctrl #(
        .ADDR_W (ADDR_W)
    ) u_sdram (
        .clk       (clk),
        .rst_n     (rst_n),
        .req_valid (req_valid),
        .req_ready (req_ready),
        .req_we    (req_we),
        .req_addr  (req_addr),
        .req_wdata (req_wdata),
        .req_be    (req_be),
        .rsp_valid (rsp_valid),
        .rsp_rdata (rsp_rdata),
        .sd_cmd    (sd_cmd),
        .sd_ba     (sd_ba),
        .sd_a      (sd_a),
        .sd_dqm    (sd_dqm),
        .sd_dq_out (sd_dq_out),
        .sd_dq_in  (sd_dq_in),
        .sd_dq_oe  (sd_dq_oe),
        .sd_cke    (sd_cke)
    );

endmodule
