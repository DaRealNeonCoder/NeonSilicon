`timescale 1ns/1ps
`default_nettype none

// async_fifo: Dual-clock asynchronous FIFO using Gray-coded pointers and
// 2-FF CDC synchronizers across independent write and read clock domains.
//
// Requires DEPTH to be a power of 2 and DEPTH >= 2.

module async_fifo #(
    parameter int DATA_W = 32,
    parameter int DEPTH  = 16
) (
    input  logic              wr_clk,
    input  logic              wr_rst_n,
    input  logic              wr_valid,
    output logic              wr_ready,
    input  logic [DATA_W-1:0] wr_data,

    input  logic              rd_clk,
    input  logic              rd_rst_n,
    output logic              rd_valid,
    input  logic              rd_ready,
    output logic [DATA_W-1:0] rd_data
);

    localparam int ADDR_W = $clog2(DEPTH);
    localparam int PTR_W  = ADDR_W + 1;

    // Storage array
    logic [DATA_W-1:0] mem [0:DEPTH-1];

    // Write-domain pointers and synchronized read pointer
    logic [PTR_W-1:0] wr_ptr_bin;
    logic [PTR_W-1:0] wr_ptr_bin_next;
    logic [PTR_W-1:0] wr_ptr_gray;
    logic [PTR_W-1:0] wr_ptr_gray_next;
    logic [PTR_W-1:0] rd_ptr_gray_sync1;
    logic [PTR_W-1:0] rd_ptr_gray_sync2;

    // Read-domain pointers and synchronized write pointer
    logic [PTR_W-1:0] rd_ptr_bin;
    logic [PTR_W-1:0] rd_ptr_bin_next;
    logic [PTR_W-1:0] rd_ptr_gray;
    logic [PTR_W-1:0] rd_ptr_gray_next;
    logic [PTR_W-1:0] wr_ptr_gray_sync1;
    logic [PTR_W-1:0] wr_ptr_gray_sync2;

    logic [ADDR_W-1:0] wr_addr;
    logic [ADDR_W-1:0] rd_addr;
    logic              wr_fire;
    logic              rd_fire;
    logic              full;
    logic              empty;

    // Write domain
    assign wr_ready         = !full;
    assign wr_fire          = wr_valid & wr_ready;
    assign wr_addr          = wr_ptr_bin[ADDR_W-1:0];
    assign wr_ptr_bin_next  = wr_ptr_bin + {{ADDR_W{1'b0}}, wr_fire};
    assign wr_ptr_gray_next = wr_ptr_bin_next ^ (wr_ptr_bin_next >> 1);

    generate
        if (ADDR_W == 1) begin : gen_full_depth2
            assign full = (wr_ptr_gray == ~rd_ptr_gray_sync2);
        end else begin : gen_full
            assign full = (wr_ptr_gray == {~rd_ptr_gray_sync2[PTR_W-1:PTR_W-2],
                                           rd_ptr_gray_sync2[PTR_W-3:0]});
        end
    endgenerate

    always_ff @(posedge wr_clk or negedge wr_rst_n) begin
        if (!wr_rst_n) begin
            wr_ptr_bin        <= '0;
            wr_ptr_gray       <= '0;
            rd_ptr_gray_sync1 <= '0;
            rd_ptr_gray_sync2 <= '0;
        end else begin
            wr_ptr_bin        <= wr_ptr_bin_next;
            wr_ptr_gray       <= wr_ptr_gray_next;
            rd_ptr_gray_sync1 <= rd_ptr_gray;
            rd_ptr_gray_sync2 <= rd_ptr_gray_sync1;
        end
    end

    always_ff @(posedge wr_clk) begin
        if (wr_fire) begin
            mem[wr_addr] <= wr_data;
        end
    end

    // Read domain
    assign rd_valid         = !empty;
    assign rd_fire          = rd_valid & rd_ready;
    assign rd_addr          = rd_ptr_bin[ADDR_W-1:0];
    assign rd_ptr_bin_next  = rd_ptr_bin + {{ADDR_W{1'b0}}, rd_fire};
    assign rd_ptr_gray_next = rd_ptr_bin_next ^ (rd_ptr_bin_next >> 1);
    assign empty            = (rd_ptr_gray == wr_ptr_gray_sync2);

    always_ff @(posedge rd_clk or negedge rd_rst_n) begin
        if (!rd_rst_n) begin
            rd_ptr_bin        <= '0;
            rd_ptr_gray       <= '0;
            wr_ptr_gray_sync1 <= '0;
            wr_ptr_gray_sync2 <= '0;
        end else begin
            rd_ptr_bin        <= rd_ptr_bin_next;
            rd_ptr_gray       <= rd_ptr_gray_next;
            wr_ptr_gray_sync1 <= wr_ptr_gray;
            wr_ptr_gray_sync2 <= wr_ptr_gray_sync1;
        end
    end

    assign rd_data = mem[rd_addr];

endmodule

`default_nettype wire
