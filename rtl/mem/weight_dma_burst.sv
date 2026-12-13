`timescale 1ns/1ps
`default_nettype none

// weight_dma_burst: Pipelined multi-outstanding wide-bus Weight-Streaming DMA.
//
// Eliminates the DRAM CAS-latency bubbles of single-outstanding weight_dma.sv by
// issuing up to MAX_OUTSTANDING back-to-back read requests into a credit-tracked
// response FIFO (sustaining ~100% bus utilization even under 10-40 cycle memory
// read latency and arbitrary downstream backpressure).
//
// Default DATA_W = 256 bits (32 bytes/beat = 2 MXFP4 weight blocks per beat).

module weight_dma_burst #(
    parameter int ADDR_W          = 36,
    parameter int DATA_W          = 256,
    parameter int COUNT_W         = 20,
    parameter int STRIDE_W        = 16,
    parameter int MAX_OUTSTANDING = 16,
    parameter int PTR_W           = $clog2(MAX_OUTSTANDING)
) (
    input  logic                clk,
    input  logic                rst_n,

    // Descriptor interface
    input  logic                desc_valid,
    output logic                desc_ready,
    input  logic [ADDR_W-1:0]   desc_base_addr,
    input  logic [COUNT_W-1:0]  desc_num_beats,
    input  logic [STRIDE_W-1:0] desc_stride,

    // Completion pulse (1 cycle when final beat is consumed downstream)
    output logic                done,

    // Pipelined memory read request channel
    output logic                req_valid,
    input  logic                req_ready,
    output logic [ADDR_W-1:0]   req_addr,

    // Pipelined in-order memory read response channel
    input  logic                rsp_valid,
    input  logic [DATA_W-1:0]   rsp_rdata,

    // Wide output weight stream
    output logic                out_valid,
    input  logic                out_ready,
    output logic [DATA_W-1:0]   out_data,
    output logic                out_last
);
    // Credit counter tracks (in-flight requests + buffered FIFO entries) <= MAX_OUTSTANDING
    // so every issued request is guaranteed space in the response FIFO without dropping data.
    logic                  active;
    logic [ADDR_W-1:0]     cur_addr;
    logic [COUNT_W-1:0]    rem_reqs;
    logic [COUNT_W-1:0]    rem_rsps;
    logic [STRIDE_W-1:0]   stride_q;
    logic [PTR_W:0]        credits_used;

    // Circular response FIFO (depth = MAX_OUTSTANDING)
    logic [DATA_W-1:0]     fifo_data [MAX_OUTSTANDING];
    logic [MAX_OUTSTANDING-1:0] fifo_last;
    logic [PTR_W-1:0]      wr_ptr, rd_ptr;
    logic [PTR_W:0]        fifo_count;

    wire credit_avail = (credits_used < (PTR_W+1)'(MAX_OUTSTANDING));
    wire req_fire     = req_valid && req_ready;
    wire out_fire     = out_valid && out_ready;

    assign desc_ready = rst_n && !active && (fifo_count == '0);
    assign req_valid  = rst_n && active && (rem_reqs != '0) && credit_avail;
    assign req_addr   = cur_addr;

    assign out_valid  = (fifo_count != '0);
    assign out_data   = fifo_data[rd_ptr];
    assign out_last   = fifo_last[rd_ptr];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active       <= 1'b0;
            cur_addr     <= '0;
            rem_reqs     <= '0;
            rem_rsps     <= '0;
            stride_q     <= '0;
            credits_used <= '0;
            wr_ptr       <= '0;
            rd_ptr       <= '0;
            fifo_count   <= '0;
            fifo_last    <= '0;
            done         <= 1'b0;
        end else begin
            done <= 1'b0;

            // Accept descriptor
            if (desc_valid && desc_ready) begin
                if (desc_num_beats == '0) begin
                    done <= 1'b1;
                end else begin
                    active   <= 1'b1;
                    cur_addr <= desc_base_addr;
                    rem_reqs <= desc_num_beats;
                    rem_rsps <= desc_num_beats;
                    stride_q <= desc_stride;
                end
            end

            // Issue pipelined read requests
            if (req_fire) begin
                cur_addr <= cur_addr + {{(ADDR_W-STRIDE_W){1'b0}}, stride_q};
                rem_reqs <= rem_reqs - COUNT_W'(1);
            end

            // Receive in-order read responses into FIFO
            if (rsp_valid) begin
                fifo_data[wr_ptr] <= rsp_rdata;
                fifo_last[wr_ptr] <= (rem_rsps == COUNT_W'(1));
                wr_ptr            <= wr_ptr + PTR_W'(1);
                rem_rsps          <= rem_rsps - COUNT_W'(1);
            end

            // Pop FIFO on downstream handshake
            if (out_fire) begin
                rd_ptr <= rd_ptr + PTR_W'(1);
                if (out_last) begin
                    active <= 1'b0;
                    done   <= 1'b1;
                end
            end

            // Update FIFO occupancy and credits
            case ({rsp_valid, out_fire})
                2'b10: fifo_count <= fifo_count + (PTR_W+1)'(1);
                2'b01: fifo_count <= fifo_count - (PTR_W+1)'(1);
                default: ;
            endcase

            case ({req_fire, out_fire})
                2'b10: credits_used <= credits_used + (PTR_W+1)'(1);
                2'b01: credits_used <= credits_used - (PTR_W+1)'(1);
                default: ;
            endcase
        end
    end

`ifdef FORMAL
    `include "weight_dma_burst_fv.sv"
`endif
endmodule
`default_nettype wire
