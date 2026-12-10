`timescale 1ns/1ps

// Weight-Streaming DMA: streams 32-bit words from sdram_ctrl to compute array.
// Accepts a descriptor (base_addr, num_words, stride) with valid/ready handshake,
// issues sequential/strided read requests to sdram_ctrl (single outstanding
// request), and outputs a 32-bit valid/ready stream with last and done status.

module weight_dma #(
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
    input  logic [STRIDE_W-1:0] desc_stride,    // byte stride per word (e.g. 4 = sequential)

    // Status
    output logic                done,           // 1-cycle pulse when descriptor completes

    // sdram_ctrl request interface (read-only)
    output logic                req_valid,
    input  logic                req_ready,
    output logic                req_we,
    output logic [ADDR_W-1:0]   req_addr,
    output logic [DATA_W-1:0]   req_wdata,
    output logic [3:0]          req_be,

    // sdram_ctrl read response interface
    input  logic                rsp_valid,
    input  logic [DATA_W-1:0]   rsp_rdata,

    // Output weight stream
    output logic                out_valid,
    input  logic                out_ready,
    output logic [DATA_W-1:0]   out_data,
    output logic                out_last
);

    typedef enum logic [1:0] {
        ST_IDLE,
        ST_REQ,
        ST_WAIT_RSP,
        ST_DRAIN
    } state_t;

    state_t state;

    logic [ADDR_W-1:0]   cur_addr;
    logic [COUNT_W-1:0]  rem_words;
    logic [STRIDE_W-1:0] stride_q;

    assign desc_ready = rst_n && (state == ST_IDLE);

    assign req_valid = rst_n && (state == ST_REQ) && !out_valid;
    assign req_we    = 1'b0;
    assign req_addr  = cur_addr;
    assign req_wdata = '0;
    assign req_be    = 4'hF;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state     <= ST_IDLE;
            cur_addr  <= '0;
            rem_words <= '0;
            stride_q  <= '0;
            out_valid <= 1'b0;
            out_data  <= '0;
            out_last  <= 1'b0;
            done      <= 1'b0;
        end else begin
            done <= 1'b0;

            // Drain output register on handshake
            if (out_valid && out_ready) begin
                out_valid <= 1'b0;
                out_last  <= 1'b0;
            end

            case (state)
                ST_IDLE: begin
                    if (desc_valid && desc_ready) begin
                        if (desc_num_words == '0) begin
                            done <= 1'b1;
                        end else begin
                            cur_addr  <= desc_base_addr;
                            rem_words <= desc_num_words;
                            stride_q  <= desc_stride;
                            state     <= ST_REQ;
                        end
                    end
                end

                ST_REQ: begin
                    if (req_valid && req_ready) begin
                        cur_addr  <= cur_addr + {{(ADDR_W-STRIDE_W){1'b0}}, stride_q};
                        rem_words <= rem_words - {{(COUNT_W-1){1'b0}}, 1'b1};
                        state     <= ST_WAIT_RSP;
                    end
                end

                ST_WAIT_RSP: begin
                    if (rsp_valid) begin
                        out_valid <= 1'b1;
                        out_data  <= rsp_rdata;
                        out_last  <= (rem_words == '0);
                        if (rem_words == '0) begin
                            state <= ST_DRAIN;
                        end else begin
                            state <= ST_REQ;
                        end
                    end
                end

                ST_DRAIN: begin
                    if (out_valid && out_ready) begin
                        done  <= 1'b1;
                        state <= ST_IDLE;
                    end
                end

                default: state <= ST_IDLE;
            endcase
        end
    end

`ifdef FORMAL
    reg f_past_valid = 1'b0;
    always @(posedge clk) f_past_valid <= 1'b1;

    always @(posedge clk) begin
        if (!f_past_valid) begin
            assume(!rst_n);
        end
    end

    // Track formal model of expected words
    reg [COUNT_W-1:0] f_issued;
    reg [COUNT_W-1:0] f_received;
    reg [COUNT_W-1:0] f_emitted;
    reg [COUNT_W-1:0] f_total;
    reg               f_active;

    always @(posedge clk) begin
        if (!rst_n) begin
            f_issued   <= '0;
            f_received <= '0;
            f_emitted  <= '0;
            f_total    <= '0;
            f_active   <= 1'b0;
        end else begin
            if (desc_valid && desc_ready && desc_num_words != '0) begin
                f_issued   <= '0;
                f_received <= '0;
                f_emitted  <= '0;
                f_total    <= desc_num_words;
                f_active   <= 1'b1;
            end
            if (req_valid && req_ready) begin
                f_issued <= f_issued + 1'b1;
            end
            if (rsp_valid) begin
                f_received <= f_received + 1'b1;
            end
            if (out_valid && out_ready) begin
                f_emitted <= f_emitted + 1'b1;
                if (out_last) begin
                    f_active <= 1'b0;
                end
            end
        end
    end

    // Environment assumptions for sdram_ctrl contract:
    // 1. rsp_valid only occurs when a request is in flight (f_issued > f_received)
    always @(posedge clk) begin
        if (rst_n) begin
            assume(!rsp_valid || (f_issued > f_received));
        end
    end

    // Safety assertions
    always @(posedge clk) begin
        if (f_past_valid && rst_n) begin
            // No protocol violations: req_valid and out_valid stability under backpressure
            if ($past(rst_n) && $past(req_valid) && !$past(req_ready)) begin
                assert(req_valid);
                assert(req_addr == $past(req_addr));
            end
            if ($past(rst_n) && $past(out_valid) && !$past(out_ready)) begin
                assert(out_valid);
                assert(out_data == $past(out_data));
                assert(out_last == $past(out_last));
            end

            // No dropped or duplicated words:
            // Issued requests never exceed total, received never exceed issued, emitted never exceed received
            if (f_active) begin
                assert(f_issued <= f_total);
                assert(f_received <= f_issued);
                assert(f_emitted <= f_received);
            end

            // Inductive state invariants
            if (state == ST_IDLE) begin
                assert(!f_active);
                assert(!out_valid);
                assert(f_emitted == f_total);
            end
            if (f_active) begin
                assert(f_total != '0);
                assert(rem_words == f_total - f_issued);
            end
            if (state == ST_REQ) begin
                assert(f_active);
                assert(rem_words != '0);
                assert(f_issued == f_received);
                assert(f_received == f_emitted + {{(COUNT_W-1){1'b0}}, out_valid});
            end
            if (state == ST_WAIT_RSP) begin
                assert(f_active);
                assert(f_issued == f_received + 1'b1);
                assert(f_received == f_emitted + {{(COUNT_W-1){1'b0}}, out_valid});
            end
            if (state == ST_DRAIN) begin
                assert(f_active);
                assert(f_issued == f_total);
                assert(f_received == f_total);
                assert(out_valid);
                assert(out_last);
                assert(f_emitted + 1'b1 == f_total);
            end

            // out_last only on the final word
            if (out_valid) begin
                assert(out_last == (f_emitted + 1'b1 == f_total));
            end

            // done only after all words emitted (or 0-word descriptor)
            if (done) begin
                assert(f_emitted == f_total);
            end
        end
    end
`endif

endmodule
