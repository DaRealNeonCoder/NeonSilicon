`timescale 1ns/1ps

// SDR SDRAM controller: one 32-bit word per request, open-row policy.
// Spec: docs/SDRAM.md.  Commands are {CS#, RAS#, CAS#, WE#}; CKE tied high.
//
// Timing is kept in small per-bank countdown timers rather than timestamps:
// the same numbers in fewer bits, and a form proof that closes quickly.
//
// Cycle contract used by tb/test_sdram_ctrl.py: outputs are registered, so a
// command chosen at the edge ending cycle c is presented during cycle c+1 and
// sampled by the chip there.  Read data is captured at the edge ending the
// cycle in which the chip drives it.

module sdram_ctrl #(
    parameter int BANK_W  = 2,
    parameter int ROW_W   = 13,
    parameter int COL_W   = 9,
    parameter int DQ_W    = 16,
    parameter int ADDR_W  = 25,
    parameter int T_RCD   = 2,
    parameter int T_RP    = 2,
    parameter int T_RAS   = 5,
    parameter int T_RC    = 7,
    parameter int T_RRD   = 2,
    parameter int T_WR    = 2,
    parameter int T_MRD   = 2,
    parameter int T_RFC   = 6,
    parameter int CL      = 2,
    parameter int REF_INTERVAL = 780
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Request interface (32-bit word)
    input  logic                    req_valid,
    output logic                    req_ready,
    input  logic                    req_we,
    /* verilator lint_off UNUSEDSIGNAL */
    input  logic [ADDR_W-1:0]       req_addr,   // byte address, [1:0] ignored
    /* verilator lint_on UNUSEDSIGNAL */
    input  logic [31:0]             req_wdata,
    input  logic [3:0]              req_be,

    // Read response
    output logic                    rsp_valid,
    output logic [31:0]             rsp_rdata,

    // SDR SDRAM pins
    output logic [3:0]              sd_cmd,
    output logic [BANK_W-1:0]       sd_ba,
    output logic [ROW_W-1:0]        sd_a,
    output logic [1:0]              sd_dqm,
    output logic [DQ_W-1:0]         sd_dq_out,
    input  logic [DQ_W-1:0]         sd_dq_in,
    output logic                    sd_dq_oe,
    output logic                    sd_cke
);

    localparam int NB     = 1 << BANK_W;
    localparam int COLW_W = COL_W - 1;

    localparam logic [3:0] CMD_NOP = 4'b0111;
    localparam logic [3:0] CMD_ACT = 4'b0011;
    localparam logic [3:0] CMD_RD  = 4'b0101;
    localparam logic [3:0] CMD_WR  = 4'b0100;
    localparam logic [3:0] CMD_PRE = 4'b0010;
    localparam logic [3:0] CMD_REF = 4'b0001;
    localparam logic [3:0] CMD_MRS = 4'b0000;

    typedef enum logic [3:0] {
        ST_INIT, ST_INIT_WAIT,
        ST_IDLE,
        ST_ACT, ST_ACT_WAIT,
        ST_COL0, ST_COL1,
        ST_RD_LO, ST_RD_HI,
        ST_CLOSE, ST_CLOSE_RP,
        ST_REF, ST_REF_RFC
    } state_t;

    state_t state;

    // Countdown timers.  A command is legal only when the relevant timers are
    // zero; setting one at the command's edge blocks the next one for that
    // many cycles.  Widths are generous enough for any sane parameter value.
    logic [3:0]  col_rdy [NB];   // ACT -> RD/WR   (tRCD)
    logic [3:0]  ras_rdy [NB];   // ACT -> PRE     (tRAS)
    logic [4:0]  act_rdy [NB];   // ACT -> ACT     (tRC)
    logic [3:0]  wr_rdy  [NB];   // WR  -> PRE     (tWR)
    logic [3:0]  pre_rdy;        // PRE -> any     (tRP)
    logic [4:0]  ref_rdy;        // REF -> any     (tRFC)
    logic [3:0]  rrd_rdy;        // ACT -> ACT     (tRRD)
    logic [3:0]  mrs_rdy;        // MRS -> any     (tMRD)
    logic [11:0] ref_cnt;        // cycles to the next REF

    logic           open_q [NB];
    logic [ROW_W-1:0] row_q [NB];

    logic           op_valid;
    logic           op_we;
    logic [BANK_W-1:0] op_bank;
    logic [ROW_W-1:0]  op_row;
    logic [COLW_W-1:0] op_colw;
    logic [31:0]    op_wdata;
    logic [3:0]     op_be;
    logic           close_all;

    logic [15:0]    rd_lo;
    logic [3:0]     rd_gap;
    logic           any_open;

    always_comb begin
        any_open = 1'b0;
        for (int b = 0; b < NB; b++) any_open |= open_q[b];
    end

    logic refresh_due;
    assign refresh_due = (ref_cnt == 12'd0);

    // A request accepted this cycle must not be displaced by a refresh that
    // becomes due at the edge; hold req_ready low one cycle early.
    logic refresh_due_next;
    assign refresh_due_next = (ref_cnt <= 12'd1);

    // Clean idle cycle, no refresh owed and none about to be owed.
    assign req_ready = rst_n && (state == ST_IDLE) && !op_valid &&
                       !refresh_due && !refresh_due_next;

    assign sd_cke = 1'b1;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state       <= ST_INIT;
            sd_cmd      <= CMD_NOP;
            sd_ba       <= '0;
            sd_a        <= '0;
            sd_dqm      <= '0;
            sd_dq_out   <= '0;
            sd_dq_oe    <= 1'b0;
            rsp_valid   <= 1'b0;
            rsp_rdata   <= '0;
            op_valid    <= 1'b0;
            op_we       <= 1'b0;
            op_bank     <= '0;
            op_row      <= '0;
            op_colw     <= '0;
            op_wdata    <= '0;
            op_be       <= '0;
            close_all   <= 1'b0;
            rd_lo       <= '0;
            rd_gap      <= '0;
            pre_rdy     <= '0;
            ref_rdy     <= '0;
            rrd_rdy     <= '0;
            mrs_rdy     <= '0;
            ref_cnt     <= 12'(REF_INTERVAL);
            for (int b = 0; b < NB; b++) begin
                open_q[b]  <= 1'b0;
                row_q[b]   <= '0;
                col_rdy[b] <= '0;
                ras_rdy[b] <= '0;
                act_rdy[b] <= '0;
                wr_rdy[b]  <= '0;
            end
        end else begin
            // Default: every nonzero timer ticks down by one.
            for (int b = 0; b < NB; b++) begin
                if (col_rdy[b] != 0) col_rdy[b] <= col_rdy[b] - 4'd1;
                if (ras_rdy[b] != 0) ras_rdy[b] <= ras_rdy[b] - 4'd1;
                if (act_rdy[b] != 0) act_rdy[b] <= act_rdy[b] - 5'd1;
                if (wr_rdy[b]  != 0) wr_rdy[b]  <= wr_rdy[b]  - 4'd1;
            end
            if (pre_rdy != 0) pre_rdy <= pre_rdy - 4'd1;
            if (ref_rdy != 0) ref_rdy <= ref_rdy - 5'd1;
            if (rrd_rdy != 0) rrd_rdy <= rrd_rdy - 4'd1;
            if (mrs_rdy != 0) mrs_rdy <= mrs_rdy - 4'd1;
            if (ref_cnt != 0) ref_cnt <= ref_cnt - 12'd1;

            // Command/data defaults.
            sd_cmd    <= CMD_NOP;
            sd_dqm    <= 2'b00;
            sd_dq_oe  <= 1'b0;
            sd_dq_out <= '0;
            rsp_valid <= 1'b0;

            case (state)
                ST_INIT: begin
                    sd_cmd  <= CMD_MRS;
                    sd_a    <= ROW_W'((CL << 4) | 3'b001);
                    mrs_rdy <= 4'(T_MRD);
                    state   <= ST_INIT_WAIT;
                end

                ST_INIT_WAIT: begin
                    if (mrs_rdy == 0) state <= ST_IDLE;
                end

                ST_IDLE: begin
                    if (op_valid) begin
                        if (open_q[op_bank]) begin
                            if ((row_q[op_bank] == op_row) && (col_rdy[op_bank] == 0)) begin
                                state <= ST_COL0;
                            end else if (row_q[op_bank] != op_row) begin
                                close_all <= 1'b0;
                                state     <= ST_CLOSE;
                            end
                        end else if ((act_rdy[op_bank] == 0) && (rrd_rdy == 0) &&
                                     (ref_rdy == 0)) begin
                            state <= ST_ACT;
                        end
                    end else if (refresh_due) begin
                        close_all <= 1'b1;
                        state     <= ST_CLOSE;
                    end else if (req_valid) begin
                        op_valid <= 1'b1;
                        op_we    <= req_we;
                        op_bank  <= req_addr[11:10];
                        op_row   <= req_addr[24:12];
                        op_colw  <= req_addr[9:2];
                        op_wdata <= req_wdata;
                        op_be    <= req_be;
                    end
                end

                ST_ACT: begin
                    sd_cmd          <= CMD_ACT;
                    sd_ba           <= op_bank;
                    sd_a            <= op_row;
                    open_q[op_bank] <= 1'b1;
                    row_q[op_bank]  <= op_row;
                    col_rdy[op_bank] <= 4'(T_RCD);
                    ras_rdy[op_bank] <= 4'(T_RAS);
                    act_rdy[op_bank] <= 5'(T_RC);
                    rrd_rdy         <= 4'(T_RRD);
                    state           <= ST_ACT_WAIT;
                end

                ST_ACT_WAIT: begin
                    if (col_rdy[op_bank] == 0) state <= ST_COL0;
                end

                ST_COL0: begin
                    sd_ba <= op_bank;
                    sd_a  <= ROW_W'({ {(ROW_W-COL_W){1'b0}}, op_colw, 1'b0 });
                    if (op_we) begin
                        sd_cmd    <= CMD_WR;
                        sd_dq_out <= op_wdata[15:0];
                        sd_dqm    <= {~op_be[1], ~op_be[0]};
                        sd_dq_oe  <= 1'b1;
                        wr_rdy[op_bank] <= 4'(T_WR);
                    end else begin
                        sd_cmd <= CMD_RD;
                    end
                    state <= ST_COL1;
                end

                ST_COL1: begin
                    sd_ba <= op_bank;
                    sd_a  <= ROW_W'({ {(ROW_W-COL_W){1'b0}}, op_colw, 1'b1 });
                    if (op_we) begin
                        sd_cmd    <= CMD_WR;
                        sd_dq_out <= op_wdata[31:16];
                        sd_dqm    <= {~op_be[3], ~op_be[2]};
                        sd_dq_oe  <= 1'b1;
                        wr_rdy[op_bank] <= 4'(T_WR);
                        op_valid  <= 1'b0;
                        state     <= ST_IDLE;
                    end else begin
                        sd_cmd     <= CMD_RD;
                        state      <= ST_RD_LO;
                    end
                end

                // The first beat arrives CL cycles after COL0's command; the
                // second follows one cycle later.  rd_gap counts them off.
                ST_RD_LO: begin
                    if (rd_gap == 0) begin
                        rd_lo <= sd_dq_in;
                        state <= ST_RD_HI;
                    end
                end

                ST_RD_HI: begin
                    if (rd_gap == 0) begin
                        rsp_rdata <= {sd_dq_in, rd_lo};
                        rsp_valid <= 1'b1;
                        op_valid  <= 1'b0;
                        state     <= ST_IDLE;
                    end
                end

                ST_CLOSE: begin
                    logic pre_issued;
                    logic still_open;
                    pre_issued = 1'b0;
                    still_open = 1'b0;
                    for (int b = 0; b < NB; b++) begin
                        if (open_q[b] && (close_all || (b == int'(op_bank)))) begin
                            if (!pre_issued && (ras_rdy[b] == 0) && (wr_rdy[b] == 0)) begin
                                sd_cmd    <= CMD_PRE;
                                sd_ba     <= BANK_W'(b);
                                sd_a      <= '0;
                                open_q[b] <= 1'b0;
                                pre_rdy   <= 4'(T_RP);
                                pre_issued = 1'b1;
                            end else begin
                                still_open = 1'b1;
                            end
                        end
                    end
                    if (!pre_issued && !still_open) state <= ST_CLOSE_RP;
                end

                ST_CLOSE_RP: begin
                    if (pre_rdy == 0) begin
                        state <= close_all ? ST_REF : ST_IDLE;
                    end
                end

                ST_REF: begin
                    if ((pre_rdy == 0) && (ref_rdy == 0)) begin
                        sd_cmd  <= CMD_REF;
                        sd_ba   <= '0;
                        sd_a    <= '0;
                        ref_rdy <= 5'(T_RFC);
                        ref_cnt <= 12'(REF_INTERVAL);
                        state   <= ST_REF_RFC;
                    end
                end

                ST_REF_RFC: begin
                    if (ref_rdy == 0) state <= ST_IDLE;
                end

                default: state <= ST_INIT;
            endcase

            // Read-beat spacing: the second RD is issued one cycle after the
            // first, so its data lands one cycle after the first.  rd_gap is
            // loaded at COL0 and counts down while the data is in flight.
            if (state == ST_COL0 && !op_we) rd_gap <= 4'(CL);         // first beat
            else if (rd_gap != 0)            rd_gap <= rd_gap - 1;
        end
    end

`ifdef FORMAL
    logic f_past_valid;
    initial f_past_valid = 1'b0;

    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;
        if (!f_past_valid) assume (!rst_n);
    end

    // Every command is selected from a state that has already checked the
    // chip's rules, so these current-state invariants are what the pins obey.
    always_ff @(posedge clk) begin
        if (f_past_valid && rst_n) begin
            if (state == ST_ACT) begin
                assert (!open_q[op_bank]);
                assert ((act_rdy[op_bank] == 0) && (rrd_rdy == 0) &&
                        (ref_rdy == 0) && (mrs_rdy == 0));
            end
            if ((state == ST_ACT_WAIT) || (state == ST_COL0) || (state == ST_COL1)) begin
                assert (open_q[op_bank]);
                assert (row_q[op_bank] == op_row);
            end
            if ((state == ST_COL0) || (state == ST_COL1)) begin
                assert (col_rdy[op_bank] == 0);
            end
            if (state == ST_REF) begin
                assert (!any_open);
            end
            if ((state == ST_CLOSE_RP) && close_all) begin
                assert (!any_open);
            end
            // Pin-level corollaries: the command on the wires obeys the chip.
            if (sd_cmd == CMD_ACT) begin
                assert (state == ST_ACT_WAIT);
                assert (col_rdy[sd_ba] == 4'(T_RCD));
                assert (act_rdy[sd_ba] == 5'(T_RC));
            end
            if ((sd_cmd == CMD_RD) || (sd_cmd == CMD_WR)) begin
                assert (open_q[sd_ba]);
                assert (col_rdy[sd_ba] == 0);
                assert (row_q[sd_ba] == op_row);
            end
            if (sd_cmd == CMD_REF) begin
                assert (!any_open);
            end
        end
    end
`endif

endmodule
