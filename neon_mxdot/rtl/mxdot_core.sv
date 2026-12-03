// mxdot_core: frame FSM, dx register, accumulators, response serializer (SPEC sections 3, 4).
//
// Byte streams in and out with valid/ready. A byte moves on a rising edge with valid && ready.
// in_ready and out_valid depend only on registered state (never combinationally on the other
// side's valid / ready). The FMA takes a row's dot on the same edge as the row's 16th code byte;
// if the FMA is busy that byte waits (in_ready low), so no hand-off register is needed (H3).
`default_nettype none

module mxdot_core #(
    parameter int ROWS = 4
) (
    input  logic            clk,
    input  logic            rst_n,      // synchronized: async assert, sync deassert
    input  logic [7:0]      in_data,
    input  logic            in_valid,
    output logic            in_ready,
    output logic [7:0]      out_data,
    output logic            out_valid,
    input  logic            out_ready,
    output logic [ROWS-1:0] ovf_flags,
    output logic            busy,
    output logic            at_op
);
    localparam int ROW_W = (ROWS > 1) ? $clog2(ROWS) : 1;

    localparam logic [7:0] OP_NOP    = 8'h00;
    localparam logic [7:0] OP_CLEAR  = 8'h01;
    localparam logic [7:0] OP_BLOCK  = 8'h02;
    localparam logic [7:0] OP_READ   = 8'h03;
    localparam logic [7:0] OP_STATUS = 8'h04;
    localparam logic [7:0] OP_ID     = 8'h05;
    localparam logic [31:0] QNAN     = 32'h7FC0_0000;

    typedef enum logic [2:0] {S_OP, S_DX, S_XQ, S_E, S_CODE, S_CLEAR, S_WAIT, S_SEND} state_t;
    typedef enum logic [1:0] {R_READ, R_STATUS, R_ID} resp_t;

    state_t           state;
    resp_t            resp;
    logic [4:0]       cnt;          // byte index inside DX (0..3), XQ (0..31), CODE (0..15)
    logic [ROW_W-1:0] row_c;        // row being received
    logic [4:0]       idx;          // response byte index
    logic [4:0]       last;         // index of the last response byte
    logic [31:0]      dx;
    logic [7:0]       e_reg;
    logic             err;

    logic [31:0]      acc [ROWS];
    logic [ROWS-1:0]  ovf;

    // ---------------------------------------------------------------- datapath instances
    logic               fma_in_ready, fma_busy, fma_wr_en, fma_wr_ovf;
    logic        [31:0] fma_wr_acc;
    logic [ROW_W-1:0]   fma_row;
    logic signed [16:0] dot_next;

    logic fire;
    assign fire = in_valid && in_ready;

    mxdot_dotpath u_dot (
        .clk     (clk),
        .load    (fire && state == S_XQ),
        .code_en (fire && state == S_CODE),
        .first   (cnt == 5'd0),
        .byte_in (in_data),
        .dot_next(dot_next)
    );

    mxdot_fma #(.ROW_W(ROW_W)) u_fma (
        .clk     (clk),
        .rst_n   (rst_n),
        .in_valid(in_valid && state == S_CODE && cnt == 5'd15),
        .in_ready(fma_in_ready),
        .in_dot  (dot_next),
        .in_e    (e_reg),
        .in_dx   (dx),
        .in_row  (row_c),
        .row     (fma_row),
        .acc_in  (acc[fma_row]),
        .ovf_in  (ovf[fma_row]),
        .wr_en   (fma_wr_en),
        .wr_acc  (fma_wr_acc),
        .wr_ovf  (fma_wr_ovf),
        .busy    (fma_busy)
    );

    // ---------------------------------------------------------------- handshake outputs
    always_comb begin
        unique case (state)
            S_OP, S_DX, S_XQ, S_E: in_ready = 1'b1;
            S_CODE:                in_ready = (cnt == 5'd15) ? fma_in_ready : 1'b1;
            default:               in_ready = 1'b0;   // S_CLEAR, S_WAIT, S_SEND
        endcase
    end

    assign out_valid = (state == S_SEND);
    assign ovf_flags = ovf;
    assign busy      = fma_busy || (state != S_OP);
    assign at_op     = (state == S_OP);

    // ---------------------------------------------------------------- response byte
    logic [31:0]      word;
    logic [7:0]       status_byte;
    logic [ROW_W-1:0] ridx;           // row of the READ byte (idx / 4); only used for R_READ
    always_comb begin
        ridx = idx[ROW_W+1:2];
        word = ovf[ridx] ? QNAN : acc[ridx];
        status_byte = 8'(ovf);
        status_byte[7] = err;
        unique case (resp)
            R_READ:   out_data = word[8 * idx[1:0] +: 8];
            R_STATUS: out_data = status_byte;
            default:  unique case (idx[2:0])
                          3'd0:    out_data = 8'h4D;          // 'M'
                          3'd1:    out_data = 8'h58;          // 'X'
                          3'd2:    out_data = 8'h44;          // 'D'
                          3'd3:    out_data = 8'h31;          // '1'
                          default: out_data = 8'(ROWS);
                      endcase
        endcase
    end

    // ---------------------------------------------------------------- frame FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_OP;
            resp  <= R_READ;
            cnt   <= '0;
            row_c <= '0;
            idx   <= '0;
            last  <= '0;
            err   <= 1'b0;
        end else begin
            unique case (state)
                S_OP: if (fire) begin
                    unique case (in_data)
                        OP_NOP:    ;
                        OP_CLEAR:  state <= S_CLEAR;
                        OP_BLOCK:  begin state <= S_DX; cnt <= '0; end
                        OP_READ:   begin state <= S_WAIT; resp <= R_READ;   last <= 5'(4 * ROWS - 1); end
                        OP_STATUS: begin state <= S_WAIT; resp <= R_STATUS; last <= 5'd0; end
                        OP_ID:     begin state <= S_SEND; resp <= R_ID;     last <= 5'd4; idx <= '0; end
                        default:   err <= 1'b1;
                    endcase
                end

                S_DX: if (fire) begin
                    cnt <= cnt + 5'd1;
                    if (cnt == 5'd3) begin state <= S_XQ; cnt <= '0; end
                end

                S_XQ: if (fire) begin
                    cnt <= cnt + 5'd1;
                    if (cnt == 5'd31) begin state <= S_E; cnt <= '0; row_c <= '0; end
                end

                S_E: if (fire) begin
                    state <= S_CODE;
                    cnt   <= '0;
                end

                S_CODE: if (fire) begin
                    cnt <= cnt + 5'd1;
                    if (cnt == 5'd15) begin
                        cnt <= '0;
                        if (row_c == ROW_W'(ROWS - 1)) state <= S_OP;
                        else begin state <= S_E; row_c <= row_c + 1'b1; end
                    end
                end

                S_CLEAR: if (!fma_busy) state <= S_OP;

                S_WAIT: if (!fma_busy) begin state <= S_SEND; idx <= '0; end

                S_SEND: if (out_ready) begin
                    idx <= idx + 5'd1;
                    if (idx == last) begin
                        state <= S_OP;
                        if (resp == R_STATUS) err <= 1'b0;
                    end
                end

                default: state <= S_OP;
            endcase
        end
    end

    // dx and E: datapath registers, written before use in every legal frame
    always_ff @(posedge clk) begin
        if (fire && state == S_DX) dx <= {in_data, dx[31:8]};   // little endian
        if (fire && state == S_E)  e_reg <= in_data;
    end

    // accumulators: reset and CLEAR give +0; the FMA writes back; CLEAR never overlaps a
    // write because it waits for !fma_busy and busy covers the write-back cycle.
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int r = 0; r < ROWS; r++) acc[r] <= 32'd0;
            ovf <= '0;
        end else if (state == S_CLEAR && !fma_busy) begin
            for (int r = 0; r < ROWS; r++) acc[r] <= 32'd0;
            ovf <= '0;
        end else if (fma_wr_en) begin
            acc[fma_row]  <= fma_wr_acc;
            ovf[fma_row]  <= fma_wr_ovf;
        end
    end

`ifdef FORMAL
    // ---------------------------------------------------------------- properties (V4)
    // Open-source Yosys reads immediate assertions with $past / $stable, not SVA sequences,
    // so the handshake rules of SPEC section 3 are written in that style.
    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;

    always_comb if (!f_past_valid) assume (!rst_n);

    // the host keeps its side of the handshake
    always_ff @(posedge clk) if (f_past_valid && $past(rst_n) && rst_n) begin
        if ($past(in_valid && !in_ready)) assume (in_valid && in_data == $past(in_data));
    end

    always_ff @(posedge clk) if (f_past_valid && $past(rst_n) && rst_n) begin
        // out: valid and data held until taken
        if ($past(out_valid && !out_ready)) begin
            assert (out_valid);
            assert (out_data == $past(out_data));
        end
    end

    always_comb if (rst_n) begin
        // no input taken and no CLEAR while an answer is pending or sending
        if (state == S_CLEAR || state == S_WAIT || state == S_SEND) assert (!in_ready);
        assert (out_valid == (state == S_SEND));
        // counters stay in range
        if (state == S_DX)   assert (cnt <= 5'd3);
        if (state == S_CODE || state == S_E) assert (cnt <= 5'd15);
        assert (row_c <= ROW_W'(ROWS - 1));
        if (state == S_SEND) assert (idx <= last);
        if (state == S_SEND && resp == R_READ) assert (last == 5'(4 * ROWS - 1));
        // FMA write-back never collides with CLEAR (H4) and READ / STATUS send only when idle (H2)
        assert (!(state == S_CLEAR && !fma_busy && fma_wr_en));
        if (state == S_SEND && resp != R_ID) assert (!fma_busy);
        // the FMA only ever works on a row that exists
        assert (fma_row <= ROW_W'(ROWS - 1));
    end

    // bounded liveness: an FMA job takes 14 cycles plus the write-back (proved in mxdot_fma),
    // and the next job needs 17 more input bytes, so CLEAR / READ / STATUS wait at most 16 cycles
    logic [4:0] f_wait_run;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) f_wait_run <= '0;
        else        f_wait_run <= (state == S_CLEAR || state == S_WAIT) ? f_wait_run + 5'd1 : '0;
    end
    always_comb if (rst_n) assert (f_wait_run <= 5'd16);
`endif
endmodule

`default_nettype wire
