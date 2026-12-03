// mxdot_bist: Built-In Self-Test controller for neon_mxdot (SPEC sections 3, 3.1, M5).
//
// Triggered either by opcode OP_BIST (0x10) when the core is in S_OP, or by a rising edge
// on bist_start (uio_in[6]) while the chip is idle. Drives a deterministic pseudo-random
// sequence (CLEAR, 4 BLOCK frames from a 16-bit Galois LFSR, READ) through the full core
// datapath (FSM, rotating activation buffer, both E2M1 shift-add lanes, 17-bit dot
// accumulator, 14-stage FMA, all ROWS accumulators, READ serializer), computes the IEEE
// 802.3 CRC-32 over the 4*ROWS response bytes, and compares against the golden signature.
`default_nettype none

module mxdot_bist #(
    parameter int ROWS = 4
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       start_op,       // 1-cycle trigger from OP_BIST (sends 1-byte response)
    input  logic       start_pin,      // 1-cycle trigger from bist_start pin (no response byte)
    output logic       active,         // BIST owns the core and host output ports
    output logic       bist_pass,      // latched self-test pass flag (uio_out[5])

    // Master byte stream into mxdot_core
    output logic [7:0] core_in_data,
    output logic       core_in_valid,
    input  logic       core_in_ready,

    // Sink for mxdot_core response bytes during BIST
    input  logic [7:0] core_out_data,
    input  logic       core_out_valid,
    output logic       core_out_ready,

    // 1-byte response back to host (only used when started via OP_BIST)
    output logic [7:0] resp_data,
    output logic       resp_valid,
    input  logic       resp_ready
);
    localparam int ROW_W = (ROWS > 1) ? $clog2(ROWS) : 1;
    localparam int N_BLOCKS = 4;

    localparam logic [7:0]  OP_CLEAR = 8'h01;
    localparam logic [7:0]  OP_BLOCK = 8'h02;
    localparam logic [7:0]  OP_READ  = 8'h03;
    localparam logic [15:0] LFSR_SEED = 16'hACE1;

    // Golden IEEE 802.3 CRC-32 signatures of the 4*ROWS READ response bytes,
    // computed independently by model/mxdot_model.py for ROWS = 1..7.
    function automatic logic [31:0] expected_crc(input int r);
        case (r)
            1:       expected_crc = 32'h7300_6D22;
            2:       expected_crc = 32'hA2D0_85CC;
            3:       expected_crc = 32'h2945_BEA1;
            4:       expected_crc = 32'hC9DA_5A58;
            5:       expected_crc = 32'hB139_A846;
            6:       expected_crc = 32'h037C_138D;
            default: expected_crc = 32'h160B_8874;  // ROWS = 7
        endcase
    endfunction

    localparam logic [31:0] EXP_CRC = expected_crc(ROWS);

    // Advance 16-bit maximal-length Galois LFSR (x^16 + x^14 + x^13 + x^11 + 1) by 8 bits.
    function automatic logic [15:0] lfsr_step8(input logic [15:0] s);
        logic [15:0] t;
        int i;
        t = s;
        for (i = 0; i < 8; i = i + 1) begin
            t = t[0] ? ((t >> 1) ^ 16'hB400) : (t >> 1);
        end
        lfsr_step8 = t;
    endfunction

    // IEEE 802.3 reflected CRC-32 update for one byte (matches Python zlib.crc32).
    function automatic logic [31:0] crc32_byte(input logic [31:0] c, input logic [7:0] d);
        logic [31:0] t;
        int i;
        t = c ^ {24'd0, d};
        for (i = 0; i < 8; i = i + 1) begin
            t = t[0] ? ((t >> 1) ^ 32'hEDB8_8320) : (t >> 1);
        end
        crc32_byte = t;
    endfunction

    typedef enum logic [3:0] {
        B_IDLE,
        B_CLEAR,
        B_OP_BLK,
        B_DX,
        B_XQ,
        B_E,
        B_CODE,
        B_OP_READ,
        B_COLLECT,
        B_RESP
    } bstate_t;

    bstate_t          state;
    logic             send_resp;
    logic [15:0]      lfsr;
    logic [31:0]      crc;
    logic [1:0]       blk;
    logic [ROW_W-1:0] row;
    logic [4:0]       cnt;
    logic             pass_q;

    assign active    = (state != B_IDLE);
    assign bist_pass = pass_q;

    // ---------------------------------------------------------------- combinational outputs
    always_comb begin
        core_in_valid  = 1'b0;
        core_in_data   = 8'h00;
        core_out_ready = 1'b0;
        resp_valid     = 1'b0;
        resp_data      = {7'd0, pass_q};

        unique case (state)
            B_CLEAR: begin
                core_in_valid = 1'b1;
                core_in_data  = OP_CLEAR;
            end
            B_OP_BLK: begin
                core_in_valid = 1'b1;
                core_in_data  = OP_BLOCK;
            end
            B_DX: begin
                core_in_valid = 1'b1;
                core_in_data  = (cnt == 5'd3)
                    ? {lfsr[7], 3'b011, lfsr[3:0]}
                    : lfsr[7:0];
            end
            B_XQ: begin
                core_in_valid = 1'b1;
                core_in_data  = lfsr[7:0];
            end
            B_E: begin
                core_in_valid = 1'b1;
                core_in_data  = {3'b100, lfsr[4:0]};
            end
            B_CODE: begin
                core_in_valid = 1'b1;
                core_in_data  = lfsr[7:0];
            end
            B_OP_READ: begin
                core_in_valid = 1'b1;
                core_in_data  = OP_READ;
            end
            B_COLLECT: begin
                core_out_ready = 1'b1;
            end
            B_RESP: begin
                resp_valid = 1'b1;
            end
            default: ;  // B_IDLE
        endcase
    end

    logic [31:0] crc_next;
    assign crc_next = crc32_byte(crc, core_out_data);

    // ---------------------------------------------------------------- BIST FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= B_IDLE;
            send_resp <= 1'b0;
            lfsr      <= LFSR_SEED;
            crc       <= 32'hFFFF_FFFF;
            blk       <= 2'd0;
            row       <= '0;
            cnt       <= 5'd0;
            pass_q    <= 1'b0;
        end else begin
            unique case (state)
                B_IDLE: begin
                    if (start_op || start_pin) begin
                        state     <= B_CLEAR;
                        send_resp <= start_op;
                        lfsr      <= LFSR_SEED;
                        crc       <= 32'hFFFF_FFFF;
                        blk       <= 2'd0;
                        row       <= '0;
                        cnt       <= 5'd0;
                        pass_q    <= 1'b0;
                    end
                end

                B_CLEAR: if (core_in_ready) begin
                    state <= B_OP_BLK;
                end

                B_OP_BLK: if (core_in_ready) begin
                    lfsr  <= lfsr_step8(lfsr);
                    cnt   <= 5'd0;
                    state <= B_DX;
                end

                B_DX: if (core_in_ready) begin
                    lfsr <= lfsr_step8(lfsr);
                    if (cnt == 5'd3) begin
                        cnt   <= 5'd0;
                        state <= B_XQ;
                    end else begin
                        cnt <= cnt + 5'd1;
                    end
                end

                B_XQ: if (core_in_ready) begin
                    lfsr <= lfsr_step8(lfsr);
                    if (cnt == 5'd31) begin
                        cnt   <= 5'd0;
                        row   <= '0;
                        state <= B_E;
                    end else begin
                        cnt <= cnt + 5'd1;
                    end
                end

                B_E: if (core_in_ready) begin
                    lfsr  <= lfsr_step8(lfsr);
                    cnt   <= 5'd0;
                    state <= B_CODE;
                end

                B_CODE: if (core_in_ready) begin
                    if (cnt == 5'd15) begin
                        cnt <= 5'd0;
                        if (row == ROW_W'(ROWS - 1)) begin
                            if (blk == 2'(N_BLOCKS - 1)) begin
                                state <= B_OP_READ;
                            end else begin
                                blk   <= blk + 2'd1;
                                state <= B_OP_BLK;
                            end
                        end else begin
                            lfsr  <= lfsr_step8(lfsr);
                            row   <= row + 1'b1;
                            state <= B_E;
                        end
                    end else begin
                        lfsr <= lfsr_step8(lfsr);
                        cnt  <= cnt + 5'd1;
                    end
                end

                B_OP_READ: if (core_in_ready) begin
                    cnt   <= 5'd0;
                    state <= B_COLLECT;
                end

                B_COLLECT: if (core_out_valid) begin
                    crc <= crc_next;
                    if (cnt == 5'(4 * ROWS - 1)) begin
                        pass_q <= ((~crc_next) == EXP_CRC);
                        state  <= send_resp ? B_RESP : B_IDLE;
                    end else begin
                        cnt <= cnt + 5'd1;
                    end
                end

                B_RESP: if (resp_ready) begin
                    state <= B_IDLE;
                end

                default: state <= B_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
