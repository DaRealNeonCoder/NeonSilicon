// uart_rx: 8N1 UART receiver parameterized by CLKS_PER_BIT.
//
// Features a 2-FF input synchronizer, mid-bit start validation (glitch
// rejection), mid-bit LSB-first data sampling, and stop-bit framing check.
// On a valid stop bit, rx_valid pulses for 1 clock with rx_data updated and
// frame_err = 0. On a stop-bit framing error (rx == 0), frame_err pulses for
// 1 clock with rx_valid = 0 and the receiver waits for rx to return idle high.

`default_nettype none

module uart_rx #(
    parameter int CLKS_PER_BIT = 16
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       rx,
    output logic       rx_valid,
    output logic [7:0] rx_data,
    output logic       frame_err
);

    localparam int CNT_W = (CLKS_PER_BIT > 1) ? $clog2(CLKS_PER_BIT) : 1;
    localparam logic [CNT_W-1:0] BIT_LAST = CNT_W'(CLKS_PER_BIT - 1);
    localparam logic [CNT_W-1:0] HALF_CNT = CNT_W'((CLKS_PER_BIT >= 2) ? (CLKS_PER_BIT / 2 - 1) : 0);

    localparam logic [2:0] ST_IDLE      = 3'd0;
    localparam logic [2:0] ST_START     = 3'd1;
    localparam logic [2:0] ST_DATA      = 3'd2;
    localparam logic [2:0] ST_STOP      = 3'd3;
    localparam logic [2:0] ST_WAIT_IDLE = 3'd4;

    logic             rx_sync1;
    logic             rx_sync2;
    logic [2:0]       state;
    logic [CNT_W-1:0] clk_cnt;
    logic [2:0]       bit_idx;
    logic [7:0]       shift_reg;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rx_sync1  <= 1'b1;
            rx_sync2  <= 1'b1;
            state     <= ST_IDLE;
            clk_cnt   <= '0;
            bit_idx   <= '0;
            shift_reg <= '0;
            rx_valid  <= 1'b0;
            rx_data   <= '0;
            frame_err <= 1'b0;
        end else begin
            rx_sync1  <= rx;
            rx_sync2  <= rx_sync1;
            rx_valid  <= 1'b0;
            frame_err <= 1'b0;

            case (state)
                ST_IDLE: begin
                    clk_cnt <= '0;
                    bit_idx <= '0;
                    if (!rx_sync2) begin
                        state <= ST_START;
                    end
                end

                ST_START: begin
                    if (clk_cnt == HALF_CNT) begin
                        clk_cnt <= '0;
                        if (!rx_sync2) begin
                            bit_idx <= '0;
                            state   <= ST_DATA;
                        end else begin
                            state <= ST_IDLE;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + CNT_W'(1);
                    end
                end

                ST_DATA: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt   <= '0;
                        shift_reg <= {rx_sync2, shift_reg[7:1]};
                        if (bit_idx == 3'd7) begin
                            state <= ST_STOP;
                        end else begin
                            bit_idx <= bit_idx + 3'd1;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + CNT_W'(1);
                    end
                end

                ST_STOP: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        if (rx_sync2) begin
                            rx_data   <= shift_reg;
                            rx_valid  <= 1'b1;
                            frame_err <= 1'b0;
                            state     <= ST_IDLE;
                        end else begin
                            rx_valid  <= 1'b0;
                            frame_err <= 1'b1;
                            state     <= ST_WAIT_IDLE;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + CNT_W'(1);
                    end
                end

                ST_WAIT_IDLE: begin
                    if (rx_sync2) begin
                        state <= ST_IDLE;
                    end
                end

                default: begin
                    state   <= ST_IDLE;
                    clk_cnt <= '0;
                    bit_idx <= '0;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
