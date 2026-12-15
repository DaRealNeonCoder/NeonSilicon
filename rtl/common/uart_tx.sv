// uart_tx: 8N1 UART transmitter parameterized by CLKS_PER_BIT.
//
// Idle high; start bit = 0; 8 data bits LSB-first; stop bit = 1.
// Handshake: tx_data is sampled on posedge clk when tx_valid && tx_ready.

`default_nettype none

module uart_tx #(
    parameter int CLKS_PER_BIT = 16
) (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       tx_valid,
    output logic       tx_ready,
    input  logic [7:0] tx_data,
    output logic       tx
);

    localparam int CNT_W = (CLKS_PER_BIT > 1) ? $clog2(CLKS_PER_BIT) : 1;
    localparam logic [CNT_W-1:0] BIT_LAST = CNT_W'(CLKS_PER_BIT - 1);

    localparam logic [1:0] ST_IDLE  = 2'd0;
    localparam logic [1:0] ST_START = 2'd1;
    localparam logic [1:0] ST_DATA  = 2'd2;
    localparam logic [1:0] ST_STOP  = 2'd3;

    logic [1:0]       state;
    logic [CNT_W-1:0] clk_cnt;
    logic [2:0]       bit_idx;
    logic [7:0]       shift_reg;
    logic             tx_reg;

    assign tx_ready = (state == ST_IDLE);
    assign tx       = tx_reg;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            state     <= ST_IDLE;
            clk_cnt   <= '0;
            bit_idx   <= '0;
            shift_reg <= '0;
            tx_reg    <= 1'b1;
        end else begin
            case (state)
                ST_IDLE: begin
                    tx_reg  <= 1'b1;
                    clk_cnt <= '0;
                    bit_idx <= '0;
                    if (tx_valid) begin
                        shift_reg <= tx_data;
                        tx_reg    <= 1'b0;
                        state     <= ST_START;
                    end
                end

                ST_START: begin
                    tx_reg <= 1'b0;
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        bit_idx <= '0;
                        tx_reg  <= shift_reg[0];
                        state   <= ST_DATA;
                    end else begin
                        clk_cnt <= clk_cnt + CNT_W'(1);
                    end
                end

                ST_DATA: begin
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        if (bit_idx == 3'd7) begin
                            tx_reg <= 1'b1;
                            state  <= ST_STOP;
                        end else begin
                            bit_idx   <= bit_idx + 3'd1;
                            shift_reg <= {1'b0, shift_reg[7:1]};
                            tx_reg    <= shift_reg[1];
                        end
                    end else begin
                        clk_cnt <= clk_cnt + CNT_W'(1);
                    end
                end

                ST_STOP: begin
                    tx_reg <= 1'b1;
                    if (clk_cnt == BIT_LAST) begin
                        clk_cnt <= '0;
                        state   <= ST_IDLE;
                    end else begin
                        clk_cnt <= clk_cnt + CNT_W'(1);
                    end
                end

                default: begin
                    state   <= ST_IDLE;
                    clk_cnt <= '0;
                    bit_idx <= '0;
                    tx_reg  <= 1'b1;
                end
            endcase
        end
    end

endmodule

`default_nettype wire
