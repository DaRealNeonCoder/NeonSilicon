`default_nettype none
module sync_fifo #(
    parameter int DATA_W = 32,
    parameter int DEPTH  = 16
) (
    input  logic                       clk,
    input  logic                       rst_n,
    input  logic                       wr_valid,
    output logic                       wr_ready,
    input  logic [DATA_W-1:0]          wr_data,
    output logic                       rd_valid,
    input  logic                       rd_ready,
    output logic [DATA_W-1:0]          rd_data,
    output logic [$clog2(DEPTH+1)-1:0] count
`ifdef FORMAL
    ,
    input  logic [((DEPTH > 1) ? $clog2(DEPTH) : 1)-1:0] fv_peek_addr1,
    input  logic [((DEPTH > 1) ? $clog2(DEPTH) : 1)-1:0] fv_peek_addr2,
    output logic [((DEPTH > 1) ? $clog2(DEPTH) : 1)-1:0] fv_wr_ptr,
    output logic [((DEPTH > 1) ? $clog2(DEPTH) : 1)-1:0] fv_rd_ptr,
    output logic [DATA_W-1:0]                            fv_peek_data1,
    output logic [DATA_W-1:0]                            fv_peek_data2,
    output logic                                         fv_full,
    output logic                                         fv_empty
`endif
);
    localparam int ADDR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int CNT_W  = $clog2(DEPTH + 1);

    logic [DATA_W-1:0] mem [0:DEPTH-1];
    logic [ADDR_W-1:0] wr_ptr;
    logic [ADDR_W-1:0] rd_ptr;

    logic full;
    logic empty;
    logic wr_fire;
    logic rd_fire;

    assign full     = (count == CNT_W'(DEPTH));
    assign empty    = (count == '0);
    assign wr_ready = !full;
    assign rd_valid = !empty;

    assign wr_fire  = wr_valid && wr_ready;
    assign rd_fire  = rd_valid && rd_ready;
    assign rd_data  = mem[rd_ptr];

`ifdef FORMAL
    assign fv_wr_ptr     = wr_ptr;
    assign fv_rd_ptr     = rd_ptr;
    assign fv_peek_data1 = mem[fv_peek_addr1];
    assign fv_peek_data2 = mem[fv_peek_addr2];
    assign fv_full       = full;
    assign fv_empty      = empty;
`endif

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_ptr <= '0;
            rd_ptr <= '0;
            count  <= '0;
        end else begin
            if (wr_fire) begin
                mem[wr_ptr] <= wr_data;
                wr_ptr <= (wr_ptr == ADDR_W'(DEPTH - 1)) ? '0 : (wr_ptr + ADDR_W'(1));
            end

            if (rd_fire) begin
                rd_ptr <= (rd_ptr == ADDR_W'(DEPTH - 1)) ? '0 : (rd_ptr + ADDR_W'(1));
            end

            case ({wr_fire, rd_fire})
                2'b10:   count <= count + CNT_W'(1);
                2'b01:   count <= count - CNT_W'(1);
                default: count <= count;
            endcase
        end
    end
endmodule
`default_nettype wire
