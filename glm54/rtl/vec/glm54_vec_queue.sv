// Reserve a slot at issue. Arithmetic continues even when the sink stalls.
// The three ring cursors identify issue, completion and retirement.
module glm54_vec_queue (
    input logic clk, rst_n, in_valid, out_ready,
    input logic [2:0] op_i,
    input logic [7:0] tag_i,
    input logic last_i,
    output logic in_ready, out_valid, issue, complete,
    output logic [4:0] wr, rd,
    output logic [2:0] op_o,
    output logic [7:0] tag_o,
    output logic last_o
);
    logic [4:0] tail;
    logic [5:0] reserved, available;
    logic [20:0] flight;
    logic [11:0] meta [0:31];
    wire pop = out_valid && out_ready;
    assign in_ready = rst_n && op_i <= 5 && (reserved < 32 || pop);
    assign issue = in_ready && in_valid;
    assign complete = flight[20];
    assign out_valid = available != 0;
    assign {op_o,tag_o,last_o} = meta[rd];
    always_ff @(posedge clk) begin
        if (issue) meta[tail] <= {op_i,tag_i,last_i};
    end
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tail <= 0;
            wr <= 0;
            rd <= 0;
            reserved <= 0;
            available <= 0;
            flight <= 0;
        end else begin
            flight <= {flight[19:0],issue};
            if (issue) tail <= tail + 1'b1;
            if (complete) wr <= wr + 1'b1;
            if (pop) rd <= rd + 1'b1;
            reserved <= reserved + {5'd0,issue} - {5'd0,pop};
            available <= available + {5'd0,complete} - {5'd0,pop};
        end
    end
`ifdef FORMAL
    initial assume(!rst_n);
    always @(posedge clk) begin
        if (!$initstate && rst_n) begin
            assert(reserved <= 32);
            assert(available <= reserved);
            assert(reserved == available + $countones(flight));
            assert(tail == rd + reserved[4:0]);
            assert(wr == rd + available[4:0]);
            if (out_valid && !out_ready) begin
                assert(!issue || tail != rd);
                assert(!complete || wr != rd);
            end
            if (complete) assert(available < 32);
            if ($past(rst_n && out_valid && !out_ready)) begin
                assert(out_valid);
                assert($stable({rd,op_o,tag_o,last_o}));
            end
            cover(reserved == 32 && pop && issue);
            cover(available == 32 && !out_ready);
            cover(rd == 31 && pop && complete);
        end
    end
`endif
endmodule
