// One stationary index head per die. Load a query once, then stream
// round-robin local keys. A concurrent reload takes effect next cycle.
module dsa_lightning_indexer #(
    parameter bit MINI = 0,
    localparam int BLOCKS = MINI ? 1 : 4
) (
    input logic clk, rst_n, pass2_i,
    input logic query_valid,
    output logic query_ready,
    input logic [264*BLOCKS-1:0] query_i,
    input logic [31:0] weight_i,
    input logic [7:0] tag_i,

    input logic key_valid, key_last,
    output logic key_ready,
    input logic [264*BLOCKS-1:0] key_i,
    input logic [14:0] addr_i,

    output logic out_valid, out_last,
    input logic out_ready,
    output logic [7:0] tag_o,
    output logic [31:0] score_o, entry_o
);
    localparam int WEIGHT_STAGE = 16+6+14+1;
    localparam int LATENCY = WEIGHT_STAGE+5;
    logic loaded;
    logic [264*BLOCKS-1:0] query;
    logic [31:0] weight;
    logic [7:0] tag;
    logic [6:0] reserved, available;
    logic [5:0] tail, wr, rd;
    logic [23:0] meta [0:63];
    logic [48:0] results [0:63];
    logic [LATENCY-1:0] flight;
    wire pop = out_valid && out_ready;
    assign query_ready = rst_n && !pass2_i;
    assign key_ready = query_ready && loaded && (reserved<64 || pop);
    wire issue = key_valid && key_ready;
    wire complete = flight[LATENCY-1];
    assign out_valid = available != 0;
    assign {out_last,tag_o,entry_o[14:0]} = meta[rd];
    assign {score_o,entry_o[31:15]} = results[rd];

    // Reserve space at issue. Neither a stall nor a query change can
    // disturb keys already in the non-stallable arithmetic pipeline.
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            loaded <= 0;
            tail <= 0;
            wr <= 0;
            rd <= 0;
            reserved <= 0;
            available <= 0;
            flight <= 0;
        end else begin
            if (query_ready && query_valid) begin
                loaded <= 1;
                query <= query_i;
                weight <= weight_i;
                tag <= tag_i;
            end
            if (issue) begin
                meta[tail] <= {key_last,tag,addr_i};
                tail <= tail+1'b1;
            end
            if (pop) rd <= rd+1'b1;
            if (complete) wr <= wr+1'b1;
            reserved <= reserved + {6'd0,issue} - {6'd0,pop};
            available <= available + {6'd0,complete} - {6'd0,pop};
            flight <= {flight[LATENCY-2:0],issue};
        end
    end

`ifdef DSA_QUEUE_PROOF
    // Queue safety must hold for arbitrary arithmetic results.
    (* anyseq *) wire [31:0] score;
    initial assume(!rst_n);
    always @(posedge clk) begin
        if (!$initstate) begin
            assert(reserved <= 64);
            assert(reserved == available + $countones(flight));
            assert(tail == 6'(rd + reserved[5:0]));
            assert(wr == 6'(rd + available[5:0]));
            if (complete) assert(available < 64);
            if (out_valid && !pop) begin
                assert(!issue || tail != rd);
                assert(!complete || wr != rd);
            end
            if (pass2_i) assert(!issue && !query_ready);
            if (!loaded) assert(!issue);
            cover(reserved == 64 && issue && pop);
            cover(pass2_i && pop);
        end
    end
`else
    wire [31:0] block_score [0:3];
    for (genvar i=0; i<4; i++) begin : g_block
        if (i<BLOCKS) begin : g_active
            wire signed [41:0] sum;
            wire signed [9:0] exp;
            wire nan, unused_valid;
            mxdot_dual_row dot (
                .clk,.rst(!rst_n),.valid_i(issue),.fp8_i(1'b1),
                .act_i(query[264*i +: 264]),.weight_i(key_i[264*i +: 264]),
                .valid_o(unused_valid),.nan_o(nan),.sum_o(sum),.exp_o(exp)
            );
            dsa_dot_fp32 convert(.clk,.nan_i(nan),.sum_i(sum),.exp_i(exp),.y(block_score[i]));
        end else begin : g_pad
            assign block_score[i] = 0;
        end
    end

    wire [31:0] left,right,total;
    loop_add_pipe sum01(.clk,.advance(1'b1),.a(block_score[0]),.b(block_score[1]),.y(left));
    loop_add_pipe sum23(.clk,.advance(1'b1),.a(block_score[2]),.b(block_score[3]),.y(right));
    loop_add_pipe combine(.clk,.advance(1'b1),.a(left),.b(right),.y(total));
    logic [31:0] weights [0:WEIGHT_STAGE-1];
    logic [31:0] relu;
    always_ff @(posedge clk) begin
        weights[0] <= weight;
        for (int i=1; i<WEIGHT_STAGE; i++) weights[i] <= weights[i-1];
        if (total[30:0]>31'h7f800000) relu <= 32'h7fc00000;
        else relu <= total[31] ? 0 : total;
    end
    wire [31:0] score;
    glm54_mul_ftz scale(.clk,.a(relu),.b(weights[WEIGHT_STAGE-1]),.y(score));
`endif

    // Preserve the weighted FP32 head contribution for the global sum.
    // A local NaN consumes a stream slot but cannot compete in Top-K.
    wire invalid = score[30:0] > 31'h7f800000;
    wire round_up = score[15] && (score[16] || |score[14:0]);
    wire [15:0] bf16 = invalid ? 16'h7fc0 : score[31:16]+{15'd0,round_up};
    always_ff @(posedge clk)
        if (complete) results[wr] <= {score,!invalid,bf16};
endmodule
