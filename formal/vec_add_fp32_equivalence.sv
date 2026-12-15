// Compare the two pipeline depths with a continuously ready consumer.
module vec_add_fp32_equivalence (
    input logic clk, rst_n, in_valid, in_last,
    input logic [31:0] a, b
);
    wire ready1, valid1, last1;
    wire ready2, valid2, last2;
    wire [31:0] y1, y2;

    vec_add_fp32 #(.PIPE_STAGES(1)) single_stage (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_ready(ready1),
        .in_last(in_last), .a(a), .b(b), .out_valid(valid1), .out_ready(1'b1),
        .out_last(last1), .y(y1)
    );
    vec_add_fp32 #(.PIPE_STAGES(2)) two_stage (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid), .in_ready(ready2),
        .in_last(in_last), .a(a), .b(b), .out_valid(valid2), .out_ready(1'b1),
        .out_last(last2), .y(y2)
    );

    initial assume(!rst_n);
    always @(posedge clk) begin
        if (rst_n && $past(rst_n)) begin
            assert(ready1 && ready2);
            assert(valid2 == $past(valid1));
            if (valid2) begin
                assert(last2 == $past(last1));
                assert(y2 == $past(y1));
            end
        end
    end
endmodule
