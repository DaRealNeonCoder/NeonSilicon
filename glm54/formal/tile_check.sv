// Use the latency contract proved against the real row in pipes.sby.
// Arithmetic ports are intentionally outside this control proof.
module mxdot_dual_row (
    input logic clk, rst, valid_i, fp8_i,
    input logic [263:0] act_i, weight_i,
    output logic valid_o, nan_o,
    output logic signed [41:0] sum_o,
    output logic signed [9:0] exp_o
);
    logic [15:0] pipe;
    always @(posedge clk) pipe <= rst ? 0 : {pipe[14:0],valid_i};
    assign valid_o = pipe[15];
    assign nan_o = 0;
    assign sum_o = 0;
    assign exp_o = 0;
endmodule

module tile_check(input logic clk, rst, load_i, fp8_i, valid_i,
                  input logic [3:0] mask_i);
    wire ready_o;
    wire [127:0] valid_o;
    mxdot_dual_tile dut(.clk(clk), .rst(rst), .load_i(load_i), .fp8_i(fp8_i),
        .weights_i(4352'b0), .acts_i(2112'b0), .valid_i(valid_i),
        .mask_i(mask_i), .ready_o(ready_o), .valid_o(valid_o));

    // Number of active blocks for the current bank: empty, FP8 or FP4.
    logic [1:0] count;
    logic [7:0] expected [0:15];
    initial assume(rst);
    always @(posedge clk) begin
        if (rst) count <= 0;
        else if (load_i) count <= fp8_i ? 1 : 2;
        for (int i=0; i<4; i++) begin
            expected[0][2*i] <= !rst && valid_i && mask_i[i] && count != 0;
            expected[0][2*i+1] <= !rst && valid_i && mask_i[i] && count == 2;
        end
        for (int i=1; i<16; i++) expected[i] <= rst ? 0 : expected[i-1];
        if (!$initstate) begin
            assert(count <= 2);
            assert(ready_o == (!rst && count != 0));
            assert(valid_o == {16{expected[15]}});
            cover(valid_o == {16{8'h55}});
            cover(valid_o == {128{1'b1}});
            cover($past(rst && ready_o == 0 && |valid_o && !$initstate) && !ready_o && !valid_o);
        end
    end
endmodule
