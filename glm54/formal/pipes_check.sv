module pipes_check(input logic clk, rst, valid_i, fp8_i,
                   input logic [263:0] act_i, weight_i, input logic [1023:0] lanes);
    wire qvalid, dvalid, nan;
    wire [263:0] block_out;
    wire signed [41:0] result;
    wire signed [9:0] exponent;
    act_quant_mxfp8_pipe q(clk,rst,valid_i,lanes,qvalid,block_out);
    mxdot_dual_row d(clk,rst,valid_i,fp8_i,act_i,weight_i,dvalid,nan,result,exponent);

    wire [31:0] bad;
    for (genvar i=0; i<32; i++) begin
        assign bad[i] = (&act_i[8*i +: 7]) || (fp8_i && (&weight_i[8*i +: 7]));
    end
    logic [15:0] pending, errors;
    logic signed [9:0] scales [0:15];
    initial assume(rst);
    always @(posedge clk) begin
        pending <= rst ? 0 : {pending[14:0],valid_i};
        errors <= {errors[14:0], (|bad || &act_i[263:256] || &weight_i[263:256])};
        scales[0] <= {2'b0,act_i[263:256]} + {2'b0,weight_i[263:256]} - 272;
        for (int i=1; i<16; i++) scales[i] <= scales[i-1];
        if (!$initstate) begin
            assert(qvalid == pending[11]);
            assert(dvalid == pending[15]);
            if (dvalid) begin
                assert(nan == errors[15]);
                assert(exponent == scales[15]);
            end
            cover(qvalid && dvalid && nan);
            cover(qvalid && dvalid && !nan);
            cover($past(rst) && !qvalid && !dvalid && $past(dvalid && !$initstate));
        end
    end
endmodule
