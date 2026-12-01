// Formal check for e2m1_mul: for every input, the shift-add result equals
// a plain multiply by the spec table. The solver covers all 2^(W+4) inputs,
// so this is a proof, not a sample.

module e2m1_mul_check #(
    parameter int W = 8
) (
    input logic signed [W-1:0] a,
    input logic        [3:0]   w
);

    logic signed [W+3:0] p2;

    e2m1_mul #(.W(W)) dut (
        .a  (a),
        .w  (w),
        .p2 (p2)
    );

    // OCP MX E2M1 magnitudes times two: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
    logic signed [4:0] twice_value;
    always_comb begin
        case (w[2:0])
            3'd0: twice_value = 5'sd0;
            3'd1: twice_value = 5'sd1;
            3'd2: twice_value = 5'sd2;
            3'd3: twice_value = 5'sd3;
            3'd4: twice_value = 5'sd4;
            3'd5: twice_value = 5'sd6;
            3'd6: twice_value = 5'sd8;
            default: twice_value = 5'sd12;
        endcase
        if (w[3]) twice_value = -twice_value;
    end

    logic signed [W+4:0] reference;
    assign reference = a * twice_value;

    always @* begin
        assert (p2 == reference);
    end

endmodule
