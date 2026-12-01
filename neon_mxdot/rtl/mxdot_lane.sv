// mxdot_lane: one e2m1 code times one int8 activation (SPEC section 4.3).
//
// The doubled e2m1 magnitudes {0,1,2,3,4,6,8,12} are 0, 1 or 3 shifted left by 0..3,
// so the product is a mux of x or 3x, a shift and an optional negate. No multiplier.
// Range: |p| <= 12 * 128 = 1536, so p fits in 12 bits signed.
`default_nettype none

module mxdot_lane (
    input  logic        [3:0]  code,
    input  logic signed [7:0]  x,
    output logic signed [11:0] p
);
    logic signed [11:0] x1, x3, mag;

    always_comb begin
        x1 = 12'(x);                 // sign-extended
        x3 = x1 + (x1 <<< 1);        // 3x, |3x| <= 384
        unique case (code[2:0])
            3'd0: mag = 12'sd0;
            3'd1: mag = x1;          // 1
            3'd2: mag = x1 <<< 1;    // 2
            3'd3: mag = x3;          // 3
            3'd4: mag = x1 <<< 2;    // 4
            3'd5: mag = x3 <<< 1;    // 6
            3'd6: mag = x1 <<< 3;    // 8
            default: mag = x3 <<< 2; // 12
        endcase
        p = code[3] ? -mag : mag;
    end
endmodule

`default_nettype wire
