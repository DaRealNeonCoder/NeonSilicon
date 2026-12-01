// e2m1_mul: multiply a signed integer by one OCP MX FP4 (E2M1) value.
//
// E2M1 is {sign, exp[1:0], man}, exponent bias 1, no inf or NaN.
// Magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
//
// The output is the exact product times two (p2 = a * value * 2), so it
// stays an integer. With the 2x folded in, every magnitude is
// m             for exp == 0
// (2 + m) << (exp - 1)  otherwise
// so the product is one shift and at most one add. No multiplier.
//
// Width: |value * 2| <= 12 < 16, so p2 needs W + 4 bits. The worst case is
// a = -2^(W-1), w = -6: p2 = 12 * 2^(W-1), which still fits.

module e2m1_mul #(
    parameter int W = 8
) (
    input  logic signed [W-1:0] a,   // activation (signed integer or mantissa)
    input  logic        [3:0]   w,   // E2M1 code
    output logic signed [W+3:0] p2   // a * value(w) * 2, exact
);

    logic       s;
    logic [1:0] e;
    logic       m;
    assign {s, e, m} = w;

    logic signed [W+3:0] ax;    // a, sign-extended to the output width
    logic signed [W+3:0] base;  // a * (2 + m), or a * m when exp == 0
    logic signed [W+3:0] mag;   // a * |value| * 2

    always_comb begin
        ax   = {{4{a[W-1]}}, a};
        base = (e == 2'd0) ? (m ? ax : '0)
                           : (ax <<< 1) + (m ? ax : '0);
        case (e)
            2'd2:    mag = base <<< 1;
            2'd3:    mag = base <<< 2;
            default: mag = base;
        endcase
        p2 = s ? -mag : mag;
    end

endmodule
