// Formal check of mxdot_lane against the e2m1 table times x, for every code and activation
// (V4: lane decode equals the table). The shift-add structure must equal a real multiply.
`default_nettype none

module lane_check (
    input logic        [3:0] code,
    input logic signed [7:0] x
);
    logic signed [11:0] p, want;
    logic signed [4:0]  m;

    mxdot_lane dut (.code(code), .x(x), .p(p));

    always_comb begin
        unique case (code[2:0])
            3'd0: m = 5'sd0;
            3'd1: m = 5'sd1;
            3'd2: m = 5'sd2;
            3'd3: m = 5'sd3;
            3'd4: m = 5'sd4;
            3'd5: m = 5'sd6;
            3'd6: m = 5'sd8;
            default: m = 5'sd12;
        endcase
        want = (code[3] ? -12'(m) : 12'(m)) * 12'(x);
        assert (p == want);
    end
endmodule

`default_nettype wire
