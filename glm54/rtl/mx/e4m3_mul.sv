// Finite product = (-1)^sign * mant * 2^exponent. Preserve signed zero.
// Both E4M3FN NaNs produce a canonical zero payload with nan asserted.
module e4m3_mul (
    input logic [7:0] a, b,
    output logic sign, nan,
    output logic [7:0] mant,
    output logic signed [5:0] exponent
);
    logic [3:0] ma, mb, ea, eb;
    assign ma = {|a[6:3], a[2:0]};
    assign mb = {|b[6:3], b[2:0]};
    assign ea = |a[6:3] ? a[6:3] : 4'd1;
    assign eb = |b[6:3] ? b[6:3] : 4'd1;
    assign nan = (&a[6:0]) || (&b[6:0]);
    assign sign = !nan && (a[7] ^ b[7]);
    assign mant = nan ? 8'd0 : ma * mb;
    assign exponent = nan ? 6'sd0 : $signed({2'b0,ea}) + $signed({2'b0,eb}) - 6'sd20;
endmodule
