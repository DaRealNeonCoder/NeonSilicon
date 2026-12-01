// Registered wrapper for the ASIC flow: flops on every input and output give
// the clock tree and static timing a real register-to-register path through
// e2m1_mul. Same idea as synth/ecp5_top.sv.

module e2m1_mul_asic #(
    parameter int W = 8
) (
    input  logic                clk,
    input  logic signed [W-1:0] a_in,
    input  logic        [3:0]   w_in,
    output logic signed [W+3:0] p2_out
);

    logic signed [W-1:0] a_q;
    logic        [3:0]   w_q;
    logic signed [W+3:0] p2;

    e2m1_mul #(.W(W)) u_mul (
        .a  (a_q),
        .w  (w_q),
        .p2 (p2)
    );

    always_ff @(posedge clk) begin
        a_q    <= a_in;
        w_q    <= w_in;
        p2_out <= p2;
    end

endmodule
