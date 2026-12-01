// Timing wrapper: registers on every input and output, so nextpnr reports a
// real register-to-register fmax for the logic in between. Not a board design;
// no pins are assigned (the Makefile passes --lpf-allow-unconstrained).

module ecp5_top #(
    parameter int W = 8
) (
    input  logic               clk,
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
