// Tiny Tapeout wrapper for neon_mxdot (SPEC section 3, pin table).
//
// The host interface is synchronous to `clk`: the host changes ui_in / uio inputs away from the
// rising edge (for example on the falling edge, or by stepping the clock itself), and samples
// uo_out / uio outputs the same way (decision D9 in the spec).
`default_nettype none

module tt_um_neon_mxdot #(
    parameter int ROWS = 4
) (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);
    // reset synchronizer: async assert, sync deassert
    logic rst_meta, rst_sync;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) {rst_sync, rst_meta} <= 2'b00;
        else        {rst_sync, rst_meta} <= {rst_meta, 1'b1};
    end

    logic            in_ready, out_valid, busy;
    logic [ROWS-1:0] ovf_flags;

    mxdot_core #(.ROWS(ROWS)) u_core (
        .clk      (clk),
        .rst_n    (rst_sync),
        .in_data  (ui_in),
        .in_valid (uio_in[0]),
        .in_ready (in_ready),
        .out_data (uo_out),
        .out_valid(out_valid),
        .out_ready(uio_in[3]),
        .ovf_flags(ovf_flags),
        .busy     (busy)
    );

    //                  7     6     5     4             3     2          1         0
    assign uio_out = {busy, 1'b0, 1'b0, |ovf_flags, 1'b0, out_valid, in_ready, 1'b0};
    assign uio_oe  = 8'b1011_0110;    // outputs: 7 busy, 5 bist_pass, 4 ovf_any, 2 out_valid, 1 in_ready

    // bist_start (uio_in[6]) and bist_pass (uio_out[5]) are reserved for M5.
    wire _unused = &{ena, uio_in[7:4], uio_in[2:1], 1'b0};
endmodule

`default_nettype wire
