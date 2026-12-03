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
    localparam logic [7:0] OP_BIST = 8'h10;

    // reset synchronizer: async assert, sync deassert
    logic rst_meta, rst_sync;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) {rst_sync, rst_meta} <= 2'b00;
        else        {rst_sync, rst_meta} <= {rst_meta, 1'b1};
    end

    // edge detect on synchronous bist_start pin (uio_in[6])
    logic bist_start_q;
    always_ff @(posedge clk or negedge rst_sync) begin
        if (!rst_sync) bist_start_q <= 1'b0;
        else           bist_start_q <= uio_in[6];
    end

    logic            core_in_ready, core_out_valid, core_busy, core_at_op;
    logic [7:0]      core_out_data;
    logic [ROWS-1:0] ovf_flags;

    logic       bist_active, bist_pass;
    logic [7:0] bist_in_data, bist_resp_data;
    logic       bist_in_valid, bist_out_ready, bist_resp_valid;

    logic host_in_valid, host_in_ready, host_out_ready;
    assign host_in_valid  = uio_in[0];
    assign host_out_ready = uio_in[3];
    assign host_in_ready  = bist_active ? 1'b0 : core_in_ready;

    logic op_bist_hit, pin_bist_hit;
    assign op_bist_hit  = !bist_active && core_at_op && host_in_valid && host_in_ready && (ui_in == OP_BIST);
    assign pin_bist_hit = !bist_active && core_at_op && !core_busy && !host_in_valid && (uio_in[6] && !bist_start_q);

    logic [7:0] core_in_data;
    logic       core_in_valid, core_out_ready;
    assign core_in_data   = bist_active ? bist_in_data  : ui_in;
    assign core_in_valid  = bist_active ? bist_in_valid : (host_in_valid && !(core_at_op && (ui_in == OP_BIST)));
    assign core_out_ready = bist_active ? bist_out_ready : host_out_ready;

    mxdot_bist #(.ROWS(ROWS)) u_bist (
        .clk           (clk),
        .rst_n         (rst_sync),
        .start_op      (op_bist_hit),
        .start_pin     (pin_bist_hit),
        .active        (bist_active),
        .bist_pass     (bist_pass),
        .core_in_data  (bist_in_data),
        .core_in_valid (bist_in_valid),
        .core_in_ready (core_in_ready),
        .core_out_data (core_out_data),
        .core_out_valid(core_out_valid),
        .core_out_ready(bist_out_ready),
        .resp_data     (bist_resp_data),
        .resp_valid    (bist_resp_valid),
        .resp_ready    (host_out_ready)
    );

    mxdot_core #(.ROWS(ROWS)) u_core (
        .clk      (clk),
        .rst_n    (rst_sync),
        .in_data  (core_in_data),
        .in_valid (core_in_valid),
        .in_ready (core_in_ready),
        .out_data (core_out_data),
        .out_valid(core_out_valid),
        .out_ready(core_out_ready),
        .ovf_flags(ovf_flags),
        .busy     (core_busy),
        .at_op    (core_at_op)
    );

    logic host_out_valid;
    assign host_out_valid = bist_active ? bist_resp_valid : core_out_valid;
    assign uo_out         = bist_active ? bist_resp_data  : core_out_data;

    logic busy;
    assign busy = bist_active || core_busy;

    //                  7     6     5          4             3     2               1              0
    assign uio_out = {busy, 1'b0, bist_pass, |ovf_flags, 1'b0, host_out_valid, host_in_ready, 1'b0};
    assign uio_oe  = 8'b1011_0110;    // outputs: 7 busy, 5 bist_pass, 4 ovf_any, 2 out_valid, 1 in_ready

    wire _unused = &{ena, uio_in[7], uio_in[5:4], uio_in[2:1], 1'b0};
endmodule

`default_nettype wire
