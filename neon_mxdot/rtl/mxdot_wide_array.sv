// mxdot_wide_array: M7 high-bandwidth MXFP4 x INT8 decode GEMV array (SPEC section 5, M7).
//
// Processes one full 32-element MXFP4 block per cycle across R parallel output rows
// (default P=32 lanes x R=16 rows = 512 weights/cycle, sharing the 32-byte INT8 activation
// broadcast bus across all R rows). Throughput: 512 weights/cycle at R=16, latency: 2 cycles.
`default_nettype none

module mxdot_wide_array #(
    parameter int ROWS = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    in_valid,
    input  logic [255:0]            xq_blk,         // shared 32 x int8 activation block
    input  logic [ROWS*128-1:0]     codes_flat,     // ROWS x 16 bytes MXFP4 codes
    input  logic [ROWS*8-1:0]       e_flat,         // ROWS x E8M0 scale bytes
    output logic                    out_valid,
    output logic [ROWS*17-1:0]      dots_flat,      // ROWS x signed 17-bit exact block dots
    output logic [ROWS*8-1:0]       e_out_flat
);
    logic [ROWS-1:0] row_valid;
    genvar r;
    generate
        for (r = 0; r < ROWS; r++) begin : g_row
            logic signed [16:0] dot_r;
            mxdot_wide_row u_row (
                .clk      (clk),
                .rst_n    (rst_n),
                .in_valid (in_valid),
                .codes_blk(codes_flat[128*r +: 128]),
                .xq_blk   (xq_blk),
                .e_in     (e_flat[8*r +: 8]),
                .out_valid(row_valid[r]),
                .dot_out  (dot_r),
                .e_out    (e_out_flat[8*r +: 8])
            );
            assign dots_flat[17*r +: 17] = dot_r;
        end
    endgenerate

    assign out_valid = row_valid[0];
    wire _unused = &{row_valid[ROWS-1:1], 1'b0};
endmodule

`default_nettype wire
