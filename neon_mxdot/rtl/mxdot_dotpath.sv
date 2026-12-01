// mxdot_dotpath: activation buffer + two lanes + block-dot sum (SPEC sections 4.2, 4.3).
//
// Activation buffer: two loops of 16 int8 registers, lo = x[0..15], hi = x[16..31].
//   load   : the 32 registers act as one shift chain (lo[i] <- lo[i+1], lo[15] <- hi[0],
//            hi[i] <- hi[i+1], hi[15] <- byte); after 32 loads lo[i] = x[i], hi[i] = x[16+i].
//   rotate : each loop rotates by one (lo[15] <- lo[0], hi[15] <- hi[0]). After j rotations
//            lo[0] = x[j] and hi[0] = x[j+16]; after 16 the buffer is back where it started.
// This replaces two 16:1 byte multiplexers with one 2:1 mux per loop (decision D5).
//
// Code byte j pairs its low nibble with x[j] and its high nibble with x[j+16] (split-nibble
// order). `dot_next` is the sum including the byte presented this cycle, so the caller can hand
// the finished dot to the FMA on the same edge as the 16th byte.
`default_nettype none

module mxdot_dotpath (
    input  logic               clk,
    input  logic               load,       // shift `byte_in` into the activation chain
    input  logic               code_en,    // `byte_in` is a code byte: accumulate and rotate
    input  logic               first,      // this code byte is byte 0 of a row: restart the sum
    input  logic        [7:0]  byte_in,
    output logic signed [16:0] dot_next    // sum through the byte presented this cycle
);
    logic signed [7:0] lo [16];
    logic signed [7:0] hi [16];
    logic signed [16:0] sum_q;
    logic signed [11:0] p_lo, p_hi;

    mxdot_lane u_lane_lo (.code(byte_in[3:0]), .x(lo[0]), .p(p_lo));
    mxdot_lane u_lane_hi (.code(byte_in[7:4]), .x(hi[0]), .p(p_hi));

    always_comb begin
        dot_next = (first ? 17'sd0 : sum_q) + 17'(p_lo) + 17'(p_hi);
    end

    // Datapath registers: written before they are read in every legal frame, so no reset.
    always_ff @(posedge clk) begin
        if (load || code_en) begin
            for (int i = 0; i < 15; i++) begin
                lo[i] <= lo[i + 1];
                hi[i] <= hi[i + 1];
            end
            lo[15] <= load ? hi[0]   : lo[0];
            hi[15] <= load ? byte_in : hi[0];
        end
        if (code_en) sum_q <= dot_next;
    end

`ifdef FORMAL
    // load and code_en are never both high (the frame FSM is in one state at a time).
    always_comb assert (!(load && code_en));
`endif
endmodule

`default_nettype wire
