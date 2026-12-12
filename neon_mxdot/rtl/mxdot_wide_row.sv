// mxdot_wide_row: Single row of the M7 high-bandwidth MXFP4 x INT8 block-dot engine (P=32 lanes).
//
// Two-stage pipelined exact integer dot-product tree:
//   Stage 1: 32 parallel multiplier-less E2M1 x INT8 shift-add lanes (mxdot_lane) -> 8 sums of 4 (14b signed)
//   Stage 2: 8-to-1 signed adder tree -> exact 17-bit signed block dot `dot_out` (|dot| <= 49152)
// Throughput: 1 full 32-weight block per cycle, latency: 2 cycles.
`default_nettype none

module mxdot_wide_row (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               in_valid,
    input  logic        [127:0] codes_blk,   // 16 bytes split-nibble order (elem j lo, elem j+16 hi)
    input  logic        [255:0] xq_blk,      // 32 x int8 activations (broadcast across rows)
    input  logic        [7:0]   e_in,        // E8M0 block scale (pipelined alongside dot)
    output logic               out_valid,
    output logic signed [16:0] dot_out,
    output logic        [7:0]  e_out
);
    // 32 multiplier-less E2M1 x INT8 shift-add lanes
    logic signed [11:0] prod [32];
    genvar j;
    generate
        for (j = 0; j < 16; j++) begin : g_lanes
            logic [7:0] code_byte;
            assign code_byte = codes_blk[8*j +: 8];
            mxdot_lane u_lo (
                .code(code_byte[3:0]),
                .x   (xq_blk[8*j +: 8]),
                .p   (prod[j])
            );
            mxdot_lane u_hi (
                .code(code_byte[7:4]),
                .x   (xq_blk[8*(j + 16) +: 8]),
                .p   (prod[j + 16])
            );
        end
    endgenerate

    // Stage 1: 8 groups of 4 lane products (each |sum4| <= 4 * 1536 = 6144, fits in 14b signed)
    logic signed [13:0] s1_sum [8];
    logic               s1_valid;
    logic        [7:0]  s1_e;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_e     <= 8'd0;
            for (int g = 0; g < 8; g++) s1_sum[g] <= 14'sd0;
        end else begin
            s1_valid <= in_valid;
            if (in_valid) begin
                s1_e <= e_in;
                for (int g = 0; g < 8; g++) begin
                    s1_sum[g] <= (14'(prod[4*g])     + 14'(prod[4*g + 1]))
                               + (14'(prod[4*g + 2]) + 14'(prod[4*g + 3]));
                end
            end
        end
    end

    // Stage 2: balanced 8-to-1 signed adder tree -> exact 17-bit block dot
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            e_out     <= 8'd0;
            dot_out   <= 17'sd0;
        end else begin
            out_valid <= s1_valid;
            if (s1_valid) begin
                e_out   <= s1_e;
                dot_out <= ((17'(s1_sum[0]) + 17'(s1_sum[1]))
                          + (17'(s1_sum[2]) + 17'(s1_sum[3])))
                         + ((17'(s1_sum[4]) + 17'(s1_sum[5]))
                          + (17'(s1_sum[6]) + 17'(s1_sum[7])));
            end
        end
    end
endmodule

`default_nettype wire
