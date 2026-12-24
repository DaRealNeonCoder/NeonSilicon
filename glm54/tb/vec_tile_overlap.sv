// Simulation harness. Each retired QUANT command supplies both activation
// blocks of a stationary FP4 tile while the SIMD stream continues running.
module vec_tile_overlap (
    input logic clk, rst_n, rsqrt_valid, in_valid, last_i, out_ready,
    input logic [31:0] mean_sq_eps, beta_i,
    input logic [2:0] op_i,
    input logic [7:0] tag_i,
    input logic [2047:0] a_i, b_i,
    input logic [511:0] phi_i,
    output logic rsqrt_ready, rsqrt_done, in_ready, out_valid, last_o,
    output logic [31:0] inv_rms,
    output logic [2:0] op_o,
    output logic [7:0] tag_o,
    output logic [2047:0] y_o,
    output logic [1:0] tile_valid, tile_nan,
    output logic [83:0] tile_sums,
    output logic [19:0] tile_exps,
    output logic tile_ready
);
    glm54_vec_simd vector_unit (.*);
    mxdot_dual_tile #(.ROWS(1), .TOKENS(1)) tile (
        .clk, .rst(!rst_n), .load_i(rsqrt_valid && rsqrt_ready), .fp8_i(1'b0),
        .weights_i({8'd129,{32{4'ha}},8'd127,{32{4'h2}}}),
        .valid_i(out_valid && out_ready && op_o==5), .ready_o(tile_ready),
        .mask_i(1'b1), .acts_i(y_o[527:0]), .valid_o(tile_valid),
        .nan_o(tile_nan), .sums_o(tile_sums), .exps_o(tile_exps)
    );
endmodule
