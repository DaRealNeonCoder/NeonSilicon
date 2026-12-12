// Single-stream gpt-oss-20b SRAM vector cluster. Gate and up accumulate
// into separate banks, ordered by channel. A tile_valid handshake commits
// 768, 704, 704, then 704 pairs per expert. Drain each completed tile
// while the next one accumulates. No stalls allowed at the SRAM ports.
`default_nettype none
module neonbolt_sram_vec #(
    parameter int LANES = 64,  // 16 or 64
    localparam int ADDR_W = $clog2(2880 / LANES)
) (
    input  logic clk, rst_n,
    input  logic tile_valid,
    output logic tile_ready,
    // Synchronous read, one cycle latency. Addresses count LANES-wide words.
    output logic pair_rd_en,
    output logic [ADDR_W-1:0] pair_rd_addr,
    input  logic [LANES*32-1:0] swiglu_gate_flat, swiglu_up_flat,
    output logic swiglu_out_valid,
    output logic [ADDR_W-1:0] act_wr_addr,
    output logic [LANES*32-1:0] swiglu_out_flat,
    output logic expert_act_last, // asserted with final write, down GEMV may follow

    input  logic rsqrt_in_valid,
    output logic rsqrt_in_ready,
    input  logic [31:0] rsqrt_mean_sq,
    output logic rsqrt_out_valid,
    output logic [31:0] rsqrt_inv_rms,
    input  logic norm_scale_valid,
    input  logic [LANES*32-1:0] norm_x_flat, norm_w_flat,
    output logic norm_out_valid,
    output logic [LANES*32-1:0] norm_y_flat,
    input  logic rope_in_valid,
    input  logic [LANES*32-1:0] rope_x0_flat, rope_x1_flat,
    input  logic [LANES*16-1:0] rope_phi_flat,
    output logic rope_out_valid,
    output logic [LANES*32-1:0] rope_y0_flat, rope_y1_flat,
    input  logic res_in_valid, res_in_last,
    output logic res_in_ready,
    input  logic [LANES*32-1:0] res_a_flat, res_b_flat,
    output logic res_out_valid,
    input  logic res_out_ready,
    output logic res_out_last,
    output logic [LANES*32-1:0] res_y_flat
);
    localparam logic [ADDR_W-1:0] LAST = ADDR_W'(2880 / LANES - 1);
    logic [ADDR_W-1:0] remaining;
    logic draining, swiglu_in_valid;

    assign tile_ready = (remaining == 0) && !draining;
    assign pair_rd_en = (remaining != 0) || (tile_valid && tile_ready);
    assign expert_act_last = swiglu_out_valid && (act_wr_addr == LAST);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pair_rd_addr <= '0;
            act_wr_addr <= '0;
            remaining <= '0;
            draining <= 1'b0;
            swiglu_in_valid <= 1'b0;
        end else begin
            swiglu_in_valid <= pair_rd_en;
            if (pair_rd_en) begin
                // First read occurs on the handshake itself.
                if (remaining == 0)
                    remaining <= (pair_rd_addr == 0) ? ADDR_W'(768 / LANES - 1)
                                                     : ADDR_W'(704 / LANES - 1);
                else
                    remaining <= remaining - 1'b1;
                pair_rd_addr <= (pair_rd_addr == LAST) ? '0 : pair_rd_addr + 1'b1;
                if (pair_rd_addr == LAST) draining <= 1'b1;
            end
            if (swiglu_out_valid)
                act_wr_addr <= expert_act_last ? '0 : act_wr_addr + 1'b1;
            if (expert_act_last) draining <= 1'b0;
        end
    end

    gpt_oss_vec_simd #(.LANES(LANES)) u_vec (.*);
endmodule
`default_nettype wire
