// WP-2.3. Streaming FP32 SRAM/GEMV writeback interface. Low lane first.
// LANES is even. Production uses 64. Narrow simulations zero-pad MX blocks.
module glm54_vec_simd #(
    parameter int LANES = 64,
    localparam int W = 32*LANES,
    localparam int BLOCKS = (LANES+31)/32,
    localparam int YW = W < 288 ? 288 : W
) (
    input logic clk, rst_n,
    input logic rsqrt_valid,
    output logic rsqrt_ready, rsqrt_done,
    input logic [31:0] mean_sq_eps,
    output logic [31:0] inv_rms,
    input logic in_valid, last_i,
    output logic in_ready,
    input logic [2:0] op_i,
    input logic [7:0] tag_i,
    input logic [W-1:0] a_i, b_i,
    input logic [31:0] beta_i,
    input logic [LANES*8-1:0] phi_i,
    output logic out_valid, last_o,
    input logic out_ready,
    output logic [2:0] op_o,
    output logic [7:0] tag_o,
    output logic [YW-1:0] y_o
);
    localparam logic [2:0] ADD=0, NORM=1, SWIGLU=2, ROPE=3, GATE=4, QUANT=5;
    logic issue, complete;
    logic [4:0] wr, rd;
    glm54_vec_queue ctrl (
        .clk, .rst_n, .in_valid, .in_ready, .op_i, .tag_i, .last_i,
        .out_valid, .out_ready, .op_o, .tag_o, .last_o, .issue, .complete, .wr, .rd
    );

    // The reduction producer provides mean(x^2)+epsilon once per vector.
    glm54_rsqrt inverse (
        .clk, .rst_n, .in_valid(rsqrt_valid), .in_ready(rsqrt_ready),
        .x(mean_sq_eps), .out_valid(rsqrt_done), .inv(inv_rms)
    );

    logic [W-1:0] norm, sum, glu, rotation, gated;
    logic [LANES-1:0] norm_v, glu_v, gate_v, unused_gate_last, unused_gate_ready;
    logic [LANES/2-1:0] rope_v;
    for (genvar i=0; i<LANES; i++) begin : g_lane
        wire [31:0] a = a_i[32*i +: 32];
        wire [31:0] b = b_i[32*i +: 32];
        loop_add_pipe add (.clk, .advance(1'b1), .a, .b, .y(sum[32*i +: 32]));
        glm54_scale u_scale (
            .clk, .rst_n, .in_valid(issue && op_i==NORM), .x_in(a), .w_in(b),
            .inv_rms, .out_valid(norm_v[i]), .out(norm[32*i +: 32])
        );
        glm54_swiglu activate (
            .clk, .rst_n, .in_valid(issue && op_i==SWIGLU), .gate(a), .up(b),
            .out_valid(glu_v[i]), .out(glu[32*i +: 32])
        );
        loop_gate_unit blend (
            .clk, .rst_n, .in_valid(issue && op_i==GATE), .in_last(1'b1),
            .in_ready(unused_gate_ready[i]), .x(a), .h(b), .beta(beta_i),
            .out_valid(gate_v[i]), .out_ready(1'b1), .out_last(unused_gate_last[i]),
            .y(gated[32*i +: 32])
        );
    end
    for (genvar j=0; j<LANES/2; j++) begin : g_pair
        glm54_rope_pair rotate (
            .clk, .rst_n, .in_valid(issue && op_i==ROPE),
            .x0(a_i[64*j +: 32]), .x1(a_i[64*j+32 +: 32]),
            .phi(phi_i[16*j +: 16]), .out_valid(rope_v[j]),
            .y0(rotation[64*j +: 32]), .y1(rotation[64*j+32 +: 32])
        );
    end
    wire [1024*BLOCKS-1:0] padded = (1024*BLOCKS)'(a_i);
    logic [264*BLOCKS-1:0] packed_mx;
    logic [BLOCKS-1:0] mx_v;
    for (genvar k=0; k<BLOCKS; k++) begin : g_mx
        act_quant_mxfp8_pipe #(.ASYNC_RESET(1)) quant (
            .clk, .rst(!rst_n), .valid_i(issue && op_i==QUANT),
            .lanes(padded[1024*k +: 1024]), .valid_o(mx_v[k]),
            .block_o(packed_mx[264*k +: 264])
        );
    end

    // Merge at each producer's latency. A single issue slot can select
    // only one producer, even when adjacent requests change operation.
    logic [6:0] add_v;
    always_ff @(posedge clk) add_v <= {add_v[5:0],issue && op_i==ADD};
    wire [YW-1:0] norm_bus = YW'(norm);
    wire [YW-1:0] sum_bus = YW'(sum);
    wire [YW-1:0] rotation_bus = YW'(rotation);
    wire [YW-1:0] glu_bus = YW'(glu);
    wire [YW-1:0] mx_bus = YW'(packed_mx);
    wire [YW-1:0] gate_bus = YW'(gated);
    for (genvar i=0; i<YW/32; i++) begin : g_bank
        glm54_vec_bank bank (
            .clk, .complete, .wr, .rd, .norm_valid(&norm_v), .add_valid(add_v[6]),
            .rope_valid(&rope_v), .glu_valid(&glu_v), .mx_valid(&mx_v), .gate_valid(&gate_v),
            .norm(norm_bus[32*i +: 32]), .sum(sum_bus[32*i +: 32]),
            .rotation(rotation_bus[32*i +: 32]), .glu(glu_bus[32*i +: 32]),
            .mx(mx_bus[32*i +: 32]), .gated(gate_bus[32*i +: 32]), .y(y_o[32*i +: 32])
        );
    end
endmodule
