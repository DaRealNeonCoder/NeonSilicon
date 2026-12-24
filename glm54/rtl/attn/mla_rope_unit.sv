// Text MLA: four 64-channel beats per Q/K head. Beat 3 is rotary.
// PAIRS trims the parallel lanes for simulation. The beat numbering
// and frequency indices always refer to the production layout.
module mla_rope_unit #(
    parameter int PAIRS = 32
) (
    input logic clk, rst_n, in_valid,
    output logic in_ready,
    input logic [1:0] beat_i,
    input logic [7:0] tag_i,
    input logic [19:0] position_i,
    input logic yarn_i,
    input logic [PAIRS*64-1:0] x_i,
    output logic out_valid,
    input logic out_ready,
    output logic [1:0] beat_o,
    output logic [7:0] tag_o,
    output logic last_o,
    output logic [PAIRS*64-1:0] y_o
);
    wire issue, complete, unused_op;
    wire [4:0] wr, rd;
    glm54_vec_queue queue (
        .clk,.rst_n,.in_valid,.in_ready,.out_valid,.out_ready,
        .op_i({1'b0,beat_i}),.op_o({unused_op,beat_o}),
        .tag_i,.tag_o,.last_i(&beat_i),.last_o,.issue,.complete,.wr,.rd
    );
    for (genvar i=0; i<PAIRS; i++) begin : g_pair
        wire [15:0] phi;
        mla_phase angle(.clk,.yarn(yarn_i),.pair_id(5'(i)),.position(position_i),.phi);
        mla_rope_lane lane(
            .clk,.rst_n,.rotate(issue && &beat_i),.complete,.wr,.rd,.phi,
            .x(x_i[64*i +: 64]),.y(y_o[64*i +: 64])
        );
    end
endmodule
