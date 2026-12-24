// Q0.72 turns per token times an absolute 20-bit position, modulo a turn.
// The low 56 fractional bits provide guard and sticky for Q0.16 RNE.
module mla_phase (
    input logic clk, yarn,
    input logic [4:0] pair_id,
    input logic [19:0] position,
    output logic [15:0] phi
);
    wire [71:0] step;
    mla_phase_rom rom(.yarn,.pair_id,.step);
    logic [71:0] rate;
    logic [24:0] pos;
    always_ff @(posedge clk) begin
        rate <= step;
        pos <= {5'b0,position};
    end
    wire [49:0] p0,p1,p2;
    glm54_mul25 u_low(.clk,.a(pos),.b({1'b0,rate[23:0]}),.product(p0));
    glm54_mul25 u_mid(.clk,.a(pos),.b({1'b0,rate[47:24]}),.product(p1));
    glm54_mul25 u_high(.clk,.a(pos),.b({1'b0,rate[71:48]}),.product(p2));
    wire unused_turns = |{p0[49:44],p1[49:44],p2[49:24]};
    logic [24:0] middle;
    logic [23:0] upper, fraction;
    logic low_sticky, sticky;
    always_ff @(posedge clk) begin
        low_sticky <= |p0[23:0];
        middle <= {5'd0,p0[43:24]} + {1'b0,p1[23:0]};
        upper <= {4'd0,p1[43:24]} + p2[23:0];
        fraction <= upper + {23'd0,middle[24]};
        sticky <= low_sticky || |middle[23:0];
        phi <= fraction[23:8] + {15'd0,(fraction[7] && (fraction[8] || |fraction[6:0] || sticky))};
    end
endmodule
