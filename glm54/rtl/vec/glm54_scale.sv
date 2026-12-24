// (x * w) * scale with separate rounding. Ten stages, one lane per cycle.
module glm54_scale (
    input logic clk, rst_n, in_valid,
    input logic [31:0] x_in, w_in, inv_rms,
    output logic out_valid,
    output logic [31:0] out
);
    logic [31:0] scale [0:4];
    logic [9:0] valid;
    wire [31:0] first;
    always_ff @(posedge clk) begin
        scale[0] <= inv_rms;
        for (int i=1; i<5; i++) scale[i] <= scale[i-1];
    end
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) valid <= 0;
        else valid <= {valid[8:0],in_valid};
    assign out_valid = valid[9];
    glm54_mul_ftz m1(.clk,.a(x_in),.b(w_in),.y(first));
    glm54_mul_ftz m2(.clk,.a(first),.b(scale[4]),.y(out));
endmodule
