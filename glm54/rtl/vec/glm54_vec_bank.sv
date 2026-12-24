// One 32-bit slice of the writeback path. Align producers to 21 cycles
// and store completed results until the shared queue retires the vector.
module glm54_vec_bank (
    input logic clk, complete,
    input logic [4:0] wr, rd,
    input logic norm_valid, add_valid, rope_valid, glu_valid, mx_valid, gate_valid,
    input logic [31:0] norm, sum, rotation, glu, mx, gated,
    output logic [31:0] y
);
    logic [31:0] aligned [8:21];
    logic [31:0] results [0:31];
    always_ff @(posedge clk) begin
        aligned[8] <= add_valid ? sum : 0;
        aligned[9] <= aligned[8];
        aligned[10] <= aligned[9];
        aligned[11] <= norm_valid ? norm : aligned[10];
        aligned[12] <= aligned[11];
        aligned[13] <= mx_valid ? mx : aligned[12];
        aligned[14] <= aligned[13];
        aligned[15] <= rope_valid ? rotation : aligned[14];
        aligned[16] <= aligned[15];
        aligned[17] <= glu_valid ? glu : aligned[16];
        for (int i=18; i<=21; i++) aligned[i] <= aligned[i-1];
        if (complete) results[wr] <= gate_valid ? gated : aligned[21];
    end
    assign y = results[rd];
endmodule
