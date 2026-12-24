// WP-1.3. One stationary weight bank shared across all token lanes.
// Each 272-bit row holds one MXFP8 block (low 264) or two MXFP4
// blocks (low block first). A simultaneous load affects the NEXT issue.
// Result index = 2*(row*TOKENS + token) + block. Each block retains
// its own scale until the downstream FP32 accumulator.
module mxdot_dual_tile #(
    parameter int ROWS = 16,
    parameter int TOKENS = 4
) (
    input logic clk, rst,
    input logic load_i, fp8_i,
    input logic [ROWS*272-1:0] weights_i,
    input logic valid_i,
    output logic ready_o,
    input logic [TOKENS-1:0] mask_i,
    input logic [TOKENS*528-1:0] acts_i,
    output logic [ROWS*TOKENS*2-1:0] valid_o, nan_o,
    output logic [ROWS*TOKENS*2*42-1:0] sums_o,
    output logic [ROWS*TOKENS*2*10-1:0] exps_o
);
    logic loaded, fp8;
    logic [ROWS*272-1:0] bank;
    always_ff @(posedge clk) begin
        if (rst) loaded <= 1'b0;
        else if (load_i) loaded <= 1'b1;
        if (load_i) begin
            bank <= weights_i;
            fp8 <= fp8_i;
        end
    end
    assign ready_o = loaded && !rst;

    for (genvar r = 0; r < ROWS; r++) begin : g_row
        wire [271:0] w = bank[r*272 +: 272];
        wire [263:0] first = fp8 ? w[263:0] : {w[135:128],128'd0,w[127:0]};
        wire [263:0] second = {w[271:264],128'd0,w[263:136]};
        for (genvar t = 0; t < TOKENS; t++) begin : g_token
            for (genvar b = 0; b < 2; b++) begin : g_block
                localparam int K = 2*(r*TOKENS+t)+b;
                wire enable = valid_i && ready_o && mask_i[t] && (b == 0 || !fp8);
                mxdot_dual_row dot (
                    .clk(clk), .rst(rst), .valid_i(enable), .fp8_i(b == 0 && fp8),
                    .act_i(acts_i[264*(2*t+b) +: 264]),
                    .weight_i(b == 0 ? first : second),
                    .valid_o(valid_o[K]), .nan_o(nan_o[K]),
                    .sum_o(sums_o[42*K +: 42]), .exp_o(exps_o[10*K +: 10])
                );
            end
        end
    end
endmodule
