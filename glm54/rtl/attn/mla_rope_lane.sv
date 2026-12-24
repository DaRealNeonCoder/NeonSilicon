// One adjacent channel pair. Prefix beats bypass even for NaNs/subnormals.
module mla_rope_lane (
    input logic clk, rst_n, rotate, complete,
    input logic [4:0] wr, rd,
    input logic [15:0] phi,
    input logic [63:0] x,
    output logic [63:0] y
);
    logic [63:0] bypass [0:20], results [0:31];
    logic [6:0] enable;
    wire [63:0] rotated;
    wire rotated_valid;
    always_ff @(posedge clk) begin
        enable <= {enable[5:0],rotate};
        bypass[0] <= x;
        for (int i=1; i<=20; i++) bypass[i] <= bypass[i-1];
        if (complete) results[wr] <= rotated_valid ? rotated : bypass[20];
    end
    glm54_rope_pair pair_unit (
        .clk,.rst_n,.in_valid(enable[6]),.phi,
        .x0(bypass[6][31:0]),.x1(bypass[6][63:32]),
        .out_valid(rotated_valid),.y0(rotated[31:0]),.y1(rotated[63:32])
    );
    assign y = results[rd];
`ifdef FORMAL
    // The shared queue first writes 21 cycles after reset release.
    // Check selection at that boundary for every pattern of rotary beats.
    initial assume(!rst_n);
    logic [20:0] history, expected_rotation;
    always @(posedge clk) begin
        if (!rst_n) history <= 0;
        else history <= {history[19:0],1'b1};
        expected_rotation <= {expected_rotation[19:0],rotate};
        if (!$initstate && rst_n && history[20]) begin
            assert(rotated_valid == expected_rotation[20]);
            assert(bypass[20] == $past(x,21));
            cover(complete && rotated_valid);
            cover(complete && !rotated_valid);
        end
    end
`endif
endmodule
