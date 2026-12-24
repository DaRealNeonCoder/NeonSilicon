// 32 binary32 lanes, lane zero in the least significant bits.
// UE8M0 scale, E4M3FN round-to-nearest-even with finite saturation.
module act_quant_mxfp8 (
    input logic [1023:0] lanes,
    output logic [263:0] block_o
);
    logic [7:0] scale;
    for (genvar level = 0; level <= 5; level++) begin : g_level
        logic [7:0] peak [0:(32 >> level)-1];
        for (genvar i = 0; i < (32 >> level); i++) begin : g_node
            if (level == 0) begin : g_input
                assign peak[i] = lanes[32*i+23 +: 8];
            end else begin : g_max
                wire [7:0] a = g_level[level-1].peak[2*i];
                wire [7:0] b = g_level[level-1].peak[2*i+1];
                assign peak[i] = a > b ? a : b;
            end
        end
    end
    wire [7:0] max_exp = g_level[5].peak[0];
    assign scale = (&max_exp) ? 8'hff : max_exp > 8 ? max_exp - 8'd8 : 8'd0;
    assign block_o[263:256] = scale;

    function automatic logic [7:0] encode(input logic [31:0] x, input logic [7:0] s);
        logic signed [9:0] e;
        logic [23:0] sig;
        logic [7:0] rounded;
        logic [3:0] shift;
        logic [26:0] aligned;
        logic [7:0] base;
        // Both source and destination subnormals use effective exponent 1.
        e = $signed({2'b0, (|x[30:23] ? x[30:23] : 8'd1)}) - $signed({2'b0,s}) + 10'sd7;
        sig = {|x[30:23], x[22:0]};
        // At the minimum scale, even binary32 subnormals can become
        // normal E4M3 values. Shift in powers of two to find the leading 1.
        for (int j = 16; j >= 1; j = j / 2) begin
            if ((sig >> (24-j)) == 0) begin
                sig = sig << j;
                e = e - 10'(j);
            end
        end
        shift = e > 0 ? 0 : e < -3 ? 4 : 4'd1 - e[3:0];
        aligned = 27'({sig,4'b0} >> shift);
        base = {1'b0, (e > 0 ? e[3:0] : 4'd0), aligned[26:24]};
        rounded = base + {7'b0, (aligned[23] && (|aligned[22:0] || base[0]))};
        if (&s) encode = 8'h7f;
        else if (e < -3) encode = {x[31],7'd0};
        else encode = {x[31], rounded > 126 ? 7'd126 : rounded[6:0]};
    endfunction

    for (genvar i = 0; i < 32; i++) begin : g_output
        assign block_o[8*i +: 8] = encode(lanes[32*i +: 32], scale);
    end
endmodule
