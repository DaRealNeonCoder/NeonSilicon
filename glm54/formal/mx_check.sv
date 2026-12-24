module mul_check(input logic [7:0] a, b);
    wire sign, nan;
    wire [7:0] mant;
    wire signed [5:0] exponent;
    e4m3_mul dut(.*);
    always @* begin
        assert(nan == (a[6:0] == 127 || b[6:0] == 127));
        if (nan) assert({sign,mant,exponent} == 0);
        else begin
            assert(sign == (a[7] ^ b[7]));
            assert(exponent >= -18 && exponent <= 10);
            assert((mant == 0) == (a[6:0] == 0 || b[6:0] == 0));
            assert(mant <= 225);
        end
        cover(exponent == -18 && mant == 1);
        cover(exponent == 10 && mant == 196);
        cover(nan);
    end
endmodule

module quant_check(input logic [1023:0] lanes);
    wire [263:0] block_o;
    act_quant_mxfp8 dut(.*);
    wire [7:0] s = block_o[263:256];
    wire [31:0] special;
    for (genvar i=0; i<32; i++) begin
        assign special[i] = &lanes[32*i+23 +: 8];
    end
    always @* begin
        assert((s == 255) == (|special));
        if (s == 255) assert(block_o[7:0] == 8'h7f);
        else begin
            assert(s <= 246);
            assert(block_o[7] == lanes[31]);
            assert(block_o[6:0] <= 126);
            if (lanes[30:0] == 0) assert(block_o[6:0] == 0);
        end
        cover(s == 127 && block_o[7:0] == 1);
        cover(s == 246 && block_o[7:0] == 126);
        cover(s == 255);
    end
endmodule
