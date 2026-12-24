// Binary32 product with the same FTZ and RNE policy as rmsnorm_scale_pipe.
module glm54_mul_ftz (
    input logic clk,
    input logic [31:0] a,b,
    output logic [31:0] y
);
    wire [7:0] ea = a[30:23], eb = b[30:23];
    wire [49:0] product;
    glm54_mul25 mul(.clk, .a({2'b01,a[22:0]}), .b({2'b01,b[22:0]}), .product);
    logic [3:0] sign, invalid, inf, zero;
    logic signed [9:0] exponent [0:3];
    logic [23:0] mant;
    logic guard_bit, sticky;
    wire increment = guard_bit && (sticky || mant[0]);
    wire [24:0] rounded = {1'b0,mant}+{24'd0,increment};
    wire signed [9:0] adjusted = exponent[3]+$signed({9'd0,rounded[24]});
    always_ff @(posedge clk) begin
        sign <= {sign[2:0],a[31]^b[31]};
        invalid <= {invalid[2:0],((ea==255 && (|a[22:0] || eb==0)) ||
                                  (eb==255 && (|b[22:0] || ea==0)))};
        inf <= {inf[2:0],(ea==255 || eb==255)};
        zero <= {zero[2:0],(ea==0 || eb==0)};
        exponent[0] <= $signed({2'd0,ea})+$signed({2'd0,eb})-10'sd127;
        exponent[1] <= exponent[0];
        exponent[2] <= exponent[1];
        exponent[3] <= exponent[2]+$signed({9'd0,product[47]});
        mant <= product[47] ? product[47:24] : product[46:23];
        guard_bit <= product[47] ? product[23] : product[22];
        sticky <= |product[21:0] || (product[47] && product[22]);
        if (invalid[3]) y <= 32'h7fc00000;
        else if (inf[3]) y <= {sign[3],31'h7f800000};
        else if (zero[3] || adjusted<=0) y <= 0;
        else if (adjusted>=255) y <= {sign[3],31'h7f800000};
        else y <= {sign[3],adjusted[7:0],rounded[24] ? rounded[23:1] : rounded[22:0]};
    end
    wire unused_high = |product[49:48];
endmodule
