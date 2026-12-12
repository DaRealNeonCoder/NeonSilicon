// One 32-element reduction block. Row payload = {E8M0, 16 split-nibble bytes}.
// Weight and token transfers can coincide. A coincident load uses the NEW rows.
`default_nettype none
module mxdot_gemm_tile #(
    parameter int TOKENS=8, ROWS=16
) (
    input logic clk, rst_n,
    input logic load,
    input logic [ROWS*136-1:0] weights,
    input logic in_valid,
    input logic [TOKENS-1:0] mask,
    input logic [TOKENS*256-1:0] xq,
    output logic out_valid,
    output logic [TOKENS-1:0] out_mask,
    output logic [ROWS*8-1:0] scales,
    output logic [TOKENS*ROWS*17-1:0] dots
);
    // Decode each nibble once to {negative, zero, triple, shift}.
    function automatic logic [4:0] decode(input logic [3:0] c);
        case (c[2:0])
            0: decode={c[3],4'b1000};
            1: decode={c[3],4'b0000};
            2: decode={c[3],4'b0001};
            3: decode={c[3],4'b0100};
            4: decode={c[3],4'b0010};
            5: decode={c[3],4'b0101};
            6: decode={c[3],4'b0011};
            default: decode={c[3],4'b0110};
        endcase
    endfunction
    function automatic logic signed [11:0] product(input logic [4:0] d,
                                                    input logic signed [7:0] x);
        logic signed [11:0] a,b;
        a=12'(x);
        b=(d[2] ? (a+(a<<<1)) : a) <<< d[1:0];
        product=d[3] ? 12'sd0 : (d[4] ? -b : b);
    endfunction

    logic [TOKENS*256-1:0] x;
    logic [TOKENS-1:0] m1,m2;
    logic v1,v2,loaded;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            loaded<=0; v1<=0; v2<=0; out_valid<=0;
        end else begin
            if (load) loaded<=1;
            v1<=in_valid && (load || loaded);
            v2<=v1; out_valid<=v2;
        end
        x<=xq; m1<=mask; m2<=m1; out_mask<=m2;
    end
    for (genvar r=0;r<ROWS;r++) begin : row
        logic [4:0] d[32];
        logic [7:0] e,e2;
        always_ff @(posedge clk) begin
            if (load) e<=weights[r*136+128+:8];
            e2<=e;
            scales[r*8+:8]<=e2;
        end
        for (genvar j=0;j<32;j++) begin : code
            always_ff @(posedge clk) if (load)
                d[j]<=decode(weights[r*136+8*(j%16)+4*(j/16)+:4]);
        end
        for (genvar t=0;t<TOKENS;t++) begin : token
            logic signed [11:0] p[32];
            logic signed [13:0] s[8];
            for (genvar j=0;j<32;j++) begin : lane
                assign p[j]=product(d[j],x[t*256+j*8+:8]);
            end
            always_ff @(posedge clk) begin
                for (int g=0;g<8;g++)
                    s[g]<=(14'(p[4*g])+14'(p[4*g+1]))+(14'(p[4*g+2])+14'(p[4*g+3]));
                dots[(t*ROWS+r)*17+:17]<=m2[t] ?
                    ((17'(s[0])+17'(s[1]))+(17'(s[2])+17'(s[3])))+
                    ((17'(s[4])+17'(s[5]))+(17'(s[6])+17'(s[7]))) : '0;
            end
        end
    end
endmodule
`default_nettype wire
