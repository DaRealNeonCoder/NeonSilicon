// Exact unsigned product, one per clock. Register the four quadrants
// before carry propagation. Used for both Q2.23 and FP32 significands.
module glm54_mul25 (
    input logic clk,
    input logic [24:0] a,b,
    output logic [49:0] product
);
    logic [23:0] ll;
    logic [24:0] lh,hl;
    logic [25:0] hh;
    logic [36:0] low;
    logic [37:0] high;
    always_ff @(posedge clk) begin
        ll <= a[11:0]*b[11:0];
        lh <= a[11:0]*b[24:12];
        hl <= a[24:12]*b[11:0];
        hh <= a[24:12]*b[24:12];
        low <= {lh,12'd0}+{13'd0,ll};
        high <= {hh,12'd0}+{13'd0,hl};
        product <= {high,12'd0}+{13'd0,low};
    end
endmodule
