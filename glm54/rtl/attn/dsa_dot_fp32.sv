// Six-stage conversion of the exact WP-1.2 product sum to binary32.
// Preserve gradual underflow here. The later weight multiplier uses FTZ.
module dsa_dot_fp32 (
    input logic clk, nan_i,
    input logic signed [41:0] sum_i,
    input logic signed [9:0] exp_i,
    output logic [31:0] y
);
    function automatic logic [5:0] clz(input logic [41:0] v);
        logic [5:0] n;
        n = 0;
        for (int i=5; i>=0; i--) begin
            if ((v >> (42-(1<<i))) == 0) begin
                n[i] = 1;
                v = v << (1<<i);
            end
        end
        clz = n;
    endfunction

    logic [4:0] negative, invalid, zero;
    logic [41:0] mag, saved, normalized, delayed;
    logic [5:0] leading, shift;
    logic signed [9:0] e1,e2,biased;
    logic [8:0] e4,e5;
    logic [24:0] guard_mant;
    logic sticky;
    wire increment = guard_mant[0] && (guard_mant[1] || sticky);
    wire [24:0] rounded = {1'b0,guard_mant[24:1]} + {24'd0,increment};
    wire [8:0] adjusted = e5 + {8'd0,rounded[24]};

    always_ff @(posedge clk) begin
        negative <= {negative[3:0],sum_i[41]};
        invalid <= {invalid[3:0],nan_i};
        zero <= {zero[3:0],sum_i==0};
        mag <= sum_i[41] ? -sum_i : sum_i;
        e1 <= exp_i;
        saved <= mag;
        leading <= clz(mag);
        e2 <= e1 + 10'sd168;
        normalized <= saved << leading;
        biased <= e2 - $signed({4'd0,leading});
        // Keep 24 significand bits and one guard. For biased exponent
        // -23, the leading bit is itself the guard. Smaller values vanish.
        delayed <= normalized;
        shift <= biased>0 ? 6'd17 : biased < -23 ? 6'd42 : 6'd18-biased[5:0];
        e4 <= biased>0 ? biased[8:0] : 9'd1;
        guard_mant <= 25'(delayed >> shift);
        sticky <= |(delayed & ((42'd1 << shift)-1'b1));
        e5 <= e4;
        if (invalid[4]) y <= 32'h7fc00000;
        else if (zero[4]) y <= 0;
        else if (adjusted>=255) y <= {negative[4],31'h7f800000};
        else y <= {negative[4], (|rounded[24:23] ? adjusted[7:0] : 8'd0),rounded[22:0]};
    end
endmodule
