// Align two Q16 trig products, retaining the lost tail for subtraction
// and final RNE. The sign pair is {sign(a),sign(b)}.
module glm54_rope_sum (
    input logic clk,
    input logic [39:0] a,b,
    input logic [7:0] ea,eb,
    input logic [1:0] signs,
    output logic [31:0] y
);
    wire swap = a==0 || (b!=0 && ea<eb);
    logic [39:0] large_p, small_p;
    logic [7:0] distance, base [1:6];
    logic [1:0] polarity, pol2;
    logic [6:0] special;
    logic [43:0] x,y_aligned;
    logic sticky;
    wire [87:0] aligned = {small_p,48'b0} >> distance;
    logic [43:0] left, right;
    logic subtract, borrow;
    logic [4:0] negative, tail;
    logic [22:0] low, high;
    logic [44:0] sum, saved, normalized;
    logic [5:0] shift;
    logic signed [9:0] exponent;
    function automatic logic [5:0] clz(input logic [44:0] v);
        logic [5:0] n;
        n = 0;
        for (int i=5; i>=0; i--) begin
            if ((v >> (45-(1<<i))) == 0) begin
                n[i] = 1;
                v = v << (1<<i);
            end
        end
        clz = n;
    endfunction
    wire increment = normalized[20] && (normalized[21] || |normalized[19:0] || tail[4]);
    wire [24:0] rounded = {1'b0,normalized[44:21]} + {24'd0,increment};
    wire signed [9:0] adjusted = exponent+$signed({9'd0,rounded[24]});
    always_ff @(posedge clk) begin
        // 1. Zero products do not determine the common exponent.
        special <= {special[5:0],(ea==255 || eb==255)};
        base[1] <= swap ? eb : ea;
        for (int i=2; i<=6; i++) base[i] <= base[i-1];
        distance <= swap ? eb-ea : ea-eb;
        polarity <= swap ? {signs[0],signs[1]} : signs;
        large_p <= swap ? b : a;
        small_p <= swap ? a : b;
        // 2. Align and 3. order by magnitude.
        x <= {large_p,4'b0};
        y_aligned <= aligned[87:44];
        sticky <= |aligned[43:0] || (distance>=44 && |small_p);
        pol2 <= polarity;
        left <= x>=y_aligned ? x : y_aligned;
        right <= x>=y_aligned ? y_aligned : x;
        subtract <= ^pol2;
        borrow <= sticky && x>y_aligned;
        negative <= {negative[3:0],x>=y_aligned ? pol2[1] : pol2[0]};
        tail <= {tail[3:0],sticky};
        // 4-5. Two's complement subtraction with a sticky borrow.
        low <= {1'b0,left[21:0]}+{1'b0,right[21:0]^{22{subtract}}}+
               {22'd0,(subtract && !borrow)};
        high <= {1'b0,left[43:22]}+({1'b0,right[43:22]}^{23{subtract}});
        sum <= {high+{22'd0,low[22]},low[21:0]};
        // 6-7. Normalize to bit 44. 8. Round, flush and pack.
        saved <= sum;
        shift <= clz(sum);
        normalized <= saved << shift;
        exponent <= $signed({2'b0,base[6]}) + 10'sd1 - $signed({4'd0,shift});
        if (special[6]) y <= 32'h7fc00000;
        else if (normalized==0 || adjusted<=0) y <= 0;
        else if (adjusted>=255) y <= 32'h7fc00000;
        else y <= {negative[4],adjusted[7:0],rounded[24] ? rounded[23:1] : rounded[22:0]};
    end
endmodule
