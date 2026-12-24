// Seven lockstep stages of binary32 addition for the progressive gate.
// Follows vec_add_fp32's magnitude ordering, sticky alignment and RNE.
module loop_add_pipe (
    input logic clk, advance,
    input logic [31:0] a, b,
    output logic [31:0] y
);
    localparam logic [30:0] INF = 31'h7f800000;
    logic [31:0] special [0:5];
    logic [5:0] bypass;
    logic [4:0] sign;
    logic [31:0] big, small_op;
    logic [23:0] large_m, small_m;
    logic [7:0] distance;
    logic subtract, sub_d;
    logic [7:0] exp2, exp3, exp4;
    logic [26:0] lhs, rhs;
    logic [27:0] total;
    logic [4:0] amount;
    logic [26:0] fraction, norm;
    logic [8:0] exp5, exp6;
    logic cancel5, cancel6;

    function automatic logic [4:0] clz(input logic [26:0] v);
        logic [4:0] n;
        n = 0;
        for (int i=4; i>=0; i--) begin
            if ((v >> (27-(1<<i))) == 0) begin
                n[i] = 1;
                v = v << (1<<i);
            end
        end
        clz = n;
    endfunction

    wire [7:0] eb = big[30:23] == 0 ? 8'd1 : big[30:23];
    wire [7:0] es = small_op[30:23] == 0 ? 8'd1 : small_op[30:23];
    wire [50:0] aligned = {small_m,27'd0} >> distance;
    wire [4:0] leading = clz(total[26:0]);
    wire [4:0] shift = exp4 > {3'd0,leading} ? leading : exp4[4:0]-1'b1;
    wire [24:0] rounded = {1'b0,norm[26:3]} +
                           {24'd0,(norm[2] && (norm[3] || |norm[1:0]))};
    wire [8:0] adjusted = exp6 + {8'd0,rounded[24]};

    always_ff @(posedge clk) begin
        if (advance) begin
            // 1. Raw absolute bit patterns order all finite magnitudes.
            {big,small_op} <= a[30:0] >= b[30:0] ? {a,b} : {b,a};
            bypass <= {bypass[4:0],(a[30:0]>=INF || b[30:0]>=INF ||
                       (a[30:0]==0 && b[30:0]==0))};
            if (a[30:0]>INF || b[30:0]>INF ||
                (a[30:0]==INF && b[30:0]==INF && a[31]!=b[31]))
                special[0] <= 32'h7fc00000;
            else if (a[30:0]==INF) special[0] <= a;
            else if (b[30:0]==INF) special[0] <= b;
            else special[0] <= {a[31] & b[31],31'd0};
            for (int i=1; i<6; i++) special[i] <= special[i-1];

            // 2. Decode the larger operand and compute alignment distance.
            sign <= {sign[3:0],big[31]};
            subtract <= big[31] ^ small_op[31];
            exp2 <= eb;
            distance <= eb-es;
            large_m <= {|big[30:23],big[22:0]};
            small_m <= {|small_op[30:23],small_op[22:0]};

            // 3. Shifts past the entire extended operand still leave sticky.
            exp3 <= exp2;
            sub_d <= subtract;
            lhs <= {large_m,3'd0};
            rhs <= {aligned[50:25],(|aligned[24:0] || (distance>=27 && |small_m))};

            // 4. Ordered add/subtract. Equal nonzero opposites yield +0.
            exp4 <= exp3;
            total <= sub_d ? {1'b0,lhs}-{1'b0,rhs} : {1'b0,lhs}+{1'b0,rhs};

            // 5. Limit the left shift at the subnormal boundary.
            cancel5 <= total == 0;
            fraction <= total[27] ? {total[27:2],|total[1:0]} : total[26:0];
            amount <= total[27] ? 0 : shift;
            exp5 <= total[27] ? {1'b0,exp4}+1'b1 : {1'b0,exp4}-{4'd0,shift};

            // 6. Normalize. 7. Round and pack, including subnormal carry.
            norm <= fraction << amount;
            exp6 <= exp5;
            cancel6 <= cancel5;
            if (bypass[5]) y <= special[5];
            else if (cancel6) y <= 0;
            else if (adjusted >= 255) y <= {sign[4],INF};
            else y <= {sign[4], (|rounded[24:23] ? adjusted[7:0] : 8'd0), rounded[22:0]};
        end
    end
endmodule
