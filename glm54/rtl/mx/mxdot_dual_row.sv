// Exact block dot = signed(sum_o) * 2**signed(exp_o). No FP32 rounding.
// Both modes take MXFP8 activations. In FP4 mode the weight payload
// occupies bits 127:0 with the common scale still in bits 263:256.
module mxdot_dual_row (
    input logic clk, rst, valid_i, fp8_i,
    input logic [263:0] act_i, weight_i,
    output logic valid_o, nan_o,
    output logic signed [41:0] sum_o,
    output logic signed [9:0] exp_o
);
    localparam int LAST = 15;
    logic [LAST:0] valid;
    logic signed [9:0] exponent [0:LAST];
    logic [31:0] invalid;
    logic [LAST:0] poison;
    always_ff @(posedge clk) begin
        valid <= rst ? '0 : {valid[LAST-1:0],valid_i};
        exponent[0] <= $signed({2'b0,act_i[263:256]}) +
                       $signed({2'b0,weight_i[263:256]}) - 10'sd272;
        for (int i = 1; i <= LAST; i++) exponent[i] <= exponent[i-1];
        poison[0] <= (&act_i[263:256]) || (&weight_i[263:256]);
        poison[1] <= poison[0] || (|invalid);
        poison[LAST:2] <= poison[LAST-1:1];
    end
    assign valid_o = valid[LAST];
    assign exp_o = exponent[LAST];
    assign nan_o = poison[LAST];

    // Products are integers in units of 2^-18. A lane needs 37 signed
    // bits, and each registered pairwise reduction adds one guard bit.
    logic signed [36:0] product [0:31];
    for (genvar k = 0; k < 32; k++) begin : g_mul
        wire [7:0] a = act_i[8*k +: 8];
        wire [7:0] b = weight_i[8*k +: 8];
        wire [3:0] w = weight_i[4*k +: 4];
        wire [7:0] m8;
        wire signed [5:0] e8;
        wire neg8, nan8;
        wire signed [8:0] p4;
        e4m3_mul mul8(.a(a), .b(b), .sign(neg8), .nan(nan8), .mant(m8), .exponent(e8));
        e2m1_mul #(.W(5)) mul4(.a({1'b0, |a[6:3], a[2:0]}), .w({1'b0,w[2:0]}), .p2(p4));

        logic [7:0] mant8, mant4, mant;
        logic [4:0] shift8, shift4, shift;
        logic neg_a, neg_b, mode, neg, neg_lo, neg_hi;
        logic [10:0] lo;
        logic [35:0] magnitude;
        logic [2:0] hi_shift;
        logic [18:0] neg_low, upper;
        always_ff @(posedge clk) begin
            invalid[k] <= fp8_i ? nan8 : &a[6:0];
            mant8 <= m8;
            mant4 <= p4[7:0];
            shift8 <= 5'(e8 + 6'sd18);
            shift4 <= (|a[6:3] ? {1'b0,a[6:3]} : 5'd1) + 5'd7;
            neg_a <= neg8;
            neg_b <= a[7] ^ w[3] ^ p4[8];
            mode <= fp8_i;
            mant <= mode ? mant8 : mant4;
            shift <= mode ? shift8 : shift4;
            neg <= mode ? neg_a : neg_b;

            lo <= {3'b0,mant} << shift[1:0];
            hi_shift <= shift[4:2];
            neg_lo <= neg;
            magnitude <= 36'({25'b0,lo} << {hi_shift,2'b0});
            neg_hi <= neg_lo;
            neg_low <= {1'b0, magnitude[17:0] ^ {18{neg_hi}}} + {18'd0,neg_hi};
            upper <= {1'b0,magnitude[35:18]} ^ {19{neg_hi}};
            product[k] <= $signed({upper + {18'd0,neg_low[18]}, neg_low[17:0]});
        end
    end

    for (genvar level = 1; level <= 5; level++) begin : g_level
        logic signed [36+level:0] partial [0:(32 >> level)-1];
        for (genvar j = 0; j < (32 >> level); j++) begin : g_add
            localparam int W = 37 + level;
            localparam int L = W/2;
            wire signed [W-2:0] left, right;
            if (level == 1) begin : g_leaf
                assign left = product[2*j];
                assign right = product[2*j+1];
            end else begin : g_branch
                assign left = g_level[level-1].partial[2*j];
                assign right = g_level[level-1].partial[2*j+1];
            end
            // Compute both halves concurrently, then propagate one carry.
            logic [L:0] low;
            logic [W-L-1:0] high;
            always_ff @(posedge clk) begin
                low <= left[L-1:0] + right[L-1:0];
                high <= {left[W-2],left[W-2:L]} + {right[W-2],right[W-2:L]};
                partial[j] <= $signed({high + {{(W-L-1){1'b0}},low[L]}, low[L-1:0]});
            end
        end
    end
    assign sum_o = g_level[5].partial[0];
endmodule
