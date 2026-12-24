// Fixed-rate companion to act_quant_mxfp8. Synchronous valid flush.
// An input sampled at edge n is visible after edge n+11.
module act_quant_mxfp8_pipe #(
    parameter bit ASYNC_RESET = 0
) (
    input logic clk, rst, valid_i,
    input logic [1023:0] lanes,
    output logic valid_o,
    output logic [263:0] block_o
);
    logic [11:0] valid;
    if (ASYNC_RESET) begin : g_async
        always_ff @(posedge clk or posedge rst) begin
            if (rst) valid <= 0;
            else valid <= {valid[10:0],valid_i};
        end
    end else begin : g_sync
        always_ff @(posedge clk)
            valid <= rst ? '0 : {valid[10:0], valid_i};
    end
    assign valid_o = valid[11];

    // One comparison per stage. Normalize each lane in parallel with
    // the reduction so tiny binary32 inputs don't extend the scale path.
    for (genvar l = 0; l <= 5; l++) begin : g_level
        logic [7:0] peak [0:(32 >> l)-1];
        for (genvar k = 0; k < (32 >> l); k++) begin : g_pair
            if (l == 0) begin : g_leaf
                always_ff @(posedge clk) peak[k] <= lanes[32*k+23 +: 8];
            end else begin : g_max
                wire [7:0] a = g_level[l-1].peak[2*k];
                wire [7:0] b = g_level[l-1].peak[2*k+1];
                always_ff @(posedge clk) peak[k] <= a > b ? a : b;
            end
        end
    end
    wire [7:0] peak_exp = g_level[5].peak[0];
    logic [7:0] scale [6:11];
    always_ff @(posedge clk) begin
        scale[6] <= (&peak_exp) ? 8'hff : peak_exp > 8 ? peak_exp - 8'd8 : 8'd0;
        for (int i = 7; i <= 11; i++) scale[i] <= scale[i-1];
    end
    logic [255:0] payload;
    assign block_o = {scale[11],payload};

    for (genvar k = 0; k < 32; k++) begin : g_lane
        wire [31:0] x = lanes[32*k +: 32];
        logic [10:0] sign;
        logic [23:0] sig [0:5];
        logic signed [9:0] exp [0:6];
        always_ff @(posedge clk) begin
            sign <= {sign[9:0],x[31]};
            sig[0] <= {|x[30:23],x[22:0]};
            exp[0] <= $signed({2'b0, (|x[30:23] ? x[30:23] : 8'd1)}) + 10'sd7;
        end
        for (genvar l = 0; l < 5; l++) begin : g_norm
            localparam int N = 16 >> l;
            wire move = !(|sig[l][23 -: N]);
            always_ff @(posedge clk) begin
                sig[l+1] <= move ? sig[l] << N : sig[l];
                exp[l+1] <= move ? exp[l] - 10'(N) : exp[l];
            end
        end

        // Retain the hidden bit, three fraction bits, guard and sticky.
        logic [5:0] compact [6:8];
        logic signed [9:0] e;
        logic [3:0] biased, biased_d;
        logic [2:0] amount;
        logic tiny, tiny_d;
        logic [3:0] aligned;
        logic sticky;
        logic [7:0] rounded;
        always_ff @(posedge clk) begin
            exp[6] <= exp[5];
            compact[6] <= {sig[5][23:19], |sig[5][18:0]};
            compact[7] <= compact[6];
            e <= exp[6] - $signed({2'b0, scale[6]});
            compact[8] <= compact[7];
            biased <= e > 0 ? e[3:0] : 0;
            amount <= e > 0 ? 0 : 3'd1 - e[2:0];
            tiny <= e < -3;

            biased_d <= biased;
            tiny_d <= tiny;
            aligned <= 4'(compact[8][5:1] >> amount);
            case (amount)
                0: sticky <= compact[8][0];
                1: sticky <= |compact[8][1:0];
                2: sticky <= |compact[8][2:0];
                3: sticky <= |compact[8][3:0];
                default: sticky <= |compact[8][4:0];
            endcase
            rounded <= tiny_d ? 0 : {1'b0, biased_d, aligned[3:1]} +
                       {7'd0, (aligned[0] && (sticky || aligned[1]))};
            payload[8*k +: 8] <= (&scale[10]) ? 8'h7f :
                {sign[10], rounded > 126 ? 7'd126 : rounded[6:0]};
        end
    end
endmodule
