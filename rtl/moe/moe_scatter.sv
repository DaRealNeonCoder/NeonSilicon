// One FP32 destination per (stream, channel). Supply results in dispatcher
// order. A first contribution overwrites stale state without clearing SRAM.
`default_nettype none
module moe_scatter #(parameter int WIDTH=1) (
    input logic clk,rst_n,
    input logic scatter_valid,
    input logic [6:0] scatter_stream,
    input logic [11:0] scatter_channel,
    input logic scatter_first,
    input logic [31:0] scatter_prob,
    input logic [WIDTH*32-1:0] scatter_value,
    output logic sum_valid,
    output logic [WIDTH*32-1:0] sum_value,
    output logic [18:0] sum_addr
);
    // The issuer streams distinct, aligned destinations and drains the pipe
    // before advancing the group. Thus no pending write can alias a read.
    localparam int SHIFT=$clog2(WIDTH);
    logic [18:0] addr[6];
    always_ff @(posedge clk) begin
        addr[0]<={scatter_stream,scatter_channel};
        for (int i=1;i<6;i++) addr[i]<=addr[i-1];
    end
    assign sum_addr=addr[5];
    for (genvar i=0;i<WIDTH;i++) begin : bank
        logic [31:0] sums[524288/WIDTH],prior[4],weighted;
        logic mul_valid,add_valid;
        always_ff @(posedge clk) begin
            if (scatter_valid)
                prior[0]<=scatter_first ? 0 : sums[{scatter_stream,scatter_channel[11:SHIFT]}];
            for (int j=1;j<4;j++) prior[j]<=prior[j-1];
            if (add_valid) sums[sum_addr[18:SHIFT]]<=sum_value[i*32+:32];
        end
        rmsnorm_scale_pipe mul(.clk,.rst_n,.in_valid(scatter_valid),
            .x_in(scatter_value[i*32+:32]),.w_in(scatter_prob),
            .inv_rms(32'h3f800000),.out_valid(mul_valid),.out(weighted));
        vec_add_fp32 #(.PIPE_STAGES(2)) add(.clk,.rst_n,.in_valid(mul_valid),
            .in_ready(),.in_last(1'b0),.a(prior[3]),.b(weighted),.out_valid(add_valid),
            .out_ready(1'b1),.out_last(),.y(sum_value[i*32+:32]));
        if (i==0) begin : control
            assign sum_valid=add_valid;
        end
    end
endmodule
`default_nettype wire
