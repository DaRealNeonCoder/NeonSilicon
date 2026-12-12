// Four logical in-order HBM channels. A stripe contains ROWS MXFP4 blocks.
// Descriptors load alternating banks. The consumer can replay a complete
// bank for another token group without fetching its weights again.
`default_nettype none
module grid_hbm_dma #(
    parameter int ROWS=16, GROUPS=1,
    localparam int B=GROUPS==1 ? 8 : 10,
    localparam int W=ROWS*136/4
) (
    input logic clk,rst_n,
    input logic desc_valid,
    output logic desc_ready,
    input logic [37:0] desc_base,
    input logic [8:0] desc_blocks, // 1..256
    input logic [4:0] desc_layer,
    output logic [3:0] req_valid,
    input logic [3:0] req_ready,
    output logic [151:0] req_addr,
    input logic [3:0] rsp_valid,
    input logic [4*W-1:0] rsp_data,
    output logic weight_valid,
    input logic weight_ready,replay,
    output logic weight_last,
    output logic [4:0] weight_layer,
    output logic [4*W-1:0] weights
);
    logic [1:0] full;
    logic [B-1:0] last[2];
    wire [B:0] beats=(B+1)'(desc_blocks*GROUPS);
    logic [4:0] layer[2];
    logic fill,drain,busy;
    logic [B-1:0] index;
    logic [3:0] ready,done,completed;
    assign desc_ready=(&ready) && !busy && !full[fill] &&
                      desc_blocks>0 && desc_blocks<=256;
    wire launch=desc_valid && desc_ready;
    assign weight_valid=full[drain];
    assign weight_last=weight_valid && index==last[drain];
    assign weight_layer=layer[drain];
    for (genvar c=0;c<4;c++) begin : channel
        logic [W-1:0] ram[2**(B+1)];
        logic [B-1:0] ptr;
        logic valid;
        logic [W-1:0] data;
        weight_dma_burst #(.ADDR_W(38),.DATA_W(W),.COUNT_W(B+1),
                           .MAX_OUTSTANDING(ROWS>=1024 ? 64 : 16)) reader (
            .clk,.rst_n,.desc_valid(launch),.desc_ready(ready[c]),
            .desc_base_addr(desc_base+38'(c*W/8)),.desc_num_beats(beats),
            .desc_stride(16'(4*W/8)),.done(done[c]),.req_valid(req_valid[c]),
            .req_ready(req_ready[c]),.req_addr(req_addr[c*38+:38]),
            .rsp_valid(rsp_valid[c]),.rsp_rdata(rsp_data[c*W+:W]),
            .out_valid(valid),.out_ready(1'b1),.out_data(data),.out_last());
        always_ff @(posedge clk) begin
            if (launch) ptr<=0;
            else if (valid) begin
                ram[{fill,ptr}]<=data;
                ptr<=ptr+1'b1;
            end
        end
        assign weights[c*W+:W]=ram[{drain,index}];
    end
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            full<=0; fill<=0; drain<=0; busy<=0; index<=0; completed<=0;
        end else begin
            if (launch) begin
                busy<=1; completed<=0;
                last[fill]<=B'(beats-1'b1); layer[fill]<=desc_layer;
            end else if (busy) begin
                completed<=completed|done;
                if (&(completed|done)) begin
                    full[fill]<=1; fill<=~fill; busy<=0;
                end
            end
            if (weight_valid && weight_ready) begin
                index<=index+1'b1;
                if (weight_last) begin
                    index<=0;
                    if (!replay) begin full[drain]<=0; drain<=~drain; end
                end
            end
        end
    end
endmodule
`default_nettype wire
