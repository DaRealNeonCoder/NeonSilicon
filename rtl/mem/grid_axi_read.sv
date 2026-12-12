// One logical HBM stack, striped over PORTS independent read-only AXI ports.
// Each accepted logical request covers PORTS consecutive 256-byte fragments.
// Each physical port holds its own fragment, using the same aligned local
// address on all ports. Single ID, ordered returns. No write channels.
`default_nettype none
module grid_axi_read #(
    parameter int PORTS=17, DATA_W=512,
    localparam int BEATS=2048/DATA_W
) (
    input logic clk,rst_n,
    input logic req_valid,
    output logic req_ready,
    input logic [37:0] req_addr, // byte offset of stripe in logical memory
    output logic rsp_valid,
    output logic [PORTS*2048-1:0] rsp_data,
    output logic [PORTS-1:0] arvalid,
    input logic [PORTS-1:0] arready,
    output logic [37:0] araddr,
    output logic [7:0] arlen,
    output logic [2:0] arsize,
    output logic [1:0] arburst,
    input logic [PORTS-1:0] rvalid,rlast,
    input logic [PORTS*2-1:0] rresp,
    output logic [PORTS-1:0] rready,
    input logic [PORTS*DATA_W-1:0] rdata,
    output logic fault
);
    // req_addr comes from a 4-stack interleaver. Strip the stack index.
    localparam int STRIPE=4*PORTS*256;
    logic [PORTS-1:0] sent,full,err;
    assign araddr=(req_addr/38'(STRIPE))<<8;
    assign arburst=2'b01;
    assign arlen=8'(BEATS-1);
    assign arsize=3'($clog2(DATA_W/8));
    assign arvalid={PORTS{req_valid}} & ~sent;
    assign req_ready=&(sent|arready);
    assign rsp_valid=&full;
    assign rready=~full | {PORTS{rsp_valid}};
    always_ff @(posedge clk) begin
        if (!rst_n) begin sent<=0; fault<=0; end
        else begin
            if (req_ready) sent<=0;
            else sent<=sent|(arvalid & arready);
            if (|err) fault<=1;
        end
    end
    for (genvar p=0;p<PORTS;p++) begin : port
        logic [$clog2(BEATS)-1:0] ptr;
        logic [2047:0] fragment;
        assign rsp_data[p*2048+:2048]=fragment;
        wire fire=rvalid[p] && rready[p];
        assign err[p]=fire && (rresp[p*2+:2]!=0 || rlast[p]!=(&ptr));
        always_ff @(posedge clk) begin
            if (!rst_n) begin ptr<=0; full[p]<=0; end
            else begin
                if (rsp_valid) full[p]<=0;
                if (fire) begin
                    fragment[int'(ptr)*DATA_W+:DATA_W]<=rdata[p*DATA_W+:DATA_W];
                    ptr<=ptr+1'b1;
                    if (&ptr) full[p]<=1;
                end
            end
        end
    end
endmodule
`default_nettype wire
