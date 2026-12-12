// One quarter of a 17,408-byte projection stripe. The 17 banks read
// in parallel. Program one 256-byte bank word per cycle before inference.
`default_nettype none
module grid_weight_sram #(
    parameter int STACK=0, STRIPES=662076
) (
    input logic clk,rst_n,
    input logic load,
    input logic [19:0] load_stripe,
    input logic [4:0] load_bank,
    input logic [2047:0] load_data,
    input logic req_valid,
    output logic req_ready,
    input logic [37:0] req_addr,
    output logic rsp_valid,
    output logic [34815:0] rsp_data,
    output logic fault
);
    localparam int AW=$clog2(STRIPES);
    wire [37:0] index=req_addr/38'd17408;
    wire bad=index>=38'(STRIPES) || req_addr%38'd17408!=38'(STACK*4352);
    assign req_ready=rst_n && !fault && !load && !bad;
    wire read=req_valid && req_ready;
    wire bad_load=load_bank>=17 || load_stripe>=20'(STRIPES);
    always_ff @(posedge clk) begin
        if (!rst_n) begin fault<=0; rsp_valid<=0; end
        else begin
            rsp_valid<=read;
            if ((req_valid && bad) || (load && bad_load)) fault<=1;
        end
    end
    for (genvar p=0;p<17;p++) begin : bank
        logic [2047:0] ram[STRIPES];
        always_ff @(posedge clk) begin
            if (load && !bad_load && load_bank==p)
                ram[load_stripe[AW-1:0]]<=load_data;
            else if (read)
                rsp_data[2048*p+:2048]<=ram[index[AW-1:0]];
        end
    end
endmodule
`default_nettype wire
