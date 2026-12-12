// Both DMA readers reserve space for the same stripe before issuing one
// HBM read. Responses can then be broadcast without a second credit check.
`default_nettype none
module grid_multicast #(parameter int C=2) (
    input logic clk,rst_n,
    input logic [C-1:0] valid,
    input logic [38*C-1:0] addr,
    output logic [C-1:0] ready,
    output logic req_valid,
    output logic [37:0] req_addr,
    input logic req_ready,
    output logic mismatch
);
    assign req_addr=addr[37:0];
    wire same=addr=={C{req_addr}};
    assign req_valid=(&valid) && same && !mismatch;
    assign ready={C{req_valid && req_ready}};
    always_ff @(posedge clk) begin
        if (!rst_n) mismatch<=0;
        else if ((&valid) && !same) mismatch<=1;
    end
endmodule
`default_nettype wire
