`default_nettype none
module grid_multicast_fv #(parameter int C=2) (
    input wire clk, rst_n, req_ready,
    input wire [C-1:0] valid,
    input wire [38*C-1:0] addr
);
    wire [C-1:0] ready;
    wire req_valid, mismatch;
    wire [37:0] req_addr;
    grid_multicast #(.C(C)) dut (.*);

    // Compare neighbors independently of the selected downstream address.
    wire [C-2:0] differ;
    for (genvar i=1; i<C; i++) begin
        assign differ[i-1] = addr[38*i+:38] != addr[38*(i-1)+:38];
    end
    wire conflict = (&valid) && (|differ);
    wire fire = req_valid && req_ready;
    logic past_valid = 0;
    always @(posedge clk) begin
        past_valid <= 1;
        if (!past_valid) assume(!rst_n);
        else begin
            // Reset clears the fault synchronously. No restrictions on
            // arrivals, even after an error or while the sink is stalled.
            assert(mismatch == $past(rst_n && (mismatch || conflict)));
            assert(req_valid == ((&valid) && !conflict && !mismatch));
            for (int i=0; i<C; i++) begin
                assert(ready[i] == fire);
                assert((valid[i] && ready[i]) == fire);
                if (req_valid) assert(req_addr == addr[38*i+:38]);
            end

            // This join has no data register. Stall stability depends on
            // the producers retaining their offers until accepted.
            if (rst_n && $past(rst_n && req_valid && !req_ready)
                && (&valid) && addr == $past(addr)) begin
                assert(req_valid && req_addr == $past(req_addr));
                cover(fire);
            end
            cover(rst_n && fire && $past(rst_n && fire) && req_addr != $past(req_addr));
            cover(rst_n && fire && $past(rst_n && (|valid) && !(&valid)) && addr == $past(addr));
            cover(rst_n && mismatch && (&valid) && !(|differ) && req_ready);
            cover(rst_n && fire && $past(past_valid && !rst_n && mismatch));
        end
    end
endmodule
`default_nettype wire
