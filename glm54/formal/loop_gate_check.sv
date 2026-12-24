module loop_gate_check(input logic clk, rst_n, in_valid, in_last, out_ready,
                       input logic [31:0] x,h,beta);
    wire in_ready, out_valid, out_last;
    wire [31:0] y;
    loop_gate_unit dut(.*);
    wire push = in_valid && in_ready;
    wire pop = out_valid && out_ready;
    logic [20:0] occupied, tags;
    initial assume(!rst_n);
    always @(posedge clk) begin
        if (!rst_n) begin
            occupied <= 0;
            assert(!out_valid);
        end else begin
            assert(out_valid == occupied[20]);
            assert(in_ready == (!occupied[20] || out_ready));
            if (out_valid) assert(out_last == tags[20]);
            if (!$initstate && $past(rst_n && out_valid && !out_ready)) begin
                assert(out_valid);
                assert($stable(out_last));
                assert($stable(y));
            end
            if (!occupied[20] || pop) begin
                occupied <= {occupied[19:0],push};
                tags <= {tags[19:0],in_last};
            end
            cover(&occupied && push && pop);
            cover(out_valid && out_last && !out_ready);
            cover(!$initstate && $past(out_valid && !out_ready) && pop);
        end
    end
endmodule
