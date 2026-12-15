`default_nettype none
module grid_axi_read_fv (
    input wire clk,
    input wire rst_n,
    input wire req_valid,
    input wire [37:0] req_addr,
    input wire [1:0] arready,
    input wire [1:0] rvalid,
    input wire [1:0] rlast,
    input wire [3:0] rresp,
    input wire [2*512-1:0] rdata
);
    localparam int PORTS = 2;
    localparam int DATA_W = 512;
    localparam int BEATS = 2048 / DATA_W;
    localparam int STRIPE = 4 * PORTS * 256;

    wire req_ready;
    wire rsp_valid;
    wire [PORTS*2048-1:0] rsp_data;
    wire [PORTS-1:0] arvalid;
    wire [37:0] araddr;
    wire [7:0] arlen;
    wire [2:0] arsize;
    wire [1:0] arburst;
    wire [PORTS-1:0] rready;
    wire fault;

    grid_axi_read #(.PORTS(PORTS), .DATA_W(DATA_W)) dut (
        .clk, .rst_n,
        .req_valid, .req_ready, .req_addr,
        .rsp_valid, .rsp_data,
        .arvalid, .arready, .araddr, .arlen, .arsize, .arburst,
        .rvalid, .rlast, .rresp, .rready, .rdata,
        .fault
    );

    logic f_past_valid = 1'b0;
    logic f_rst_seen = 1'b0;
    logic f_saw_fault = 1'b0;
    logic f_saw_fault_reset = 1'b0;
    wire [PORTS-1:0] f_bad_beat;

    always @(posedge clk) begin
        f_past_valid <= 1'b1;
        if (!f_past_valid)
            assume(!rst_n);
        if (!rst_n)
            f_rst_seen <= 1'b1;

        if (rst_n && fault)
            f_saw_fault <= 1'b1;
        if (!rst_n && f_saw_fault)
            f_saw_fault_reset <= 1'b1;

        // Producer stability contract while stalled.
        if (f_past_valid && rst_n && $past(rst_n && req_valid && !req_ready)) begin
            assume(req_valid);
            assume(req_addr == $past(req_addr));
        end

        // 1. Static AXI burst geometry and striped address mapping.
        assert(arburst == 2'b01);
        assert(arlen == 8'(BEATS - 1));
        assert(arsize == 3'($clog2(DATA_W / 8)));
        assert(araddr == (req_addr / 38'(STRIPE)) << 8);

        // 3. req_ready condition and sent clearing on req_ready.
        assert(req_ready == (&(dut.sent | arready)));
        if (f_past_valid && $past(req_ready))
            assert(dut.sent == {PORTS{1'b0}});

        // 4. rsp_valid iff all ports are full.
        assert(rsp_valid == (&dut.full));

        // 5. Sticky fault and single-cycle assertion on malformed R beat.
        if (f_past_valid && $past(rst_n && fault))
            assert(fault);
        if (f_past_valid && $past(rst_n && (|f_bad_beat)))
            assert(fault);

        // 6. Synchronous reset clears fault and rsp_valid.
        if (f_past_valid && $past(!rst_n)) begin
            assert(!fault);
            assert(!rsp_valid);
        end

        // Cover properties.
        cover(rst_n && req_valid && req_ready && dut.sent[0] && !dut.sent[1]);
        cover(rst_n && rsp_valid && !fault);
        cover(rst_n && !fault && f_saw_fault_reset);
    end

    for (genvar p = 0; p < PORTS; p++) begin : fv_port
        logic [2:0] f_beats = 3'd0;
        wire r_fire = rvalid[p] && rready[p];
        assign f_bad_beat[p] = r_fire && ((rresp[p*2+:2] != 2'b00) || (rlast[p] != (&dut.port[p].ptr)));

        always @(posedge clk) begin
            if (!rst_n)
                f_beats <= 3'd0;
            else
                f_beats <= (rsp_valid ? 3'd0 : f_beats) + 3'(r_fire);

            // 2. No duplicate AR for the same logical request.
            if (dut.sent[p])
                assert(!arvalid[p]);

            // 4. rready and completed-beat tracking per port.
            assert(rready[p] == (!dut.full[p] || rsp_valid));
            if (f_rst_seen) begin
                assert(f_beats <= 3'(BEATS));
                assert(dut.full[p] == (f_beats == 3'(BEATS)));
                if (dut.full[p])
                    assert(dut.port[p].ptr == 2'd0);
                else
                    assert(f_beats == {1'b0, dut.port[p].ptr});
                if (rsp_valid)
                    assert(f_beats == 3'(BEATS));
            end
        end
    end
endmodule
`default_nettype wire
