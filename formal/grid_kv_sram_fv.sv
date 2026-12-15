`default_nettype none
module grid_kv_sram_fv (
    input wire clk,
    input wire rst_n,
    input wire lookup_valid,
    input wire store,
    input wire [1:0] engine,
    input wire [8191:0] kv_out,
    input wire lookup_hit,
    input wire [37:0] kv_byte_offset,
    input wire [3:0][7:0] ready
);
    localparam int ENGINES = 4;
    localparam int PAGES = -1023;
    localparam int DEPTH = (PAGES + 128 * 8) * 12 * 16;
    localparam int AW = $clog2(DEPTH);

    wire lookup_stall;
    wire [ENGINES-1:0][7:0] valid;
    wire [4095:0] keys, values;

    grid_kv_sram #(.ENGINES(ENGINES), .PAGES(PAGES)) dut (
        .clk, .rst_n,
        .lookup_valid, .store, .engine, .kv_out,
        .lookup_stall, .lookup_hit, .kv_byte_offset,
        .ready, .valid, .keys, .values
    );

    wire [AW-1:0] row = kv_byte_offset[10+:AW];
    logic f_wr_known = 1'b0;
    logic f_wr = 1'b0;
    logic [8191:0] f_payload = 8192'd0;
    wire f_read = f_wr_known && lookup_hit && !f_wr;

    logic f_consume;
    logic [2:0] f_valid_cnt;
    always_comb begin
        f_consume = 1'b0;
        f_valid_cnt = 3'd0;
        for (int e = 0; e < ENGINES; e++) begin
            if (valid[e] == 8'hff) begin
                f_valid_cnt += 3'd1;
                if (ready[e] == 8'hff)
                    f_consume = 1'b1;
            end
        end
    end

    // Symbolic target row (head 0; all 8 heads are identical generate instances).
    (* anyconst *) logic [AW-1:0] f_row;
    logic f_ram_valid = 1'b0;
    logic [1023:0] f_ram_data = 1024'd0;
    logic f_out_valid = 1'b0;
    logic [1023:0] f_out_data = 1024'd0;

    wire [1023:0] f_write_word = {f_payload[4096 +: 512], f_payload[0 +: 512]};
    wire [1023:0] f_out_word = {values[0 +: 512], keys[0 +: 512]};

    logic f_past_valid = 1'b0;

    always @(posedge clk) begin
        f_past_valid <= 1'b1;
        if (!f_past_valid)
            assume(!rst_n);

        // Property 1: KV isolation (each valid[e] is 8'h00 or 8'hff, at most one active).
        for (int e = 0; e < ENGINES; e++)
            assert(valid[e] == 8'h00 || valid[e] == 8'hff);
        assert(f_valid_cnt <= 3'd1);

        // Property 3: Reset contract.
        if (f_past_valid && $past(!rst_n)) begin
            assert(valid == '0);
            assert(lookup_stall == 1'b0);
        end

        // Property 2: Stall & output stability while pending and unconsumed.
        for (int e = 0; e < ENGINES; e++) begin
            if (valid[e] == 8'hff && ready[e] != 8'hff && f_read)
                assert(lookup_stall);
        end
        if (f_past_valid && rst_n && $past(rst_n)) begin
            for (int e = 0; e < ENGINES; e++) begin
                if ($past(valid[e] == 8'hff && ready[e] != 8'hff)) begin
                    assert(valid[e] == 8'hff);
                    assert(keys == $past(keys));
                    assert(values == $past(values));
                    if ($past(f_read))
                        assert($past(lookup_stall));
                end
            end
        end

        // Property 4: Write-to-read data integrity invariant & check.
        if (f_out_valid) begin
            assert(valid != '0);
            assert(f_out_word == f_out_data);
        end

        // Update symbolic RAM model (RAM writes occur regardless of rst_n).
        if (f_wr_known && lookup_hit && f_wr && row == f_row) begin
            f_ram_valid <= 1'b1;
            f_ram_data <= f_write_word;
        end
        if (rst_n && !lookup_stall && lookup_valid) begin
            f_wr_known <= 1'b1;
            f_wr <= store;
            if (store)
                f_payload <= kv_out;
        end

        // Update pending output model.
        if (!rst_n) begin
            f_out_valid <= 1'b0;
        end else begin
            if (f_read && !lookup_stall) begin
                if (row == f_row && f_ram_valid) begin
                    f_out_valid <= 1'b1;
                    f_out_data <= f_ram_data;
                end else begin
                    f_out_valid <= 1'b0;
                end
            end else if (f_consume) begin
                f_out_valid <= 1'b0;
            end
        end

        // Cover properties.
        if (rst_n) begin
            cover(lookup_stall == 1'b1);
            cover(f_consume && f_read && !lookup_stall);
            cover(f_out_valid && (valid != '0) && (keys != '0) && (values != '0));
        end
    end
endmodule
`default_nettype wire
