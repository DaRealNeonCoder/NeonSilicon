`default_nettype none
module sync_fifo_fv #(
    parameter int DATA_W = 32,
    parameter int DEPTH  = 16
) (
    input wire              clk,
    input wire              rst_n,
    input wire              wr_valid,
    input wire [DATA_W-1:0] wr_data,
    input wire              rd_ready
);
    localparam int ADDR_W = (DEPTH > 1) ? $clog2(DEPTH) : 1;
    localparam int CNT_W  = $clog2(DEPTH + 1);

    // Two-contract symbolic address/data pair for strict FIFO ordering.
    (* anyconst *) logic [ADDR_W:0]   f_addr1;
    (* anyconst *) logic [ADDR_W:0]   f_addr2;
    (* anyconst *) logic [DATA_W-1:0] f_data1;
    (* anyconst *) logic [DATA_W-1:0] f_data2;

    wire              wr_ready;
    wire              rd_valid;
    wire [DATA_W-1:0] rd_data;
    wire [CNT_W-1:0]  count;
    wire [ADDR_W-1:0] dut_wr_ptr;
    wire [ADDR_W-1:0] dut_rd_ptr;
    wire [DATA_W-1:0] dut_mem1;
    wire [DATA_W-1:0] dut_mem2;
    wire              dut_full;
    wire              dut_empty;

    sync_fifo #(
        .DATA_W(DATA_W),
        .DEPTH (DEPTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_valid     (wr_valid),
        .wr_ready     (wr_ready),
        .wr_data      (wr_data),
        .rd_valid     (rd_valid),
        .rd_ready     (rd_ready),
        .rd_data      (rd_data),
        .count        (count),
        .fv_peek_addr1(f_addr1[ADDR_W-1:0]),
        .fv_peek_addr2(f_addr2[ADDR_W-1:0]),
        .fv_wr_ptr    (dut_wr_ptr),
        .fv_rd_ptr    (dut_rd_ptr),
        .fv_peek_data1(dut_mem1),
        .fv_peek_data2(dut_mem2),
        .fv_full      (dut_full),
        .fv_empty     (dut_empty)
    );

    wire wr_fire = wr_valid && wr_ready;
    wire rd_fire = rd_valid && rd_ready;

    logic [ADDR_W:0] f_wr_addr = '0;
    logic [ADDR_W:0] f_rd_addr = '0;
    logic            f_v1 = 1'b0;
    logic            f_v2 = 1'b0;

    logic f_past_valid   = 1'b0;
    logic f_saw_full     = 1'b0;
    logic f_saw_nonempty = 1'b0;
    logic f_wr_wrapped   = 1'b0;
    logic f_rd_wrapped   = 1'b0;

    wire [ADDR_W:0] f_diff_pair = f_addr2 - f_addr1;
    wire [ADDR_W:0] f_dist1     = f_addr1 - f_rd_addr;
    wire [ADDR_W:0] f_dist2     = f_addr2 - f_rd_addr;
    wire            f_in_fifo1  = (f_dist1 < (ADDR_W + 1)'(count));
    wire            f_in_fifo2  = (f_dist2 < (ADDR_W + 1)'(count));

    always @(posedge clk) begin
        f_past_valid <= 1'b1;

        if (!rst_n) begin
            f_wr_addr      <= '0;
            f_rd_addr      <= '0;
            f_v1           <= 1'b0;
            f_v2           <= 1'b0;
            f_saw_full     <= 1'b0;
            f_saw_nonempty <= 1'b0;
            f_wr_wrapped   <= 1'b0;
            f_rd_wrapped   <= 1'b0;
        end else begin
            if (wr_fire)
                f_wr_addr <= f_wr_addr + (ADDR_W + 1)'(1);
            if (rd_fire)
                f_rd_addr <= f_rd_addr + (ADDR_W + 1)'(1);

            if (wr_fire && f_wr_addr == f_addr1)
                f_v1 <= (wr_data == f_data1);
            else if (rd_fire && f_rd_addr == f_addr1)
                f_v1 <= 1'b0;

            if (wr_fire && f_wr_addr == f_addr2)
                f_v2 <= (wr_data == f_data2);
            else if (rd_fire && f_rd_addr == f_addr2)
                f_v2 <= 1'b0;

            if (count == CNT_W'(DEPTH))
                f_saw_full <= 1'b1;
            if (count != '0)
                f_saw_nonempty <= 1'b1;
            if (wr_fire && dut_wr_ptr == ADDR_W'(DEPTH - 1))
                f_wr_wrapped <= 1'b1;
            if (rd_fire && dut_rd_ptr == ADDR_W'(DEPTH - 1))
                f_rd_wrapped <= 1'b1;
        end

        if (!f_past_valid) begin
            assume(!rst_n);
        end else begin
            // Constrain symbolic pair so f_addr2 is strictly 1..DEPTH-1 entries behind f_addr1.
            assume(f_diff_pair >= (ADDR_W + 1)'(1) && f_diff_pair < (ADDR_W + 1)'(DEPTH));

            // Reset clears state cleanly.
            if ($past(!rst_n)) begin
                assert(count == '0);
                assert(dut_wr_ptr == '0);
                assert(dut_rd_ptr == '0);
                assert(wr_ready == 1'b1);
                assert(rd_valid == 1'b0);
                assert(f_wr_addr == '0);
                assert(f_rd_addr == '0);
                assert(!f_v1 && !f_v2);
            end

            // Occupancy bounds, full/empty flags, and pointer-to-count invariants.
            assert(count <= CNT_W'(DEPTH));
            assert(dut_full  == (count == CNT_W'(DEPTH)));
            assert(dut_empty == (count == '0));
            assert(wr_ready  == !dut_full);
            assert(rd_valid  == !dut_empty);
            assert(f_wr_addr[ADDR_W-1:0] == dut_wr_ptr);
            assert(f_rd_addr[ADDR_W-1:0] == dut_rd_ptr);
            assert((ADDR_W + 1)'(count) == (f_wr_addr - f_rd_addr));

            // No overflow on full write without read; no underflow on empty read without write.
            if ($past(rst_n && (count == CNT_W'(DEPTH)) && !rd_ready)) begin
                assert(count == CNT_W'(DEPTH));
                assert(dut_wr_ptr == $past(dut_wr_ptr));
            end
            if ($past(rst_n && (count == '0) && !wr_valid)) begin
                assert(count == '0);
                assert(dut_rd_ptr == $past(dut_rd_ptr));
            end

            // Contract 1: first symbolic address/data pair integrity.
            if (f_v1) begin
                assert(f_in_fifo1);
                assert(dut_mem1 == f_data1);
                if (f_rd_addr == f_addr1) begin
                    assert(rd_valid);
                    assert(rd_data == f_data1);
                end
            end

            // Contract 2: second symbolic address/data pair integrity.
            if (f_v2) begin
                assert(f_in_fifo2);
                assert(dut_mem2 == f_data2);
                if (f_rd_addr == f_addr2) begin
                    assert(rd_valid);
                    assert(rd_data == f_data2);
                end
            end

            // Strict FIFO ordering: f_addr1 must be ahead of f_addr2 and read before f_addr2.
            if (f_v1 && f_v2) begin
                assert(f_dist1 < f_dist2);
                assert(f_rd_addr != f_addr2);
            end

            // Cover full, empty, pointer wraparound, simultaneous read+write, and ordering.
            if (rst_n) begin
                cover(dut_full);
                cover(f_saw_nonempty && dut_empty);
                cover(f_wr_wrapped && f_rd_wrapped && (count != '0));
                cover(wr_fire && rd_fire);
                cover(f_saw_full && f_wr_wrapped && f_rd_wrapped && dut_empty);
                cover(f_v1 && f_v2);
                cover(f_v1 && rd_fire && (f_rd_addr == f_addr1));
            end
        end
    end
endmodule
`default_nettype wire
