`default_nettype none
module grid_hbm_dma_fv (
    input wire clk,
    input wire rst_n,
    input wire desc_valid,
    input wire [37:0] desc_base,
    input wire [8:0] desc_blocks,
    input wire [4:0] desc_layer,
    input wire [3:0] req_ready,
    input wire [3:0] rsp_valid,
    input wire [4*136-1:0] rsp_data,
    input wire weight_ready,
    input wire replay
);
    localparam int ROWS = 4;
    localparam int GROUPS = 1;
    localparam int W = ROWS * 136 / 4; // 136
    localparam int BEAT_BYTES = W / 8; // 17
    localparam int STRIDE_BYTES = 4 * W / 8; // 68

    initial assume(!rst_n);

    wire desc_ready;
    wire [3:0] req_valid;
    wire [151:0] req_addr;
    wire weight_valid;
    wire weight_last;
    wire [4:0] weight_layer;
    wire [4*W-1:0] weights;

    grid_hbm_dma #(.ROWS(ROWS), .GROUPS(GROUPS)) dut (
        .clk, .rst_n,
        .desc_valid, .desc_ready, .desc_base, .desc_blocks, .desc_layer,
        .req_valid, .req_ready, .req_addr,
        .rsp_valid, .rsp_data,
        .weight_valid, .weight_ready, .replay,
        .weight_last, .weight_layer, .weights
    );

    wire launch = desc_valid && desc_ready;

    // Scoreboard tracking both alternating banks and active descriptor fill.
    logic [1:0] f_full = 2'b00;
    logic f_fill = 1'b0;
    logic f_drain = 1'b0;
    logic f_fill_busy = 1'b0;
    logic [37:0] f_base = 38'd0;
    logic [8:0] f_fill_beats = 9'd0;
    logic [4:0] f_bank_layer [0:1];
    logic [8:0] f_bank_beats [0:1];
    logic [8:0] f_drain_idx = 9'd0;
    logic f_replayed = 1'b0;
    wire [3:0] f_ch_done_now;

    // Symbolic watch on one arbitrary (bank, beat, channel) to prove bank
    // isolation and replay data preservation without duplicating the full RAM.
    (* anyconst *) logic f_watch_bank;
    (* anyconst *) logic [7:0] f_watch_beat;
    (* anyconst *) logic [1:0] f_watch_ch;
    logic f_watch_valid = 1'b0;
    logic [W-1:0] f_watch_data = {W{1'b0}};
    wire [3:0] f_ch_rsp_watch;

    always @(posedge clk) begin
        if (!rst_n) begin
            f_full <= 2'b00;
            f_fill <= 1'b0;
            f_drain <= 1'b0;
            f_fill_busy <= 1'b0;
            f_base <= 38'd0;
            f_fill_beats <= 9'd0;
            f_drain_idx <= 9'd0;
            f_replayed <= 1'b0;
            f_watch_valid <= 1'b0;
        end else begin
            // Property 1: desc_ready is never high when desc_blocks == 0 or > 256.
            if (desc_blocks == 9'd0 || desc_blocks > 9'd256)
                assert(!desc_ready);

            // Bank and descriptor handshake invariants.
            if (f_fill_busy || f_full[f_fill])
                assert(!desc_ready);

            assert(weight_valid == f_full[f_drain]);
            if (weight_valid) begin
                assert(weight_layer == f_bank_layer[f_drain]);
                assert(weight_last == (f_drain_idx + 9'd1 == f_bank_beats[f_drain]));
            end

            // Property 3: bank isolation / no overwrite of draining bank, and
            // stable weight_layer throughout drain and across replay.
            if ((launch || f_fill_busy) && weight_valid)
                assert(f_fill != f_drain);
            if (launch)
                assert(!f_full[f_fill]);
            if (f_fill_busy)
                assert(!f_full[f_fill]);

            if (!$initstate && $past(rst_n && weight_valid && !(weight_ready && weight_last && !replay))) begin
                assert(weight_valid);
                assert(weight_layer == $past(weight_layer));
            end

            // Property 4: replay conservation without a new descriptor.
            if (!$initstate && $past(rst_n && weight_valid && weight_ready && weight_last && replay)) begin
                assert(weight_valid);
                assert(weight_layer == $past(weight_layer));
                assert(f_drain_idx == 9'd0);
            end

            // Property 2: all 4 channels start issuing immediately after launch.
            if (!$initstate && $past(rst_n && launch))
                assert(req_valid == 4'b1111);

            // Property 3 (data integrity): observed bank beat matches captured response.
            if (weight_valid && f_drain == f_watch_bank && f_drain_idx == {1'b0, f_watch_beat}) begin
                assert(f_watch_valid);
                assert(weights[f_watch_ch*W+:W] == f_watch_data);
            end

            // Update fill bank state.
            if (launch) begin
                f_fill_busy <= 1'b1;
                f_base <= desc_base;
                f_fill_beats <= desc_blocks;
                f_bank_layer[f_fill] <= desc_layer;
                f_bank_beats[f_fill] <= desc_blocks;
                if (f_fill == f_watch_bank)
                    f_watch_valid <= 1'b0;
            end else if (f_fill_busy) begin
                if (f_fill == f_watch_bank && f_ch_rsp_watch[f_watch_ch]) begin
                    f_watch_valid <= 1'b1;
                    f_watch_data <= rsp_data[f_watch_ch*W+:W];
                end
                if (&f_ch_done_now) begin
                    f_full[f_fill] <= 1'b1;
                    f_fill <= ~f_fill;
                    f_fill_busy <= 1'b0;
                end
            end

            // Update drain bank state.
            if (weight_valid && weight_ready) begin
                if (weight_last) begin
                    f_drain_idx <= 9'd0;
                    if (replay) begin
                        f_replayed <= 1'b1;
                    end else begin
                        f_full[f_drain] <= 1'b0;
                        f_drain <= ~f_drain;
                        f_replayed <= 1'b0;
                        if (f_drain == f_watch_bank)
                            f_watch_valid <= 1'b0;
                    end
                end else begin
                    f_drain_idx <= f_drain_idx + 9'd1;
                end
            end

            // Cover properties.
            cover(weight_valid);
            cover(f_replayed && weight_valid && weight_ready && weight_last && !replay);
            cover(weight_valid && desc_valid && desc_ready);
        end

        // Property 5: reset clears weight_valid and allows desc_ready to recover.
        if (!rst_n) begin
            assert(!desc_ready);
            assert(req_valid == 4'b0000);
        end
        if (!$initstate && $past(!rst_n)) begin
            assert(!weight_valid);
            if (rst_n && desc_blocks > 9'd0 && desc_blocks <= 9'd256)
                assert(desc_ready);
        end
    end

    for (genvar c = 0; c < 4; c++) begin : ch
        logic [4:0] inflight = 5'd0;
        logic [8:0] beat_idx = 9'd0;
        logic [8:0] rsp_idx = 9'd0;
        logic done_d1 = 1'b0;
        logic done_d2 = 1'b0;
        logic ch_done = 1'b0;

        wire req_fire = req_valid[c] && req_ready[c];
        assign f_ch_done_now[c] = done_d2 || ch_done;
        assign f_ch_rsp_watch[c] = rsp_valid[c] && (rsp_idx == {1'b0, f_watch_beat});

        always @(posedge clk) begin
            if (!rst_n) begin
                inflight <= 5'd0;
                beat_idx <= 9'd0;
                rsp_idx <= 9'd0;
                done_d1 <= 1'b0;
                done_d2 <= 1'b0;
                ch_done <= 1'b0;
            end else begin
                // HBM memory response contract: rsp_valid[c] only when inflight[c] > 0.
                if (rsp_valid[c])
                    assume(inflight > 5'd0);

                inflight <= inflight + 5'(req_fire) - 5'(rsp_valid[c]);

                if (desc_ready)
                    assert(inflight == 5'd0);

                // Property 2: exact striped addresses on all 4 channels.
                if (req_valid[c]) begin
                    assert(f_fill_busy);
                    assert(beat_idx < f_fill_beats);
                    assert(req_addr[c*38+:38] ==
                           f_base + 38'(c * BEAT_BYTES) + 38'(beat_idx) * 38'(STRIDE_BYTES));
                end

                if (launch) begin
                    beat_idx <= 9'd0;
                    rsp_idx <= 9'd0;
                    done_d1 <= 1'b0;
                    done_d2 <= 1'b0;
                    ch_done <= 1'b0;
                end else if (f_fill_busy) begin
                    if (req_fire)
                        beat_idx <= beat_idx + 9'd1;
                    if (rsp_valid[c]) begin
                        assert(rsp_idx < f_fill_beats);
                        rsp_idx <= rsp_idx + 9'd1;
                    end
                    done_d1 <= rsp_valid[c] && (rsp_idx + 9'd1 == f_fill_beats);
                    done_d2 <= done_d1;
                    if (done_d2)
                        ch_done <= 1'b1;
                end
            end
        end
    end
endmodule
`default_nettype wire
