// Included inside weight_dma_burst only for formal verification.
// Inputs can stall forever. Prove safety, not eventual memory service.
    initial assume(!rst_n);

    // Count accepted but unanswered reads independently of DUT credit state.
    // Memory returns in order, at most one beat per cycle, minimum latency 1.
    // Reset discards outstanding requests, so no stale returns are allowed.
    logic [PTR_W:0] f_pending;
    logic [COUNT_W-1:0] f_left;
    wire f_start = desc_valid && desc_ready;

    always @(posedge clk) begin
        if (!rst_n) begin
            f_pending <= 0;
            f_left <= 0;
        end else begin
            if (rsp_valid)
                assume(f_pending != 0);
            f_pending <= f_pending + req_fire - rsp_valid;
            if (f_start)
                f_left <= desc_num_beats;
            else if (out_fire)
                f_left <= f_left - 1;
        end
    end

    always @(posedge clk) if (rst_n) begin
        assert(credits_used <= MAX_OUTSTANDING);
        assert(credits_used == fifo_count + {1'b0, f_pending});
        assert({1'b0, rem_rsps} == rem_reqs + {1'b0, f_pending});
        assert({1'b0, f_left} == rem_rsps + {1'b0, fifo_count});
        assert(active == (f_left != 0));
        assert(desc_ready == (f_left == 0));
        assert(req_valid == (rem_reqs != 0 && credits_used < MAX_OUTSTANDING));
        assert(out_valid == (fifo_count != 0));
        assert(wr_ptr == PTR_W'(rd_ptr + fifo_count));
        if (rsp_valid)
            assert(fifo_count < MAX_OUTSTANDING);
        if (out_valid)
            assert(out_last == (f_left == 1));

        // Check all live last flags, including a wrapped or completely full FIFO.
        for (int i = 0; i < MAX_OUTSTANDING; i++)
            if (PTR_W'(i - rd_ptr) < fifo_count)
                assert(fifo_last[i] == (f_left == PTR_W'(i - rd_ptr) + 1));

        if ($past(rst_n)) begin
            assert(done == $past((f_start && desc_num_beats == 0) ||
                                 (out_fire && f_left == 1)));
            if ($past(req_valid && !req_ready))
                assert(req_valid && req_addr == $past(req_addr));
            if ($past(out_valid && !out_ready))
                assert(out_valid && out_last == $past(out_last) &&
                       out_data == $past(out_data));
            if ($past(f_start && desc_num_beats != 0)) begin
                assert(req_addr == $past(desc_base_addr) && stride_q == $past(desc_stride));
                assert(rem_reqs == $past(desc_num_beats));
            end else begin
                assert(stride_q == $past(stride_q));
                assert(req_addr == $past(req_fire ? req_addr + stride_q : req_addr));
            end
        end else begin
            assert(!done && desc_ready);
        end
    end

    // A nondeterministic pick can select any response. Count older buffered
    // beats until the selected word reaches the output, even across wraps.
    (* anyseq *) logic f_pick;
    logic f_tracking;
    logic [PTR_W-1:0] f_ahead;
    logic [DATA_W-1:0] f_word;

    always @(posedge clk) begin
        if (!rst_n) begin
            f_tracking <= 0;
        end else if (f_tracking) begin
            assert(f_ahead < fifo_count);
            assert(fifo_data[PTR_W'(rd_ptr + f_ahead)] == f_word);
            if (f_ahead == 0)
                assert(out_valid && out_data == f_word);
            if (out_fire) begin
                f_ahead <= f_ahead - 1;
                f_tracking <= (f_ahead != 0);
            end
        end else if (rsp_valid && f_pick) begin
            f_tracking <= 1;
            f_ahead <= PTR_W'(fifo_count - out_fire);
            f_word <= rsp_rdata;
        end
    end

    always @(posedge clk) if (rst_n) begin
        cover(done && $past(f_start && desc_num_beats == 0));
        cover(fifo_count == MAX_OUTSTANDING);
        cover(rsp_valid && out_fire && wr_ptr == MAX_OUTSTANDING - 1);
        cover(done && $past(f_tracking && out_fire && out_last));
    end
