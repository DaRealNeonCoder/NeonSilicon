`timescale 1ns/1ps

module kv_cache_ring #(
    parameter int NUM_LAYERS  = 24,
    parameter int LAYER_W     = 5,
    parameter int WINDOW_SIZE = 128,
    parameter int WIN_W       = 7,
    parameter int FULL_DEPTH  = 4096,
    parameter int ADDR_W      = 12
) (
    input  logic               clk,
    input  logic               rst_n,

    input  logic               clear_all,
    input  logic               layer_clear_valid,
    input  logic [LAYER_W-1:0] layer_clear_id,

    // Append interface (1-cycle registered write metadata)
    input  logic               append_valid,
    input  logic [LAYER_W-1:0] append_layer,
    input  logic               append_sliding_en,
    output logic               wr_valid,
    output logic [LAYER_W-1:0] wr_layer,
    output logic [ADDR_W-1:0]  wr_slot_idx,
    output logic [15:0]        wr_token_pos,
    output logic               wr_evicted,

    // Read-iterator interface (oldest-to-newest streaming for attention)
    input  logic               iter_start,
    input  logic [LAYER_W-1:0] iter_layer,
    input  logic               iter_sliding_en,
    input  logic               iter_next,
    output logic               iter_busy,
    output logic               rd_valid,
    output logic [LAYER_W-1:0] rd_layer,
    output logic [ADDR_W-1:0]  rd_slot_idx,
    output logic [15:0]        rd_token_pos,
    output logic               rd_is_first,
    output logic               rd_is_last
);

    localparam logic [ADDR_W:0] WIN_DEPTH_U  = WINDOW_SIZE[ADDR_W:0];
    localparam logic [ADDR_W:0] FULL_DEPTH_U = FULL_DEPTH[ADDR_W:0];

    logic [ADDR_W-1:0] wr_ptr    [0:NUM_LAYERS-1];
    logic [ADDR_W:0]   count     [0:NUM_LAYERS-1];
    logic [15:0]       total_len [0:NUM_LAYERS-1];

    logic [ADDR_W:0]   iter_rem;
    logic              iter_sliding_r;

    logic append_layer_ok;
    logic clear_layer_ok;
    logic iter_layer_ok;

    assign append_layer_ok = (int'(append_layer) < NUM_LAYERS);
    assign clear_layer_ok  = (int'(layer_clear_id) < NUM_LAYERS);
    assign iter_layer_ok   = (int'(iter_layer) < NUM_LAYERS);

    always_ff @(posedge clk) begin
        if (!rst_n || clear_all) begin
            for (int i = 0; i < NUM_LAYERS; i++) begin
                wr_ptr[i]    <= '0;
                count[i]     <= '0;
                total_len[i] <= 16'd0;
            end
            wr_valid       <= 1'b0;
            wr_layer       <= '0;
            wr_slot_idx    <= '0;
            wr_token_pos   <= 16'd0;
            wr_evicted     <= 1'b0;
            iter_busy      <= 1'b0;
            rd_valid       <= 1'b0;
            rd_layer       <= '0;
            rd_slot_idx    <= '0;
            rd_token_pos   <= 16'd0;
            rd_is_first    <= 1'b0;
            rd_is_last     <= 1'b0;
            iter_rem       <= '0;
            iter_sliding_r <= 1'b0;
        end else begin
            // Default: write pulse lasts 1 cycle
            wr_valid <= 1'b0;

            // Layer clear
            if (layer_clear_valid && clear_layer_ok) begin
                wr_ptr[layer_clear_id]    <= '0;
                count[layer_clear_id]     <= '0;
                total_len[layer_clear_id] <= 16'd0;
                if (iter_busy && (rd_layer == layer_clear_id)) begin
                    iter_busy      <= 1'b0;
                    rd_valid       <= 1'b0;
                    rd_is_first    <= 1'b0;
                    rd_is_last     <= 1'b0;
                    iter_rem       <= '0;
                    iter_sliding_r <= 1'b0;
                end
            end

            // Append operation (skipped if clearing the same layer in the same cycle)
            if (append_valid && append_layer_ok &&
                !(layer_clear_valid && clear_layer_ok && (layer_clear_id == append_layer))) begin
                wr_valid     <= 1'b1;
                wr_layer     <= append_layer;
                wr_token_pos <= total_len[append_layer];
                total_len[append_layer] <= total_len[append_layer] + 16'd1;

                if (append_sliding_en) begin
                    wr_slot_idx <= { {(ADDR_W-WIN_W){1'b0}}, wr_ptr[append_layer][WIN_W-1:0] };
                    wr_evicted  <= (count[append_layer] >= WIN_DEPTH_U);
                    wr_ptr[append_layer] <= {
                        {(ADDR_W-WIN_W){1'b0}},
                        (wr_ptr[append_layer][WIN_W-1:0] + {{(WIN_W-1){1'b0}}, 1'b1})
                    };
                    if (count[append_layer] < WIN_DEPTH_U) begin
                        count[append_layer] <= count[append_layer] + {{ADDR_W{1'b0}}, 1'b1};
                    end
                end else begin
                    wr_slot_idx <= wr_ptr[append_layer];
                    wr_evicted  <= (count[append_layer] >= FULL_DEPTH_U);
                    wr_ptr[append_layer] <= wr_ptr[append_layer] + {{(ADDR_W-1){1'b0}}, 1'b1};
                    if (count[append_layer] < FULL_DEPTH_U) begin
                        count[append_layer] <= count[append_layer] + {{ADDR_W{1'b0}}, 1'b1};
                    end
                end
            end

            // Read-iterator FSM
            if (!iter_busy) begin
                if (iter_start && iter_layer_ok && (count[iter_layer] > '0) &&
                    !(layer_clear_valid && clear_layer_ok && (layer_clear_id == iter_layer))) begin
                    iter_busy      <= 1'b1;
                    rd_valid       <= 1'b1;
                    rd_layer       <= iter_layer;
                    iter_sliding_r <= iter_sliding_en;
                    iter_rem       <= count[iter_layer] - {{ADDR_W{1'b0}}, 1'b1};
                    rd_token_pos   <= total_len[iter_layer] - {{(16-(ADDR_W+1)){1'b0}}, count[iter_layer]};
                    rd_is_first    <= 1'b1;
                    rd_is_last     <= (count[iter_layer] == {{ADDR_W{1'b0}}, 1'b1});

                    if (iter_sliding_en) begin
                        if (count[iter_layer] == WIN_DEPTH_U) begin
                            rd_slot_idx <= { {(ADDR_W-WIN_W){1'b0}}, wr_ptr[iter_layer][WIN_W-1:0] };
                        end else begin
                            rd_slot_idx <= '0;
                        end
                    end else begin
                        if (count[iter_layer] == FULL_DEPTH_U) begin
                            rd_slot_idx <= wr_ptr[iter_layer];
                        end else begin
                            rd_slot_idx <= '0;
                        end
                    end
                end
            end else if (iter_next && !(layer_clear_valid && clear_layer_ok && (layer_clear_id == rd_layer))) begin
                if (iter_rem == '0) begin
                    iter_busy      <= 1'b0;
                    rd_valid       <= 1'b0;
                    rd_is_first    <= 1'b0;
                    rd_is_last     <= 1'b0;
                    iter_sliding_r <= 1'b0;
                end else begin
                    iter_rem     <= iter_rem - {{ADDR_W{1'b0}}, 1'b1};
                    rd_token_pos <= rd_token_pos + 16'd1;
                    rd_is_first  <= 1'b0;
                    rd_is_last   <= (iter_rem == {{ADDR_W{1'b0}}, 1'b1});
                    if (iter_sliding_r) begin
                        rd_slot_idx <= {
                            {(ADDR_W-WIN_W){1'b0}},
                            (rd_slot_idx[WIN_W-1:0] + {{(WIN_W-1){1'b0}}, 1'b1})
                        };
                    end else begin
                        rd_slot_idx <= rd_slot_idx + {{(ADDR_W-1){1'b0}}, 1'b1};
                    end
                end
            end
        end
    end

`ifdef FORMAL
    logic f_past_valid;
    initial f_past_valid = 1'b0;

    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;

        if (!f_past_valid) begin
            assume (!rst_n);
        end
        assume (!append_valid || append_layer_ok);
        assume (!layer_clear_valid || clear_layer_ok);
        assume (!iter_start || iter_layer_ok);

        if (f_past_valid) begin
            // Invariants after reset
            assert (rd_valid == iter_busy);
            assert (rd_is_last == (iter_busy && (iter_rem == '0)));
            if (iter_busy && iter_sliding_r) begin
                assert (rd_slot_idx[ADDR_W-1:WIN_W] == '0);
            end
            if (!iter_busy) begin
                assert (!rd_valid);
                assert (!rd_is_first);
                assert (!rd_is_last);
            end
            if ($past(!rst_n || clear_all)) begin
                assert (!iter_busy);
                assert (!rd_valid);
                assert (!wr_valid);
                assert (!rd_is_first);
                assert (!rd_is_last);
            end
        end
    end
`endif

endmodule
