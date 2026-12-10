// Formal verification wrapper for rtl/ctrl/layer_sequencer.sv
`default_nettype none

module layer_sequencer_fv #(
    parameter int MAX_LAYERS = 32,
    parameter int LAYER_W    = $clog2(MAX_LAYERS),
    parameter int POS_W      = 16
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 start,
    input  logic [LAYER_W-1:0]   num_layers,
    input  logic [POS_W-1:0]     token_pos_in,
    input  logic                 rmsnorm_attn_ready,
    input  logic                 rmsnorm_attn_done,
    input  logic                 qkv_proj_ready,
    input  logic                 qkv_proj_done,
    input  logic                 rope_ready,
    input  logic                 rope_done,
    input  logic                 kv_update_ready,
    input  logic                 kv_update_done,
    input  logic                 attn_score_ready,
    input  logic                 attn_score_done,
    input  logic                 o_proj_ready,
    input  logic                 o_proj_done,
    input  logic                 residual_1_ready,
    input  logic                 residual_1_done,
    input  logic                 rmsnorm_mlp_ready,
    input  logic                 rmsnorm_mlp_done,
    input  logic                 router_top4_ready,
    input  logic                 router_top4_done,
    input  logic                 expert_ready,
    input  logic                 expert_done,
    input  logic                 residual_2_ready,
    input  logic                 residual_2_done
);

    logic               busy, done;
    logic [3:0]         state_out;
    logic [LAYER_W-1:0] layer_idx;
    logic [POS_W-1:0]   token_pos;
    logic [1:0]         expert_slot;

    logic rmsnorm_attn_valid, qkv_proj_valid, rope_valid, kv_update_valid;
    logic attn_score_valid, o_proj_valid, residual_1_valid, rmsnorm_mlp_valid;
    logic router_top4_valid, expert_valid, residual_2_valid;

    layer_sequencer #(
        .MAX_LAYERS(MAX_LAYERS),
        .LAYER_W(LAYER_W),
        .POS_W(POS_W)
    ) dut (.*);

    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) begin
        f_past_valid <= 1'b1;
    end

    // Keep reset asserted on cycle 0 so induction starts from a valid state
    always_comb begin
        if (!f_past_valid) assume (!rst_n);
    end

    wire [10:0] all_valids = {
        rmsnorm_attn_valid, qkv_proj_valid, rope_valid, kv_update_valid,
        attn_score_valid, o_proj_valid, residual_1_valid, rmsnorm_mlp_valid,
        router_top4_valid, expert_valid, residual_2_valid
    };

    always_comb begin
        // Valid enum state (0..14)
        assert (state_out <= 4'd14);
        // Mutual exclusion of busy and done
        assert (!(busy && done));
        // At most one sub-block valid at a time
        assert ($onehot0(all_valids));
        // expert_slot bounds (0..3)
        assert (expert_slot <= 2'd3);
    end

    always_ff @(posedge clk) begin
        if (f_past_valid && rst_n && $past(rst_n)) begin
            // No deadlock in DONE: always returns to IDLE
            if ($past(state_out) == 4'd14) begin
                assert (state_out == 4'd0);
            end
            // If done is asserted, it came from NEXT_LAYER (with last layer) or LAYER_START (0 layers)
            if (done) begin
                assert ($past(state_out) == 4'd13 || $past(state_out) == 4'd1);
            end
        end
    end

endmodule
