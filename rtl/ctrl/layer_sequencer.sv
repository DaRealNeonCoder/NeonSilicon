// layer_sequencer: Layer-Loop Sequencer FSM for the gpt-oss hardware accelerator.
//
// Sequences a configurable number of transformer layers (e.g. 24 for gpt-oss-20b,
// 8 for t4) through all attention, MoE router, top-4 expert loop, and residual
// stages with clean valid/ready/done handshakes for each sub-block.
//
// Bit-exact against model/layer_sequencer.py:LayerSequencerModel.
`default_nettype none

module layer_sequencer #(
    parameter int MAX_LAYERS = 32,
    parameter int LAYER_W    = $clog2(MAX_LAYERS),
    parameter int POS_W      = 16
) (
    input  logic                 clk,
    input  logic                 rst_n,

    // Top-level control
    input  logic                 start,
    input  logic [LAYER_W-1:0]   num_layers,
    input  logic [POS_W-1:0]     token_pos_in,
    output logic                 busy,
    output logic                 done,

    // Current position & loop indices
    output logic [3:0]           state_out,
    output logic [LAYER_W-1:0]   layer_idx,
    output logic [POS_W-1:0]     token_pos,
    output logic [1:0]           expert_slot,

    // Sub-block 0: RMSNorm (Attention)
    output logic                 rmsnorm_attn_valid,
    input  logic                 rmsnorm_attn_ready,
    input  logic                 rmsnorm_attn_done,

    // Sub-block 1: QKV Projection
    output logic                 qkv_proj_valid,
    input  logic                 qkv_proj_ready,
    input  logic                 qkv_proj_done,

    // Sub-block 2: RoPE (YaRN)
    output logic                 rope_valid,
    input  logic                 rope_ready,
    input  logic                 rope_done,

    // Sub-block 3: KV Cache Update
    output logic                 kv_update_valid,
    input  logic                 kv_update_ready,
    input  logic                 kv_update_done,

    // Sub-block 4: Attention Score & Online Softmax
    output logic                 attn_score_valid,
    input  logic                 attn_score_ready,
    input  logic                 attn_score_done,

    // Sub-block 5: Output Projection
    output logic                 o_proj_valid,
    input  logic                 o_proj_ready,
    input  logic                 o_proj_done,

    // Sub-block 6: Residual Add 1
    output logic                 residual_1_valid,
    input  logic                 residual_1_ready,
    input  logic                 residual_1_done,

    // Sub-block 7: RMSNorm (MLP / MoE)
    output logic                 rmsnorm_mlp_valid,
    input  logic                 rmsnorm_mlp_ready,
    input  logic                 rmsnorm_mlp_done,

    // Sub-block 8: MoE Router Top-4
    output logic                 router_top4_valid,
    input  logic                 router_top4_ready,
    input  logic                 router_top4_done,

    // Sub-block 9: Expert Loop (gate/up GEMV -> SwiGLU -> down GEMV, slots 0..3)
    output logic                 expert_valid,
    input  logic                 expert_ready,
    input  logic                 expert_done,

    // Sub-block 10: Residual Add 2
    output logic                 residual_2_valid,
    input  logic                 residual_2_ready,
    input  logic                 residual_2_done
);

    typedef enum logic [3:0] {
        S_IDLE               = 4'd0,
        S_LAYER_START        = 4'd1,
        S_RMSNORM_ATTN       = 4'd2,
        S_QKV_PROJ           = 4'd3,
        S_ROPE               = 4'd4,
        S_KV_UPDATE          = 4'd5,
        S_ATTN_SCORE_SOFTMAX = 4'd6,
        S_O_PROJ             = 4'd7,
        S_RESIDUAL_1         = 4'd8,
        S_RMSNORM_MLP        = 4'd9,
        S_ROUTER_TOP4        = 4'd10,
        S_EXPERT_LOOP        = 4'd11,
        S_RESIDUAL_2         = 4'd12,
        S_NEXT_LAYER         = 4'd13,
        S_DONE               = 4'd14
    } state_t;

    state_t state, next_state;
    logic [LAYER_W-1:0] num_layers_reg;
    logic               req_issued;

    assign state_out = state;
    assign busy      = (state != S_IDLE) && (state != S_DONE);
    assign done      = (state == S_DONE);

    // Valid outputs: asserted in the corresponding state until handshake completes
    assign rmsnorm_attn_valid = (state == S_RMSNORM_ATTN)       && !req_issued;
    assign qkv_proj_valid     = (state == S_QKV_PROJ)           && !req_issued;
    assign rope_valid         = (state == S_ROPE)               && !req_issued;
    assign kv_update_valid    = (state == S_KV_UPDATE)          && !req_issued;
    assign attn_score_valid   = (state == S_ATTN_SCORE_SOFTMAX) && !req_issued;
    assign o_proj_valid       = (state == S_O_PROJ)             && !req_issued;
    assign residual_1_valid   = (state == S_RESIDUAL_1)         && !req_issued;
    assign rmsnorm_mlp_valid  = (state == S_RMSNORM_MLP)        && !req_issued;
    assign router_top4_valid  = (state == S_ROUTER_TOP4)        && !req_issued;
    assign expert_valid       = (state == S_EXPERT_LOOP)        && !req_issued;
    assign residual_2_valid   = (state == S_RESIDUAL_2)         && !req_issued;

    // Active sub-block handshake/done mux
    logic cur_valid, cur_ready, cur_done;
    always_comb begin
        cur_valid = 1'b0;
        cur_ready = 1'b0;
        cur_done  = 1'b0;
        unique case (state)
            S_RMSNORM_ATTN:       begin cur_valid = rmsnorm_attn_valid; cur_ready = rmsnorm_attn_ready; cur_done = rmsnorm_attn_done; end
            S_QKV_PROJ:           begin cur_valid = qkv_proj_valid;     cur_ready = qkv_proj_ready;     cur_done = qkv_proj_done;     end
            S_ROPE:               begin cur_valid = rope_valid;         cur_ready = rope_ready;         cur_done = rope_done;         end
            S_KV_UPDATE:          begin cur_valid = kv_update_valid;    cur_ready = kv_update_ready;    cur_done = kv_update_done;    end
            S_ATTN_SCORE_SOFTMAX: begin cur_valid = attn_score_valid;   cur_ready = attn_score_ready;   cur_done = attn_score_done;   end
            S_O_PROJ:             begin cur_valid = o_proj_valid;       cur_ready = o_proj_ready;       cur_done = o_proj_done;       end
            S_RESIDUAL_1:         begin cur_valid = residual_1_valid;   cur_ready = residual_1_ready;   cur_done = residual_1_done;   end
            S_RMSNORM_MLP:        begin cur_valid = rmsnorm_mlp_valid;  cur_ready = rmsnorm_mlp_ready;  cur_done = rmsnorm_mlp_done;  end
            S_ROUTER_TOP4:        begin cur_valid = router_top4_valid;  cur_ready = router_top4_ready;  cur_done = router_top4_done;  end
            S_EXPERT_LOOP:        begin cur_valid = expert_valid;       cur_ready = expert_ready;       cur_done = expert_done;       end
            S_RESIDUAL_2:         begin cur_valid = residual_2_valid;   cur_ready = residual_2_ready;   cur_done = residual_2_done;   end
            default:              begin cur_valid = 1'b0;               cur_ready = 1'b0;               cur_done = 1'b0;              end
        endcase
    end

    logic subblock_complete;
    assign subblock_complete = (cur_valid && cur_ready && cur_done) || (req_issued && cur_done);

    // Next-state combinational logic
    always_comb begin
        next_state = state;
        unique case (state)
            S_IDLE: begin
                if (start)
                    next_state = S_LAYER_START;
            end

            S_LAYER_START: begin
                if (num_layers_reg == '0)
                    next_state = S_DONE;
                else
                    next_state = S_RMSNORM_ATTN;
            end

            S_RMSNORM_ATTN:       if (subblock_complete) next_state = S_QKV_PROJ;
            S_QKV_PROJ:           if (subblock_complete) next_state = S_ROPE;
            S_ROPE:               if (subblock_complete) next_state = S_KV_UPDATE;
            S_KV_UPDATE:          if (subblock_complete) next_state = S_ATTN_SCORE_SOFTMAX;
            S_ATTN_SCORE_SOFTMAX: if (subblock_complete) next_state = S_O_PROJ;
            S_O_PROJ:             if (subblock_complete) next_state = S_RESIDUAL_1;
            S_RESIDUAL_1:         if (subblock_complete) next_state = S_RMSNORM_MLP;
            S_RMSNORM_MLP:        if (subblock_complete) next_state = S_ROUTER_TOP4;
            S_ROUTER_TOP4:        if (subblock_complete) next_state = S_EXPERT_LOOP;

            S_EXPERT_LOOP: begin
                if (subblock_complete && (expert_slot == 2'd3))
                    next_state = S_RESIDUAL_2;
            end

            S_RESIDUAL_2: if (subblock_complete) next_state = S_NEXT_LAYER;

            S_NEXT_LAYER: begin
                if (layer_idx + {{(LAYER_W-1){1'b0}}, 1'b1} >= num_layers_reg)
                    next_state = S_DONE;
                else
                    next_state = S_LAYER_START;
            end

            S_DONE: begin
                next_state = S_IDLE;
            end

            default: next_state = S_IDLE;
        endcase
    end

    // Sequential state & counters
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state          <= S_IDLE;
            num_layers_reg <= '0;
            layer_idx      <= '0;
            token_pos      <= '0;
            expert_slot    <= 2'd0;
            req_issued     <= 1'b0;
        end else begin
            state <= next_state;

            if (state == S_IDLE && start) begin
                num_layers_reg <= num_layers;
                token_pos      <= token_pos_in;
                layer_idx      <= '0;
                expert_slot    <= 2'd0;
                req_issued     <= 1'b0;
            end else if (state == S_NEXT_LAYER && next_state == S_LAYER_START) begin
                layer_idx   <= layer_idx + {{(LAYER_W-1){1'b0}}, 1'b1};
                expert_slot <= 2'd0;
                req_issued  <= 1'b0;
            end else if (state == S_EXPERT_LOOP && subblock_complete) begin
                req_issued <= 1'b0;
                if (expert_slot != 2'd3)
                    expert_slot <= expert_slot + 2'd1;
                else
                    expert_slot <= 2'd0;
            end else if (subblock_complete) begin
                req_issued <= 1'b0;
            end else if (cur_valid && cur_ready) begin
                req_issued <= 1'b1;
            end
        end
    end

`ifdef FORMAL
    always_comb begin
        if (num_layers_reg == '0) begin
            assert (layer_idx == '0);
        end else begin
            assert (layer_idx < num_layers_reg);
        end
        if (done && (num_layers_reg != '0)) begin
            assert (layer_idx == num_layers_reg - 1'b1);
        end
    end
`endif

endmodule
