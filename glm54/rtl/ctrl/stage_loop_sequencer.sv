// WP-2.2. One transaction is a visit to one physical two-layer stage.
// A compute request transfers once, then done_i retires it on a later edge.
module stage_loop_sequencer #(
    parameter bit MINI = 0
) (
    input logic clk, rst_n,
    input logic start_valid,
    output logic start_ready,
    input logic [5:0] stage_i,
    input logic pass2_i,
    input logic [2:0] count_i,
    input logic [19:0] tail_i,
    input logic [7:0] epoch_i,
    input logic [1:0] draft_k_i,

    output logic op_valid,
    input logic op_ready, done_i,
    output logic [6:0] layer_o,
    output logic [2:0] phase_o,
    output logic [3:0] mask_o,
    output logic dense_o, gate_o, save_entry_o, replay_o,
    output logic [1:0] draft_index_o,

    input logic accept_valid,
    output logic accept_ready,
    input logic [2:0] accepted_i,
    output logic rollback_valid,
    input logic rollback_ready,
    output logic [31:0] rollback_o,

    output logic route_valid,
    input logic route_ready,
    output logic [1:0] packet_o,
    output logic [5:0] destination_o,
    output logic [2:0] next_phase_o, next_count_o
);
    localparam logic [5:0] ENTRY = 6'(MINI ? glm54_pkg::MINI_LOOP_PRELUDE_LAYERS/2 :
                                             glm54_pkg::POD_LOOP_ENTRY_STAGE);
    localparam logic [5:0] EXIT_STAGE = 6'(MINI ? (glm54_pkg::MINI_LOOP_PRELUDE_LAYERS +
                                      glm54_pkg::MINI_LOOP_LAYERS)/2-1 : glm54_pkg::POD_LOOP_EXIT_STAGE);
    localparam logic [5:0] SAMPLER = 6'(MINI ? glm54_pkg::MINI_PP_STAGES-1 :
                                               glm54_pkg::POD_SAMPLER_STAGE);
    localparam logic [6:0] DENSE = 7'(MINI ? glm54_pkg::MINI_FIRST_K_DENSE_REPLACE :
                                              glm54_pkg::MODEL_FIRST_K_DENSE_REPLACE);
    typedef enum logic [2:0] {IDLE, ISSUE, WAIT_DONE, VERIFY, COMMIT, ROUTE} state_t;
    state_t state;
    logic [5:0] stage;
    logic [2:0] count;
    logic [19:0] tail;
    logic [7:0] epoch;
    logic [1:0] draft_k;
    logic second, pass2, drafting;
    wire loopback = stage == EXIT_STAGE && !pass2;
    wire terminal_stage = stage == SAMPLER;
    wire [20:0] end_pos = {1'b0,tail_i} + {18'd0,count_i};

    assign start_ready = rst_n && state == IDLE && stage_i <= SAMPLER &&
                         (!pass2_i || (stage_i >= ENTRY && stage_i <= EXIT_STAGE)) &&
                         count_i >= 1 && count_i <= 4 && end_pos <= 21'hfffff;
    assign op_valid = state == ISSUE;
    assign accept_ready = state == VERIFY && accepted_i >= 1 && accepted_i <= count;
    assign rollback_valid = state == COMMIT;
    assign route_valid = state == ROUTE;
    assign layer_o = drafting ? {SAMPLER,1'b0} + 7'd2 : {stage,second};
    assign dense_o = !gate_o && (drafting || layer_o < DENSE);
    assign save_entry_o = stage == ENTRY && !second && !gate_o;
    assign replay_o = pass2 && !gate_o;
    logic [1:0] draft_index;
    assign draft_index_o = draft_index;
    assign mask_o = drafting ? 4'b0001 : 4'(5'd1 << count) - 4'd1;
    assign next_count_o = terminal_stage ? {1'b0,draft_k} + 3'd1 : count;

    always_comb begin
        if (drafting) phase_o = glm54_pkg::PHASE_MTP_DRAFT;
        else if (stage < ENTRY) phase_o = glm54_pkg::PHASE_PRELUDE;
        else if (stage > EXIT_STAGE) phase_o = glm54_pkg::PHASE_CODA;
        else if (pass2) phase_o = glm54_pkg::PHASE_LOOP_PASS2;
        else phase_o = glm54_pkg::PHASE_LOOP_PASS1;

        packet_o = glm54_pkg::PKT_ACT_FORWARD;
        destination_o = stage + 6'd1;
        next_phase_o = phase_o;
        if (terminal_stage) begin
            packet_o = glm54_pkg::PKT_MTP_RETURN;
            destination_o = 0;
            next_phase_o = glm54_pkg::PHASE_PRELUDE;
        end else if (loopback) begin
            packet_o = glm54_pkg::PKT_LOOP_RETURN;
            destination_o = ENTRY;
            next_phase_o = glm54_pkg::PHASE_LOOP_PASS2;
        end else if (stage == EXIT_STAGE) next_phase_o = glm54_pkg::PHASE_CODA;
        else if (stage == ENTRY-1) next_phase_o = glm54_pkg::PHASE_LOOP_PASS1;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            stage <= 0;
            count <= 0;
            pass2 <= 0;
            tail <= 0;
            epoch <= 0;
            draft_k <= 0;
            second <= 0;
            gate_o <= 0;
            drafting <= 0;
            draft_index <= 0;
            rollback_o <= 0;
        end else begin
            case (state)
                IDLE: if (start_valid && start_ready) begin
                    stage <= stage_i;
                    count <= count_i;
                    pass2 <= pass2_i;
                    tail <= tail_i;
                    epoch <= epoch_i;
                    draft_k <= draft_k_i;
                    second <= 0;
                    gate_o <= 0;
                    drafting <= 0;
                    draft_index <= 0;
                    state <= ISSUE;
                end
                ISSUE: if (op_ready) state <= WAIT_DONE;
                WAIT_DONE: if (done_i) begin
                    if (drafting) begin
                        if (draft_index + 2'd1 == draft_k) state <= ROUTE;
                        else begin
                            draft_index <= draft_index + 2'd1;
                            state <= ISSUE;
                        end
                    end else if (!second) begin
                        second <= 1;
                        state <= ISSUE;
                    end else if (stage == EXIT_STAGE && !gate_o) begin
                        gate_o <= 1;
                        state <= ISSUE;
                    end else if (terminal_stage) state <= VERIFY;
                    else state <= ROUTE;
                end
                VERIFY: if (accept_ready && accept_valid) begin
                    rollback_o <= {1'b0,epoch,tail + {17'd0,accepted_i},accepted_i};
                    state <= COMMIT;
                end
                COMMIT: if (rollback_ready) begin
                    if (draft_k == 0) state <= ROUTE;
                    else begin
                        drafting <= 1;
                        state <= ISSUE;
                    end
                end
                ROUTE: if (route_ready) state <= IDLE;
                default: state <= IDLE;
            endcase
        end
    end
endmodule
