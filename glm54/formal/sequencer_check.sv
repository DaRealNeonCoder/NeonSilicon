module sequencer_check #(parameter bit MINI = 0) (
    input logic clk, rst_n, start_valid, pass2_i, op_ready, done_i,
    input logic accept_valid, rollback_ready, route_ready,
    input logic [5:0] stage_i, input logic [2:0] count_i, accepted_i,
    input logic [19:0] tail_i, input logic [7:0] epoch_i, input logic [1:0] draft_k_i
);
    wire start_ready, op_valid, accept_ready, rollback_valid, route_valid;
    wire [6:0] layer_o;
    wire [2:0] phase_o, next_phase_o, next_count_o;
    wire [3:0] mask_o;
    wire dense_o, gate_o, save_entry_o, replay_o;
    wire [1:0] draft_index_o, packet_o;
    wire [5:0] destination_o;
    wire [31:0] rollback_o;
    stage_loop_sequencer #(.MINI(MINI)) dut(.*);
    initial assume(!rst_n);
    always @(posedge clk) begin
        if (!rst_n) assert(!op_valid && !route_valid && !rollback_valid);
        else begin
            assert($onehot0({op_valid,route_valid,rollback_valid,start_ready,accept_ready}));
            if (op_valid) begin
                assert(mask_o == 1 || mask_o == 3 || mask_o == 7 || mask_o == 15);
                assert(layer_o <= (MINI ? 6 : 78));
                if (gate_o) assert(layer_o == (MINI ? 3 : 53) && !dense_o);
                if (phase_o == 4) assert(draft_index_o < 3 && dense_o && mask_o == 1);
            end
            if (route_valid) begin
                assert(destination_o <= (MINI ? 2 : 38));
                assert(next_count_o > 0 && next_count_o <= 4);
                if (packet_o == 1) assert(destination_o == (MINI ? 1 : 13) && next_phase_o == 2);
                if (packet_o == 2) assert(destination_o == 0 && next_phase_o == 0);
            end
            if (rollback_valid) assert(rollback_o[2:0] > 0 && rollback_o[2:0] <= 4);
            if (!$initstate && $past(rst_n)) begin
                if ($past(op_valid && !op_ready))
                    assert(op_valid && $stable({layer_o,phase_o,mask_o,dense_o,gate_o,
                                                save_entry_o,replay_o,draft_index_o}));
                if ($past(rollback_valid && !rollback_ready))
                    assert(rollback_valid && $stable(rollback_o));
                if ($past(route_valid && !route_ready))
                    assert(route_valid && $stable({packet_o,destination_o,next_phase_o,next_count_o}));
                if ($past(accept_ready && accept_valid))
                    assert(rollback_valid && rollback_o[2:0] == $past(accepted_i));
            end
            cover(route_valid && packet_o == 1);
            cover(route_valid && packet_o == 2 && draft_index_o == 2);
            cover(rollback_valid && rollback_o[2:0] == 4);
        end
    end
endmodule
