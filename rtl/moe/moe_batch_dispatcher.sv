// Stable counting buckets. Submit each of up to 128 streams once with
// four distinct router IDs and their FP32 probabilities. Low slot is rank 0.
`default_nettype none
module moe_batch_dispatcher #(parameter int TOKENS=8) (
    input logic clk,rst_n,
    input logic route_valid,route_last,
    output logic route_ready,
    input logic [6:0] route_stream,
    input logic [19:0] route_ids,
    input logic [127:0] route_prob,
    output logic group_valid,
    input logic group_ready,rewind_expert,
    output logic [4:0] expert,
    output logic [TOKENS-1:0] group_mask,group_first,
    output logic [TOKENS*7-1:0] group_stream,
    output logic [TOKENS*32-1:0] group_prob,
    output logic expert_last,batch_done
);
    // Max occupancy of one bucket is 128 even when every token chooses it.
    logic [39:0] bucket [32][128];
    logic [7:0] count [32];
    logic [7:0] base,total;
    logic drain;
    assign route_ready=!drain && total<128;
    assign group_valid=drain && base<count[expert];
    assign expert_last=group_valid && int'(base)+TOKENS>=int'(count[expert]);
    for (genvar t=0;t<TOKENS;t++) begin : read_lane
        assign group_mask[t]=drain && int'(base)+t<int'(count[expert]);
        assign {group_first[t],group_stream[t*7+:7],group_prob[t*32+:32]} =
            bucket[expert][base[6:0]+7'(t)];
    end

    logic [4:0] id[4];
    logic [4:0] lowest;
    always_comb begin
        lowest=31;
        for (int i=0;i<4;i++) begin
            id[i]=route_ids[i*5+:5];
            if (id[i]<lowest) lowest=id[i];
        end
    end
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            drain<=0; batch_done<=0; base<=0; expert<=0; total<=0;
            for (int e=0;e<32;e++) count[e]<=0;
        end else begin
            batch_done<=0;
            if (route_valid && route_ready) begin
                for (int i=0;i<4;i++) begin
                    bucket[id[i]][count[id[i]][6:0]]<=
                        {id[i]==lowest,route_stream,route_prob[i*32+:32]};
                    count[id[i]]<=count[id[i]]+1'b1;
                end
                total<=total+1'b1;
                drain<=route_last || total==127;
            end
            if (drain && (!group_valid || group_ready)) begin
                if (expert_last && rewind_expert) begin
                    base<=0;
                end else if (!group_valid || expert_last) begin
                    count[expert]<=0; base<=0; expert<=expert+1'b1;
                    if (expert==31) begin
                        drain<=0; total<=0; batch_done<=1;
                    end
                end else base<=base+8'(TOKENS);
            end
        end
    end
endmodule
`default_nettype wire
