// NeonGrid projection engine. A descriptor covers one row group across K.
// Retain the dispatcher's group until its last projection completes. Dense
// projections can supply stream IDs directly without consuming the router.
`default_nettype none
module grid_experts #(
    parameter int TOKENS=8, ROWS=16, TILES=1, GROUPS=1, WIDTH=1,
    localparam int R=ROWS*TILES,
    localparam int OUT=R*GROUPS,
    localparam int N=TOKENS*OUT
) (
    input logic clk,rst_n,
    input logic route_valid,route_last,
    output logic route_ready,
    input logic [6:0] route_stream,
    input logic [19:0] route_ids,
    input logic [127:0] route_prob,
    output logic group_valid,
    output logic [4:0] expert,
    output logic [TOKENS-1:0] group_mask,
    output logic [TOKENS*7-1:0] group_stream,
    output logic expert_last,batch_done,
    input logic act_write,act_bank,act_pair,
    input logic [255:0] act_xq_hi,
    input logic [31:0] act_dx_hi,
    input logic [6:0] act_stream,
    input logic [7:0] act_block,
    input logic [255:0] act_xq,
    input logic [31:0] act_dx,
    input logic desc_valid,
    output logic desc_ready,
    input logic [37:0] desc_base,
    input logic [8:0] desc_blocks,
    input logic [4:0] desc_layer,
    output logic [3:0] req_valid,
    input logic [3:0] req_ready,
    output logic [151:0] req_addr,
    input logic [3:0] rsp_valid,
    input logic [R*136-1:0] rsp_data,
    input logic run_valid,run_dense,run_bank,run_replay,run_release,run_scatter,run_rewind,
    input logic [11:0] run_channel,
    input logic [TOKENS-1:0] dense_mask,
    input logic [TOKENS*7-1:0] dense_stream,
    output logic run_ready,
    output logic result_valid,
    input logic result_ready,
    output logic [4:0] result_layer,
    output logic [N*32-1:0] result,
    output logic [N-1:0] overflow,
    output logic sum_valid,
    output logic [WIDTH*32-1:0] sum_value,
    output logic [18:0] sum_addr
);
    typedef enum logic [2:0] {IDLE,ISSUE,ACC,SCATTER,WAIT_SUM,RESULT} state_t;
    state_t state;
    logic [TOKENS-1:0] group_first,mask;
    logic [TOKENS*32-1:0] group_prob;
    logic [TOKENS*7-1:0] streams;
    logic release_group,scatter,replay,bank,rewind_expert;
    logic [11:0] channel;
    wire group_ready=result_valid && result_ready && release_group;
    moe_batch_dispatcher #(.TOKENS(TOKENS)) dispatcher(.*);

    logic weight_valid,weight_last;
    logic [4:0] weight_layer;
    logic [R*136-1:0] weights;
    logic [1:0] phase;
    wire weight_ready=state==ISSUE && (GROUPS==3 || phase==0);
    grid_hbm_dma #(.ROWS(R),.GROUPS(GROUPS)) dma(.*);
    assign run_ready=state==IDLE && weight_valid && (run_dense || group_valid);
    assign result_valid=state==RESULT;
    wire launch=run_valid && run_ready;

    // Two banks of 128 x 256 activation blocks. Reads are gathered by stream.
    // Even and odd K blocks have separate write ports. One pair consumes
    // all 64 results of a vector beat without changing gather order.
    logic [287:0] even_act[32768],odd_act[32768];
    logic [7:0] index;
    logic [TOKENS*256-1:0] xq;
    logic [TOKENS*32-1:0] dx;
    wire [14:0] write_addr={act_bank,act_stream,act_block[7:1]};
    always_ff @(posedge clk) if (act_write) begin
        if (!act_block[0]) even_act[write_addr]<={act_dx,act_xq};
        if (act_block[0]) odd_act[write_addr]<={act_dx,act_xq};
        else if (act_pair) odd_act[write_addr]<={act_dx_hi,act_xq_hi};
    end
    for (genvar t=0;t<TOKENS;t++) begin : gather
        wire [14:0] read_addr={bank,streams[t*7+:7],index[7:1]};
        assign {dx[t*32+:32],xq[t*256+:256]}=
            index[0] ? odd_act[read_addr] : even_act[read_addr];
    end

    wire issue=weight_ready && weight_valid;
    logic [TILES-1:0] dot_valid;
    // Three issue slots per activation. With GROUPS=3 each slot advances
    // a different row bank. GROUPS=1 retains the original weight layout.
    logic [TOKENS*32-1:0] scale_pipe[3];
    logic [1:0] tag[3];
    logic [6:0] finish;
    always_ff @(posedge clk) begin
        scale_pipe[0]<=dx;
        tag[0]<=phase;
        for (int i=1;i<3;i++) begin
            scale_pipe[i]<=scale_pipe[i-1];
            tag[i]<=tag[i-1];
        end
        finish<=(!rst_n || launch) ? 0 : {finish[5:0],issue && weight_last};
    end

    for (genvar tile=0;tile<TILES;tile++) begin : cluster
        logic [ROWS*8-1:0] scales;
        logic [TOKENS*ROWS*17-1:0] dots;
        mxdot_gemm_tile #(.TOKENS(TOKENS),.ROWS(ROWS)) gemm(
            .clk,.rst_n,.load(issue),.weights(weights[tile*ROWS*136+:ROWS*136]),
            .in_valid(issue),.mask,.xq,.out_valid(dot_valid[tile]),.out_mask(),.scales,.dots);
        for (genvar t=0;t<TOKENS;t++) begin : token
            for (genvar r=0;r<ROWS;r++) begin : row
                logic [GROUPS*32-1:0] sums;
                logic [GROUPS-1:0] flags;
                grid_acc #(.GROUPS(GROUPS)) fma(.clk,.rst_n,.clear(launch),
                    .valid(dot_valid[tile] && mask[t]),.group_id(tag[2]),
                    .dot(dots[(t*ROWS+r)*17+:17]),.e(scales[r*8+:8]),
                    .dx(scale_pipe[2][t*32+:32]),.sums,.flags);
                for (genvar g=0;g<GROUPS;g++) begin : writeback
                    localparam int I=t*OUT+g*R+tile*ROWS+r;
                    assign result[I*32+:32]=sums[g*32+:32];
                    assign overflow[I]=flags[g];
                end
            end
        end
    end

    logic [$clog2(TOKENS)-1:0] lane;
    logic [$clog2(OUT)-1:0] row_idx;
    logic [5:0] final_write;
    wire last_row=int'(row_idx)==OUT-WIDTH;
    wire last_lane=int'(lane)==TOKENS-1 || !mask[lane+1'b1];
    wire end_scatter=state==SCATTER && last_row && last_lane;
    moe_scatter #(.WIDTH(WIDTH)) reduce(.clk,.rst_n,.scatter_valid(state==SCATTER),
        .scatter_stream(streams[lane*7+:7]),
        .scatter_channel(channel+12'(row_idx)),.scatter_first(group_first[lane]),
        .scatter_prob(group_prob[lane*32+:32]),
        .scatter_value(result[(int'(lane)*OUT+int'(row_idx))*32+:WIDTH*32]),
        .sum_valid,.sum_value,.sum_addr);
    always_ff @(posedge clk) begin
        final_write<={final_write[4:0],end_scatter};
        if (!rst_n) state<=IDLE;
        else case (state)
            IDLE: if (launch) begin
                bank<=run_bank; replay<=run_replay;
                release_group<=!run_dense && run_release;
                rewind_expert<=run_rewind;
                scatter<=!run_dense && run_scatter;
                streams<=run_dense ? dense_stream : group_stream;
                mask<=run_dense ? dense_mask : group_mask;
                channel<=run_channel; result_layer<=weight_layer;
                index<=0; phase<=0; lane<=0; row_idx<=0; state<=ISSUE;
            end
            ISSUE: if (issue || !weight_ready) begin
                phase<=phase==2 ? 0 : phase+1'b1;
                if (phase==2) index<=index+1'b1;
                if (issue && weight_last) state<=ACC;
            end
            ACC: if (finish[6]) state<=scatter ? SCATTER : RESULT;
            SCATTER: begin
                if (last_row) begin row_idx<=0; lane<=lane+1'b1; end
                else row_idx<=row_idx+$clog2(OUT)'(WIDTH);
                if (end_scatter) state<=WAIT_SUM;
            end
            WAIT_SUM: if (final_write[5]) state<=RESULT;
            RESULT: if (result_ready) state<=IDLE;
            default: state<=IDLE;
        endcase
    end
endmodule
`default_nettype wire
