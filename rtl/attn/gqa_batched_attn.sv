// Head dimension 64. Each independent ordered KV channel has one prefetch
// slot, which can hold the first position of the next stream. The host issues
// frames in identical order on all channels, exactly context_len beats each.
`default_nettype none
module gqa_batched_attn #(
    parameter int KV=8, GROUP=8,
    localparam int H=KV*GROUP
) (
    input logic clk,rst_n,
    input logic attn_valid,
    output logic attn_ready,
    input logic [6:0] attn_stream,
    input logic [15:0] context_len,
    input logic [H*512-1:0] query,
    input logic [H*32-1:0] sinks,
    input logic [KV-1:0] kv_valid,
    output logic [KV-1:0] kv_ready,
    input logic [KV*512-1:0] keys,values,
    output logic context_valid,
    input logic context_ready,
    output logic [6:0] context_stream,
    output logic [2:0] context_chunk,
    output logic [H*128-1:0] context_data // eight Q8.8 values/head/beat
);
    typedef enum logic [2:0] {IDLE,FETCH,SCORE,FINISH,WAIT_INV,SEND} state_t;
    state_t state;
    logic [KV-1:0] full;
    logic [511:0] k[KV],v[KV],cur_v[KV],score_v[KV],update_v[KV];
    logic [15:0] left;
    logic first,first_update,pending,updating;
    logic [H-1:0] ready;
    assign attn_ready=state==IDLE && (&ready);
    wire start=attn_valid && attn_ready && context_len!=0;
    wire consume=state==FETCH && (&full);
    assign kv_ready=(~full) | {KV{consume}};
    assign context_valid=state==SEND;
    // Overlap the next QK dot and the previous eight P*V chunks with
    // the softmax recurrence. Retire only when every head has finished.
    wire advance=(&ready) && (!updating || context_chunk==7);
    wire score_fire=state==SCORE && advance;
    wire commit=pending && advance;

    // Convert exact signed dot * (1/32)^2 / sqrt(64) to FP32.
    function automatic logic [31:0] score(input logic signed [21:0] dot);
        logic [21:0] mag;
        logic [22:0] norm;
        integer msb;
        mag=dot<0 ? -dot : dot;
        msb=0;
        for (int b=0;b<22;b++) if (mag[b]) msb=b;
        norm=23'(mag)<<(23-msb);
        score=mag==0 ? '0 : {dot[21],8'(114+msb),norm};
    endfunction
    // Softmax coefficients are nonnegative FP32 values in [0,1].
    function automatic logic signed [25:0] q24(input logic [31:0] f);
        if (f[31]) q24=0;
        else if (f[30:23]>=127) q24=26'sd16777216;
        else if (f[30:23]<103) q24=0;
        else q24={2'b00,1'b1,f[22:0]}>>(126-f[30:23]);
    endfunction

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            full<=0; state<=IDLE; context_chunk<=0;
            pending<=0; updating<=0;
        end else begin
            if (updating) begin
                context_chunk<=context_chunk+1'b1;
                if (context_chunk==7) updating<=0;
            end
            if (commit) begin
                first_update<=first; first<=0;
                updating<=1; pending<=0;
            end
            if (score_fire) pending<=1;
            for (int i=0;i<KV;i++) begin
                if (consume) cur_v[i]<=v[i];
                if (score_fire) score_v[i]<=cur_v[i];
                if (commit) update_v[i]<=score_v[i];
                if (kv_ready[i]) begin
                    full[i]<=kv_valid[i];
                    k[i]<=keys[i*512+:512]; v[i]<=values[i*512+:512];
                end
            end
            case (state)
                IDLE: if (start) begin
                    left<=context_len; context_stream<=attn_stream;
                    first<=1; state<=FETCH;
                end
                FETCH: if (consume) state<=SCORE;
                SCORE: if (score_fire) begin
                    left<=left-1'b1;
                    state<=left==1 ? FINISH : FETCH;
                end
                FINISH: if (commit) state<=WAIT_INV;
                WAIT_INV: if ((&ready) && !updating) state<=SEND;
                SEND: if (context_ready) begin
                    context_chunk<=context_chunk+1'b1;
                    if (context_chunk==7) state<=IDLE;
                end
                default: state<=IDLE;
            endcase
        end
    end
    for (genvar h=0;h<H;h++) begin : head
        logic [511:0] q;
        logic signed [21:0] dot,partial;
        logic [31:0] scale,weight,inv;
        always_comb begin
            partial=0;
            for (int j=0;j<64;j++)
                partial=partial+$signed(q[j*8+:8])*$signed(k[h/GROUP][j*8+:8]);
        end
        always_ff @(posedge clk) begin
            if (start) q<=query[h*512+:512];
            if (consume) dot<=partial;
        end
        // All sinks are initialized. Outputs hold after completion even
        // when one head needs extra cycles for a new running maximum.
        online_softmax_sink sm(.clk,.rst_n,.ready(ready[h]),.start,.use_sink(1'b1),
            .score_valid(score_fire),.finalize(state==FINISH && commit),
            .score_in(start ? sinks[h*32+:32] : score(dot)),
            .step_valid(),.scale_old(scale),.weight_t(weight),.m_out(),.l_out(),
            .inv_l_valid(),.inv_l(inv));
        logic signed [25:0] old_q,weight_q;
        always_ff @(posedge clk) if (commit) begin
            old_q<=q24(scale);
            weight_q<=q24(weight);
        end
        for (genvar d=0;d<8;d++) begin : lane
            // 32768 keys x 128 magnitude x 2^24 fits signed 48 bits.
            logic signed [47:0] accum[8];
            wire signed [7:0] val=update_v[h/GROUP][int'(context_chunk)*64+d*8+:8];
            wire signed [25:0] factor=context_valid ? q24(inv) : old_q;
            wire signed [73:0] scaled=accum[context_chunk]*factor;
            wire signed [47:0] term=val*weight_q;
            always_ff @(posedge clk) if (updating)
                accum[context_chunk]<=(first_update ? 48'sd0 : 48'(scaled>>>24))+term;
            assign context_data[h*128+d*16+:16]=16'(scaled>>>45);
        end
    end
endmodule
`default_nettype wire
