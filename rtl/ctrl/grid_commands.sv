// 128-bit host queue, one ordered command per beat. Bulk tensors travel
// on dedicated ports. Host may queue descriptors while execution is busy.
`default_nettype none
module grid_commands #(parameter int WIDTH=128) (
    input logic clk,rst_n,
    input logic host_valid,
    output logic host_ready,
    input logic [127:0] host_data,
    output logic cmd_valid,
    input logic cmd_ready,
    output logic [1:0] cmd_op,
    output logic [6:0] cmd_stream,
    output logic desc_valid,
    input logic desc_ready,
    output logic [37:0] desc_base,
    output logic [8:0] desc_blocks,
    output logic [4:0] desc_layer,
    output logic run_valid,
    input logic run_ready,
    output logic run_dense,run_bank,run_replay,run_release,run_scatter,run_rewind,
    output logic [11:0] run_channel,
    output logic [7:0] dense_mask,
    output logic [55:0] dense_stream,
    output logic invalid_cmd
);
    logic [127:0] fifo[32];
    logic [4:0] rd,wr;
    logic [5:0] used;
    wire [127:0] head=fifo[rd];
    wire _unused_ok=&{1'b0,head[125:82]};
    wire [1:0] op=head[127:126];
    assign {cmd_op,cmd_stream}=head[8:0];
    assign {desc_layer,desc_blocks,desc_base}=head[51:0];
    assign {dense_stream,dense_mask,run_channel,run_rewind,run_scatter,
            run_release,run_replay,run_bank,run_dense}=head[81:0];
    assign host_ready=used<32;
    assign cmd_valid=used!=0 && op==0;
    wire bad_desc=desc_blocks==0 || desc_blocks>256 || desc_base%38'd17408!=0;
    assign desc_valid=used!=0 && op==1 && !bad_desc;
    wire bad_run=run_scatter && (run_channel[$clog2(WIDTH)-1:0]!=0 || run_channel>1024);
    assign run_valid=used!=0 && op==2 && !bad_run;
    assign invalid_cmd=used!=0 && (op==3 || (op==1 && bad_desc) || (op==2 && bad_run));
    wire push=host_valid && host_ready;
    wire pop=invalid_cmd || (cmd_valid && cmd_ready) || (desc_valid && desc_ready) ||
             (run_valid && run_ready);
    always_ff @(posedge clk) begin
        if (!rst_n) begin used<=0; rd<=0; wr<=0; end
        else begin
            if (push) begin fifo[wr]<=host_data; wr<=wr+1'b1; end
            if (pop) rd<=rd+1'b1;
            used<=used+6'(push)-6'(pop);
        end
    end
endmodule
`default_nettype wire
