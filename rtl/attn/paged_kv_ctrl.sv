// One physical page contains 16 positions for the 12 full-attention layers.
// Sliding layers recycle eight pages per stream in a separate ring region.
// Translation is independent of the queued lifecycle/allocator port.
`default_nettype none
module paged_kv_ctrl #(
    parameter int PAGES=262144, // power of two, up to 128 streams x 32k
    localparam int PW=$clog2(PAGES)
) (
    input logic clk,rst_n,
    input logic cmd_valid,
    output logic cmd_ready,
    input logic [1:0] cmd_op, // 0=open, 1=reserve next token, 2=retire
    input logic [6:0] cmd_stream,
    output logic cmd_done,cmd_error,
    output logic [6:0] done_stream,
    output logic [15:0] done_length,
    input logic lookup_valid,lookup_stall,
    input logic [6:0] lookup_stream,
    input logic [4:0] lookup_layer,
    input logic [14:0] lookup_pos,
    output logic lookup_done,lookup_hit,
    output logic [37:0] kv_byte_offset
);
    logic [8:0] queue[128];
    logic [6:0] rd,wr;
    logic [7:0] used;
    wire [1:0] op=queue[rd][8:7];
    wire [6:0] sid=queue[rd][6:0];
    logic [127:0] active;
    logic [15:0] length[128];
    logic [PW-1:0] pages[262144],free_list[PAGES];
    logic [PW:0] next_page,nfree;
    logic [11:0] reclaim;
    logic [6:0] retiring;
    wire [15:0] len=length[sid];
    wire allocate=op==1 && active[sid] && len<32768 && len[3:0]==0;
    wire exhausted=nfree==0 && next_page==(PW+1)'(PAGES);
    assign cmd_ready=used<128;
    wire push=cmd_valid && cmd_ready;
    // A single background walker returns pages while other streams run.
    wire pop=used!=0 && !(reclaim!=0 &&
        (op==2 || sid==retiring || (allocate && exhausted)));
    wire [15:0] pos={1'b0,lookup_pos};
    wire [15:0] limit=length[lookup_stream];
    logic [18:0] page;
    always_comb begin
        if (lookup_layer[0])
            page=19'(pages[{lookup_stream,lookup_pos[14:4]}]);
        else
            page=19'(PAGES)+19'({lookup_stream,lookup_pos[6:4]});
    end
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rd<=0; wr<=0; used<=0; active<=0; nfree<=0; next_page<=0;
            reclaim<=0; cmd_done<=0; cmd_error<=0;
            lookup_done<=0; lookup_hit<=0;
        end else begin
            if (!lookup_stall) begin
                lookup_done<=lookup_valid;
                lookup_hit<=lookup_valid && active[lookup_stream] && lookup_layer<24 &&
                    pos<limit && (lookup_layer[0] || limit-pos<=128);
                // 8 heads x 64 channels x (K,V) x INT8 = 1024 bytes.
                kv_byte_offset<=((38'(page)*12+38'(lookup_layer[4:1]))*16+
                                 38'(lookup_pos[3:0]))<<10;
            end
            if (push) begin
                queue[wr]<={cmd_op,cmd_stream};
                wr<=wr+1'b1;
            end
            used<=used+8'(push)-8'(pop);
            cmd_done<=pop; cmd_error<=0;
            if (reclaim!=0 && !(pop && allocate)) begin
                free_list[nfree[PW-1:0]]<=pages[{retiring,11'(reclaim-1'b1)}];
                nfree<=nfree+1'b1;
                reclaim<=reclaim-1'b1;
            end
            if (pop) begin
                rd<=rd+1'b1; done_stream<=sid; done_length<=active[sid] ? len : 0;
                case (op)
                    0: if (active[sid]) cmd_error<=1;
                       else begin active[sid]<=1; length[sid]<=0; end
                    1: if (!active[sid] || len==32768 || (allocate && exhausted))
                           cmd_error<=1;
                       else begin
                           length[sid]<=len+1'b1; done_length<=len+1'b1;
                           if (allocate) begin
                               if (nfree!=0) begin
                                   pages[{sid,len[14:4]}]<=free_list[PW'(nfree-1'b1)];
                                   nfree<=nfree-1'b1;
                               end else begin
                                   pages[{sid,len[14:4]}]<=next_page[PW-1:0];
                                   next_page<=next_page+1'b1;
                               end
                           end
                       end
                    2: if (!active[sid]) cmd_error<=1;
                       else begin
                           active[sid]<=0; retiring<=sid; done_length<=0;
                           reclaim<=12'((len+16'd15)>>4);
                       end
                    default: cmd_error<=1;
                endcase
            end
        end
    end
endmodule
`default_nettype wire
