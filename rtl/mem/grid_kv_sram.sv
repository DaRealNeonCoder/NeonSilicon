// One synchronous 1 KiB port per cluster. A lookup carries a store
// payload or the index of the attention engine that requested the pair.
// The page translator holds its result while a pending read cannot retire.
`default_nettype none
module grid_kv_sram #(
    parameter int ENGINES=16, PAGES=8192,
    localparam int DEPTH=(PAGES+128*8)*12*16,
    localparam int EW=$clog2(ENGINES)
) (
    input logic clk,rst_n,
    input logic lookup_valid,store,
    input logic [EW-1:0] engine,
    input logic [8191:0] kv_out,
    output logic lookup_stall,
    input logic lookup_hit,
    input logic [37:0] kv_byte_offset,
    input logic [ENGINES-1:0][7:0] ready,
    output logic [ENGINES-1:0][7:0] valid,
    output logic [4095:0] keys,values
);
    logic wr,pending;
    logic [EW-1:0] dest,owner;
    logic [8191:0] payload;
    wire consume=pending && (&ready[owner]);
    wire read=lookup_hit && !wr;
    assign lookup_stall=read && pending && !consume;
    always_comb begin
        valid='0;
        if (pending) valid[owner]=8'hff;
    end
    // All eight GQA channels start empty and are fed in lockstep.
    always_ff @(posedge clk) begin
        if (!rst_n) pending<=0;
        else begin
            if (consume) pending<=0;
            if (!lookup_stall) begin
                if (lookup_valid) begin
                    wr<=store; dest<=engine;
                    if (store) payload<=kv_out;
                end
                if (read) begin pending<=1; owner<=dest; end
            end
        end
    end
    localparam int AW=$clog2(DEPTH);
    wire [AW-1:0] row=kv_byte_offset[10+:AW];
    wire _unused_ok=&{1'b0,kv_byte_offset};
    for (genvar b=0;b<8;b++) begin : head
        logic [1023:0] ram[DEPTH];
        always_ff @(posedge clk) begin
            if (lookup_hit && wr)
                ram[row]<={payload[4096+b*512+:512],payload[b*512+:512]};
            else if (read && !lookup_stall)
                {values[b*512+:512],keys[b*512+:512]}<=ram[row];
        end
    end
endmodule
`default_nettype wire
