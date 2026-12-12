// Exact block FMA in submission order. Pipeline the independent products,
// keep only alignment, addition and RNE on the FP32 feedback path.
// Same normal/FTZ and sticky overflow contract as mxdot_fma.
`default_nettype none
module grid_acc #(parameter int GROUPS=3) (
    input logic clk, rst_n, clear, valid,
    input logic [1:0] group_id,
    input logic signed [16:0] dot,
    input logic [7:0] e,
    input logic [31:0] dx,
    output logic [GROUPS*32-1:0] sums,
    output logic [GROUPS-1:0] flags
);
    logic [1:0] tag1,tag2,tag3,tag4;
    wire [31:0] acc=sums[tag2*32+:32];
    wire [15:0] mag=dot[16] ? 16'(-dot) : dot[15:0];
    wire signed [9:0] exp_in=$signed({2'b0,dx[30:23]})+$signed({2'b0,e})-10'sd128;
    logic [39:0] product,mant;
    logic signed [9:0] exp1,wt;
    logic v1,v2,o1,o2,s1,s2;
    logic [5:0] leading;
    always_comb begin
        leading=0;
        for (int i=23;i<40;i++) if (product[i]) leading=6'(39-i);
    end
    always_ff @(posedge clk) begin
        tag1<=group_id; tag2<=tag1; tag3<=tag2; tag4<=tag3;
        product<=mag*{1'b1,dx[22:0]};
        exp1<=exp_in;
        s1<=dot[16]^dx[31];
        o1<=dx[30:23]==255 || exp_in>=255;
        mant<=product<<leading;
        wt<=exp1-10'sd111-$signed({4'b0,leading});
        s2<=s1; o2<=o1;
        v1<=rst_n && !clear && valid && mag!=0 && dx[30:23]!=0 && exp_in>0;
        v2<=rst_n && !clear && v1;
    end

    // Magnitudes normalized at bit 39. Three extra low bits allow an
    // exact cancellation when the leading exponents differ by at most one.
    wire [39:0] ma={1'b1,acc[22:0],16'b0};
    wire signed [9:0] wa=$signed({2'b0,acc[30:23]})-10'sd127;
    wire bigger=acc[30:0]!=0 && (wa>wt || (wa==wt && ma>=mant));
    wire [43:0] big={1'b0,bigger ? ma : mant,3'b0};
    wire [43:0] small_mag={1'b0,bigger ? mant : ma,3'b0};
    wire signed [9:0] wb=bigger ? wa : wt;
    wire [9:0] delta=(acc[30:0]==0) ? 10'd511 : (bigger ? wa-wt : wt-wa);
    wire [5:0] shift=(delta>=44) ? 6'd44 : delta[5:0];
    wire [43:0] aligned=small_mag>>shift;
    wire sticky=(acc[30:0]!=0) && |(small_mag & ~(44'hfffffffffff<<shift));
    logic [43:0] a,b;
    logic sub,v3,v4,sticky3,sticky4,sign3,sign4,o3,o4;
    logic signed [9:0] wb3,wb4;
    always_ff @(posedge clk) begin
        v3<=rst_n && !clear && v2;
        a<=big; b<=aligned; sub<=s2^acc[31];
        sign3<=bigger ? acc[31] : s2;
        wb3<=wb; sticky3<=sticky; o3<=o2;
    end
    wire [43:0] total=sub ? a-b-44'(sticky3) : a+b;
    logic [5:0] lz;
    always_comb begin
        lz=44;
        for (int i=0;i<44;i++) if (total[i]) lz=6'(43-i);
    end
    logic [43:0] total4;
    logic [5:0] lz4;
    always_ff @(posedge clk) begin
        v4<=rst_n && !clear && v3;
        total4<=total; lz4<=lz; sign4<=sign3;
        wb4<=wb3; sticky4<=sticky3; o4<=o3;
    end
    wire [43:0] norm=total4<<lz4;
    wire round_up=norm[19] && (norm[20] || (|norm[18:0]) || sticky4);
    wire [24:0] rounded={1'b0,norm[43:20]}+25'(round_up);
    wire signed [10:0] exp_out=11'(wb4)+11'sd128-$signed({5'b0,lz4})+
                                $signed({10'b0,rounded[24]});
    for (genvar g=0;g<GROUPS;g++) begin : bank
        always_ff @(posedge clk) begin
            if (!rst_n || clear) begin
                sums[32*g+:32]<=0; flags[g]<=0;
            end else if (v4 && tag4==g && !flags[g]) begin
                if (o4) flags[g]<=1;
                else if (total4==0 || exp_out<=0) sums[32*g+:32]<=0;
                else if (exp_out>=255) flags[g]<=1;
                else sums[32*g+:32]<={sign4,exp_out[7:0],
                                       rounded[24] ? rounded[23:1] : rounded[22:0]};
            end
        end
    end
endmodule
`default_nettype wire
