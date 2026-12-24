// GLM SwiGLU: gate * sigmoid(gate) * up. Use the repository's sigmoid
// samples, with unit slope on the input and no bias on the up branch.
module glm54_swiglu (
    input logic clk, rst_n, in_valid,
    input logic [31:0] gate, up,
    output logic out_valid,
    output logic [31:0] out
);
    // {Q1.16 base, Q0.16 delta} from model.swiglu.PWL_{VAL,DELTA}_ROM.
    function automatic logic [28:0] coeff(input logic [5:0] idx);
        case (idx)
            6'd0: coeff = {17'd32768,12'd2555};
            6'd1: coeff = {17'd35323,12'd2524};
            6'd2: coeff = {17'd37847,12'd2464};
            6'd3: coeff = {17'd40310,12'd2377};
            6'd4: coeff = {17'd42687,12'd2267};
            6'd5: coeff = {17'd44954,12'd2139};
            6'd6: coeff = {17'd47094,12'd1998};
            6'd7: coeff = {17'd49092,12'd1849};
            6'd8: coeff = {17'd50941,12'd1696};
            6'd9: coeff = {17'd52637,12'd1543};
            6'd10: coeff = {17'd54179,12'd1393};
            6'd11: coeff = {17'd55572,12'd1250};
            6'd12: coeff = {17'd56822,12'd1114};
            6'd13: coeff = {17'd57936,12'd988};
            6'd14: coeff = {17'd58925,12'd873};
            6'd15: coeff = {17'd59797,12'd767};
            6'd16: coeff = {17'd60565,12'd672};
            6'd17: coeff = {17'd61237,12'd587};
            6'd18: coeff = {17'd61823,12'd511};
            6'd19: coeff = {17'd62334,12'd444};
            6'd20: coeff = {17'd62778,12'd385};
            6'd21: coeff = {17'd63162,12'd333};
            6'd22: coeff = {17'd63495,12'd287};
            6'd23: coeff = {17'd63782,12'd248};
            6'd24: coeff = {17'd64030,12'd214};
            6'd25: coeff = {17'd64244,12'd184};
            6'd26: coeff = {17'd64427,12'd158};
            6'd27: coeff = {17'd64585,12'd136};
            6'd28: coeff = {17'd64721,12'd117};
            6'd29: coeff = {17'd64838,12'd100};
            6'd30: coeff = {17'd64938,12'd86};
            6'd31: coeff = {17'd65024,12'd74};
            6'd32: coeff = {17'd65097,12'd63};
            6'd33: coeff = {17'd65160,12'd54};
            6'd34: coeff = {17'd65215,12'd46};
            6'd35: coeff = {17'd65261,12'd40};
            6'd36: coeff = {17'd65300,12'd34};
            6'd37: coeff = {17'd65334,12'd29};
            6'd38: coeff = {17'd65364,12'd25};
            6'd39: coeff = {17'd65388,12'd21};
            6'd40: coeff = {17'd65410,12'd18};
            6'd41: coeff = {17'd65428,12'd16};
            6'd42: coeff = {17'd65444,12'd13};
            6'd43: coeff = {17'd65457,12'd11};
            6'd44: coeff = {17'd65468,12'd10};
            6'd45: coeff = {17'd65478,12'd8};
            6'd46: coeff = {17'd65486,12'd7};
            6'd47: coeff = {17'd65494,12'd6};
            6'd48: coeff = {17'd65500,12'd5};
            6'd49: coeff = {17'd65505,12'd4};
            6'd50: coeff = {17'd65509,12'd4};
            6'd51: coeff = {17'd65513,12'd3};
            6'd52: coeff = {17'd65517,12'd3};
            6'd53: coeff = {17'd65519,12'd2};
            6'd54: coeff = {17'd65522,12'd2};
            6'd55: coeff = {17'd65524,12'd2};
            6'd56: coeff = {17'd65526,12'd2};
            6'd57: coeff = {17'd65527,12'd1};
            6'd58: coeff = {17'd65528,12'd1};
            6'd59: coeff = {17'd65530,12'd1};
            6'd60: coeff = {17'd65530,12'd1};
            6'd61: coeff = {17'd65531,12'd1};
            6'd62: coeff = {17'd65532,12'd1};
            6'd63: coeff = {17'd65533,12'd1};
        endcase
    endfunction

    function automatic logic [31:0] pack_sigmoid(input logic [16:0] q);
        logic [23:0] m;
        logic [7:0] e;
        m = {q,7'b0};
        e = 127;
        for (int i=4; i>=0; i--) begin
            if ((m >> (24-(1<<i))) == 0) begin
                m = m << (1<<i);
                e = e - 8'(1<<i);
            end
        end
        pack_sigmoid = m[23] ? {1'b0,e,m[22:0]} : 0;
    endfunction

    logic [31:0] gates [0:5], ups [0:5];
    logic [5:0] valid;
    logic [17:0] q14;
    logic [32:16] position;
    logic [16:0] sigmoid;
    logic [31:0] factor;
    logic [28:0] table_word;
    logic [9:0] frac;
    logic sat, sat_d;
    logic [16:0] base;
    logic [11:0] interpolation;
    wire [16:0] positive = sat_d ? 17'd65536 : base + {5'd0,interpolation};
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) valid <= 0;
        else valid <= {valid[4:0],in_valid};
    end
    always_ff @(posedge clk) begin
        gates[0] <= gate;
        ups[0] <= up;
        for (int i=1; i<6; i++) begin
            gates[i] <= gates[i-1];
            ups[i] <= ups[i-1];
        end
        // Truncate |gate| to Q4.14. Only the sigmoid argument saturates.
        q14 <= gate[30:0] >= 31'h41200000 ? 18'd163840 :
               18'({1'b1,gate[22:0]} >> (8'd136-gate[30:23]));
        position <= q14 == 163840 ? 17'd65536 : 17'((q14 * 33'd26214) >> 16);
        table_word <= coeff(position[31:26]);
        frac <= position[25:16];
        sat <= position[32];
        sat_d <= sat;
        base <= table_word[28:12];
        interpolation <= 12'((table_word[11:0] * frac + 22'd512) >> 10);
        sigmoid <= gates[3][31] ? 17'd65536-positive : positive;
        factor <= pack_sigmoid(sigmoid);
    end
    glm54_scale multiply (
        .clk, .rst_n, .in_valid(valid[5]), .x_in(gates[5]), .w_in(factor),
        .inv_rms(ups[5]), .out_valid, .out
    );
endmodule
