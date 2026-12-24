// Fourteen stages. The quarter-wave tables and 16-bit phase convention
// match rtl/attn/rope_yarn.sv. Stage 3 registers quadrant selection.
module glm54_rope_pair (
    input logic clk, rst_n, in_valid,
    input logic [31:0] x0, x1,
    input logic [15:0] phi,
    output logic out_valid,
    output logic [31:0] y0, y1
);
    function automatic logic [15:0] sin_val_rom(input logic [5:0] idx);
        case (idx)
            6'd 0: sin_val_rom = 16'd    0; 6'd 1: sin_val_rom = 16'd 1608; 6'd 2: sin_val_rom = 16'd 3216; 6'd 3: sin_val_rom = 16'd 4821;
            6'd 4: sin_val_rom = 16'd 6424; 6'd 5: sin_val_rom = 16'd 8022; 6'd 6: sin_val_rom = 16'd 9616; 6'd 7: sin_val_rom = 16'd11204;
            6'd 8: sin_val_rom = 16'd12785; 6'd 9: sin_val_rom = 16'd14359; 6'd10: sin_val_rom = 16'd15924; 6'd11: sin_val_rom = 16'd17479;
            6'd12: sin_val_rom = 16'd19024; 6'd13: sin_val_rom = 16'd20557; 6'd14: sin_val_rom = 16'd22078; 6'd15: sin_val_rom = 16'd23586;
            6'd16: sin_val_rom = 16'd25080; 6'd17: sin_val_rom = 16'd26558; 6'd18: sin_val_rom = 16'd28020; 6'd19: sin_val_rom = 16'd29466;
            6'd20: sin_val_rom = 16'd30893; 6'd21: sin_val_rom = 16'd32303; 6'd22: sin_val_rom = 16'd33692; 6'd23: sin_val_rom = 16'd35062;
            6'd24: sin_val_rom = 16'd36410; 6'd25: sin_val_rom = 16'd37736; 6'd26: sin_val_rom = 16'd39040; 6'd27: sin_val_rom = 16'd40320;
            6'd28: sin_val_rom = 16'd41576; 6'd29: sin_val_rom = 16'd42806; 6'd30: sin_val_rom = 16'd44011; 6'd31: sin_val_rom = 16'd45190;
            6'd32: sin_val_rom = 16'd46341; 6'd33: sin_val_rom = 16'd47464; 6'd34: sin_val_rom = 16'd48559; 6'd35: sin_val_rom = 16'd49624;
            6'd36: sin_val_rom = 16'd50660; 6'd37: sin_val_rom = 16'd51665; 6'd38: sin_val_rom = 16'd52639; 6'd39: sin_val_rom = 16'd53581;
            6'd40: sin_val_rom = 16'd54491; 6'd41: sin_val_rom = 16'd55368; 6'd42: sin_val_rom = 16'd56212; 6'd43: sin_val_rom = 16'd57022;
            6'd44: sin_val_rom = 16'd57798; 6'd45: sin_val_rom = 16'd58538; 6'd46: sin_val_rom = 16'd59244; 6'd47: sin_val_rom = 16'd59914;
            6'd48: sin_val_rom = 16'd60547; 6'd49: sin_val_rom = 16'd61145; 6'd50: sin_val_rom = 16'd61705; 6'd51: sin_val_rom = 16'd62228;
            6'd52: sin_val_rom = 16'd62714; 6'd53: sin_val_rom = 16'd63162; 6'd54: sin_val_rom = 16'd63572; 6'd55: sin_val_rom = 16'd63944;
            6'd56: sin_val_rom = 16'd64277; 6'd57: sin_val_rom = 16'd64571; 6'd58: sin_val_rom = 16'd64827; 6'd59: sin_val_rom = 16'd65043;
            6'd60: sin_val_rom = 16'd65220; 6'd61: sin_val_rom = 16'd65358; 6'd62: sin_val_rom = 16'd65457; 6'd63: sin_val_rom = 16'd65516;
            default: sin_val_rom = 16'd65516;
        endcase
    endfunction

    function automatic logic [10:0] sin_delta_rom(input logic [5:0] idx);
        case (idx)
            6'd 0: sin_delta_rom = 11'd1608; 6'd 1: sin_delta_rom = 11'd1607; 6'd 2: sin_delta_rom = 11'd1605; 6'd 3: sin_delta_rom = 11'd1603;
            6'd 4: sin_delta_rom = 11'd1599; 6'd 5: sin_delta_rom = 11'd1594; 6'd 6: sin_delta_rom = 11'd1588; 6'd 7: sin_delta_rom = 11'd1581;
            6'd 8: sin_delta_rom = 11'd1574; 6'd 9: sin_delta_rom = 11'd1565; 6'd10: sin_delta_rom = 11'd1555; 6'd11: sin_delta_rom = 11'd1545;
            6'd12: sin_delta_rom = 11'd1533; 6'd13: sin_delta_rom = 11'd1521; 6'd14: sin_delta_rom = 11'd1508; 6'd15: sin_delta_rom = 11'd1493;
            6'd16: sin_delta_rom = 11'd1478; 6'd17: sin_delta_rom = 11'd1462; 6'd18: sin_delta_rom = 11'd1445; 6'd19: sin_delta_rom = 11'd1428;
            6'd20: sin_delta_rom = 11'd1409; 6'd21: sin_delta_rom = 11'd1390; 6'd22: sin_delta_rom = 11'd1369; 6'd23: sin_delta_rom = 11'd1348;
            6'd24: sin_delta_rom = 11'd1326; 6'd25: sin_delta_rom = 11'd1304; 6'd26: sin_delta_rom = 11'd1280; 6'd27: sin_delta_rom = 11'd1256;
            6'd28: sin_delta_rom = 11'd1231; 6'd29: sin_delta_rom = 11'd1205; 6'd30: sin_delta_rom = 11'd1178; 6'd31: sin_delta_rom = 11'd1151;
            6'd32: sin_delta_rom = 11'd1123; 6'd33: sin_delta_rom = 11'd1095; 6'd34: sin_delta_rom = 11'd1065; 6'd35: sin_delta_rom = 11'd1036;
            6'd36: sin_delta_rom = 11'd1005; 6'd37: sin_delta_rom = 11'd 974; 6'd38: sin_delta_rom = 11'd 942; 6'd39: sin_delta_rom = 11'd 910;
            6'd40: sin_delta_rom = 11'd 877; 6'd41: sin_delta_rom = 11'd 844; 6'd42: sin_delta_rom = 11'd 810; 6'd43: sin_delta_rom = 11'd 776;
            6'd44: sin_delta_rom = 11'd 741; 6'd45: sin_delta_rom = 11'd 705; 6'd46: sin_delta_rom = 11'd 670; 6'd47: sin_delta_rom = 11'd 634;
            6'd48: sin_delta_rom = 11'd 597; 6'd49: sin_delta_rom = 11'd 560; 6'd50: sin_delta_rom = 11'd 523; 6'd51: sin_delta_rom = 11'd 486;
            6'd52: sin_delta_rom = 11'd 448; 6'd53: sin_delta_rom = 11'd 410; 6'd54: sin_delta_rom = 11'd 372; 6'd55: sin_delta_rom = 11'd 333;
            6'd56: sin_delta_rom = 11'd 294; 6'd57: sin_delta_rom = 11'd 256; 6'd58: sin_delta_rom = 11'd 216; 6'd59: sin_delta_rom = 11'd 177;
            6'd60: sin_delta_rom = 11'd 138; 6'd61: sin_delta_rom = 11'd  99; 6'd62: sin_delta_rom = 11'd  59; 6'd63: sin_delta_rom = 11'd  20;
            default: sin_delta_rom = 11'd  20;
        endcase
    endfunction

    wire [13:0] reverse_phase = -phi[13:0];
    logic [15:0] sv, cv;
    logic [10:0] sd, cd;
    logic [7:0] sf, cf;
    logic [1:0] quadrant, quad_d;
    logic endpoint;
    logic [16:0] s, c, cosine, sine;
    logic neg_c, neg_s;
    logic [31:0] a [0:2], b [0:2];
    logic [13:0] valid;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) valid <= 0;
        else valid <= {valid[12:0],in_valid};
    assign out_valid = valid[13];

    always_ff @(posedge clk) begin
        a[0] <= x0;
        b[0] <= x1;
        for (int i=1; i<3; i++) begin
            a[i] <= a[i-1];
            b[i] <= b[i-1];
        end
        quadrant <= phi[15:14];
        endpoint <= phi[13:0]==0;
        sv <= sin_val_rom(phi[13:8]);
        sd <= sin_delta_rom(phi[13:8]);
        sf <= phi[7:0];
        cv <= sin_val_rom(reverse_phase[13:8]);
        cd <= sin_delta_rom(reverse_phase[13:8]);
        cf <= reverse_phase[7:0];
        quad_d <= quadrant;
        s <= {1'b0,sv}+17'((sd*sf+20'd128)>>8);
        c <= endpoint ? 17'd65536 : {1'b0,cv}+17'((cd*cf+20'd128)>>8);
        cosine <= quad_d[0] ? s : c;
        sine <= quad_d[0] ? c : s;
        neg_c <= ^quad_d;
        neg_s <= quad_d[1];
    end
    wire [24:0] ma = |a[2][30:23] ? {2'b01,a[2][22:0]} : 0;
    wire [24:0] mb = |b[2][30:23] ? {2'b01,b[2][22:0]} : 0;
    wire [49:0] ac, bs, asine, bc;
    glm54_mul25 m0(.clk,.a(ma),.b({8'd0,cosine}),.product(ac));
    glm54_mul25 m1(.clk,.a(mb),.b({8'd0,sine}),.product(bs));
    glm54_mul25 m2(.clk,.a(ma),.b({8'd0,sine}),.product(asine));
    glm54_mul25 m3(.clk,.a(mb),.b({8'd0,cosine}),.product(bc));
    wire unused_high = |{ac[49:40],bs[49:40],asine[49:40],bc[49:40]};
    logic [7:0] ea [0:2], eb [0:2];
    logic [3:0] signs [0:2];
    always_ff @(posedge clk) begin
        ea[0] <= a[2][30:23];
        eb[0] <= b[2][30:23];
        signs[0] <= {a[2][31]^neg_c,~(b[2][31]^neg_s),a[2][31]^neg_s,b[2][31]^neg_c};
        for (int i=1; i<3; i++) begin
            ea[i] <= ea[i-1];
            eb[i] <= eb[i-1];
            signs[i] <= signs[i-1];
        end
    end
    glm54_rope_sum real_part(.clk,.a(ac[39:0]),.b(bs[39:0]),.ea(ea[2]),.eb(eb[2]),
                             .signs(signs[2][3:2]),.y(y0));
    glm54_rope_sum imag_part(.clk,.a(asine[39:0]),.b(bc[39:0]),.ea(ea[2]),.eb(eb[2]),
                             .signs(signs[2][1:0]),.y(y1));
endmodule
