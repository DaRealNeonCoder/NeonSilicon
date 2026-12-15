// rmsnorm_lut: Hardware RMSNorm Inverse Square Root & Scaler for gpt-oss-20b.
//
// Two operations sharing a single 2-cycle 25x13->50-bit multiplier:
//   op = 0 (OP_RSQRT):
//     Computes inv_rms = rsqrt(x_in) via exponent halving + 256-entry 8-bit LUT ROM
//     + 2 fixed-point Q1.23 Newton-Raphson iterations (<= 2 ULP vs exact IEEE 754 FP32
//     across 1e-35..1e35). Latches inv_rms internally and outputs it on `out`.
//   op = 1 (OP_SCALE):
//     Computes out = fp32_mul_ftz(fp32_mul_ftz(x_in, w_in), inv_rms) using the same
//     shared multiplier (IEEE 754 binary32 RNE, subnormals FTZ).
//
// Bit-exact against model/rmsnorm.py:RmsNormModel.
`default_nettype none

module rmsnorm_lut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic        op,        // 0 = OP_RSQRT(x_in), 1 = OP_SCALE(x_in * w_in * inv_rms)
    input  logic [31:0] x_in,
    input  logic [31:0] w_in,
    output logic        out_valid,
    output logic [31:0] out,
    output logic [31:0] inv_rms_out
);
    localparam logic [31:0] QNAN_U32         = 32'h7FC0_0000;
    localparam logic [31:0] PINF_U32         = 32'h7F80_0000;
    localparam logic [31:0] ONE_F32          = 32'h3F80_0000;
    localparam logic [24:0] THREE_HALVES_Q23 = 25'd12582912; // 1.5 * 2^23

    typedef enum logic [3:0] {
        S_IDLE      = 4'd0,
        S_NR_Y2_A   = 4'd1,
        S_NR_Y2_B   = 4'd2,
        S_NR_XY2_A  = 4'd3,
        S_NR_XY2_B  = 4'd4,
        S_NR_MUL_A  = 4'd5,
        S_NR_MUL_B  = 4'd6,
        S_NR_PACK   = 4'd7,
        S_SC_XW_A   = 4'd8,
        S_SC_XW_B   = 4'd9,
        S_SC_FIN_A  = 4'd10,
        S_SC_FIN_B  = 4'd11
    } state_t;

    state_t      state;
    logic        iter_q;       // 0 or 1 (2 Newton iterations)
    logic [31:0] inv_rms_q;

    // NR working registers
    logic signed [7:0] half_exp_q;
    logic [24:0] mx_q;         // Q2.23 in [1, 4)
    logic [23:0] y_q;          // Q1.23 in [0.5, 1.0]
    logic [23:0] y2_q;         // Q1.23
    logic [24:0] corr_q;       // Q2.23

    // SCALE working registers
    logic [31:0] fa_q, fb_q;   // current FP32 multiply operands

    // Shared 2-cycle 25x25 multiplier (one 25x13 multiplier reused across A/B cycles)
    logic [24:0] mul_a, mul_b;
    logic [12:0] mul_b_slice;
    logic [37:0] mul_part;
    logic [37:0] mul_lo_q;
    logic [49:0] mul_prod;

    assign in_ready    = (state == S_IDLE);
    assign inv_rms_out = inv_rms_q;

    // ------------------------------------------------------------------ 256-entry 8-bit rsqrt ROM
    logic [7:0]  x_exp;
    logic [22:0] x_frac;
    logic        x_sign;
    logic signed [8:0] x_exp_unb;
    logic        x_odd_exp;
    logic signed [7:0] x_half_exp;
    logic [7:0]  lut_addr;
    logic [14:0] lut_q15;

    always_comb begin
        x_sign     = x_in[31];
        x_exp      = x_in[30:23];
        x_frac     = x_in[22:0];
        x_exp_unb  = $signed({1'b0, x_exp}) - 9'sd127;
        x_odd_exp  = x_exp_unb[0];
        x_half_exp = 8'((x_exp_unb - {8'd0, x_odd_exp}) >>> 1);
        lut_addr   = {x_odd_exp, x_frac[22:16]};
    end

    always_comb begin
        unique case (lut_addr)
            8'd  0: lut_q15 = 15'd32704; 8'd  1: lut_q15 = 15'd32578; 8'd  2: lut_q15 = 15'd32453; 8'd  3: lut_q15 = 15'd32329;
            8'd  4: lut_q15 = 15'd32207; 8'd  5: lut_q15 = 15'd32086; 8'd  6: lut_q15 = 15'd31966; 8'd  7: lut_q15 = 15'd31848;
            8'd  8: lut_q15 = 15'd31731; 8'd  9: lut_q15 = 15'd31616; 8'd 10: lut_q15 = 15'd31501; 8'd 11: lut_q15 = 15'd31388;
            8'd 12: lut_q15 = 15'd31276; 8'd 13: lut_q15 = 15'd31166; 8'd 14: lut_q15 = 15'd31056; 8'd 15: lut_q15 = 15'd30948;
            8'd 16: lut_q15 = 15'd30840; 8'd 17: lut_q15 = 15'd30734; 8'd 18: lut_q15 = 15'd30629; 8'd 19: lut_q15 = 15'd30525;
            8'd 20: lut_q15 = 15'd30422; 8'd 21: lut_q15 = 15'd30320; 8'd 22: lut_q15 = 15'd30219; 8'd 23: lut_q15 = 15'd30120;
            8'd 24: lut_q15 = 15'd30021; 8'd 25: lut_q15 = 15'd29923; 8'd 26: lut_q15 = 15'd29826; 8'd 27: lut_q15 = 15'd29730;
            8'd 28: lut_q15 = 15'd29635; 8'd 29: lut_q15 = 15'd29540; 8'd 30: lut_q15 = 15'd29447; 8'd 31: lut_q15 = 15'd29354;
            8'd 32: lut_q15 = 15'd29263; 8'd 33: lut_q15 = 15'd29172; 8'd 34: lut_q15 = 15'd29082; 8'd 35: lut_q15 = 15'd28993;
            8'd 36: lut_q15 = 15'd28905; 8'd 37: lut_q15 = 15'd28817; 8'd 38: lut_q15 = 15'd28731; 8'd 39: lut_q15 = 15'd28645;
            8'd 40: lut_q15 = 15'd28560; 8'd 41: lut_q15 = 15'd28475; 8'd 42: lut_q15 = 15'd28392; 8'd 43: lut_q15 = 15'd28309;
            8'd 44: lut_q15 = 15'd28227; 8'd 45: lut_q15 = 15'd28145; 8'd 46: lut_q15 = 15'd28064; 8'd 47: lut_q15 = 15'd27984;
            8'd 48: lut_q15 = 15'd27905; 8'd 49: lut_q15 = 15'd27826; 8'd 50: lut_q15 = 15'd27748; 8'd 51: lut_q15 = 15'd27671;
            8'd 52: lut_q15 = 15'd27594; 8'd 53: lut_q15 = 15'd27518; 8'd 54: lut_q15 = 15'd27442; 8'd 55: lut_q15 = 15'd27368;
            8'd 56: lut_q15 = 15'd27293; 8'd 57: lut_q15 = 15'd27220; 8'd 58: lut_q15 = 15'd27147; 8'd 59: lut_q15 = 15'd27074;
            8'd 60: lut_q15 = 15'd27002; 8'd 61: lut_q15 = 15'd26931; 8'd 62: lut_q15 = 15'd26860; 8'd 63: lut_q15 = 15'd26790;
            8'd 64: lut_q15 = 15'd26720; 8'd 65: lut_q15 = 15'd26651; 8'd 66: lut_q15 = 15'd26582; 8'd 67: lut_q15 = 15'd26514;
            8'd 68: lut_q15 = 15'd26447; 8'd 69: lut_q15 = 15'd26380; 8'd 70: lut_q15 = 15'd26313; 8'd 71: lut_q15 = 15'd26247;
            8'd 72: lut_q15 = 15'd26182; 8'd 73: lut_q15 = 15'd26117; 8'd 74: lut_q15 = 15'd26052; 8'd 75: lut_q15 = 15'd25988;
            8'd 76: lut_q15 = 15'd25924; 8'd 77: lut_q15 = 15'd25861; 8'd 78: lut_q15 = 15'd25799; 8'd 79: lut_q15 = 15'd25736;
            8'd 80: lut_q15 = 15'd25674; 8'd 81: lut_q15 = 15'd25613; 8'd 82: lut_q15 = 15'd25552; 8'd 83: lut_q15 = 15'd25492;
            8'd 84: lut_q15 = 15'd25432; 8'd 85: lut_q15 = 15'd25372; 8'd 86: lut_q15 = 15'd25313; 8'd 87: lut_q15 = 15'd25254;
            8'd 88: lut_q15 = 15'd25196; 8'd 89: lut_q15 = 15'd25138; 8'd 90: lut_q15 = 15'd25080; 8'd 91: lut_q15 = 15'd25023;
            8'd 92: lut_q15 = 15'd24966; 8'd 93: lut_q15 = 15'd24910; 8'd 94: lut_q15 = 15'd24854; 8'd 95: lut_q15 = 15'd24798;
            8'd 96: lut_q15 = 15'd24743; 8'd 97: lut_q15 = 15'd24688; 8'd 98: lut_q15 = 15'd24633; 8'd 99: lut_q15 = 15'd24579;
            8'd100: lut_q15 = 15'd24525; 8'd101: lut_q15 = 15'd24472; 8'd102: lut_q15 = 15'd24419; 8'd103: lut_q15 = 15'd24366;
            8'd104: lut_q15 = 15'd24313; 8'd105: lut_q15 = 15'd24261; 8'd106: lut_q15 = 15'd24209; 8'd107: lut_q15 = 15'd24158;
            8'd108: lut_q15 = 15'd24107; 8'd109: lut_q15 = 15'd24056; 8'd110: lut_q15 = 15'd24005; 8'd111: lut_q15 = 15'd23955;
            8'd112: lut_q15 = 15'd23905; 8'd113: lut_q15 = 15'd23856; 8'd114: lut_q15 = 15'd23807; 8'd115: lut_q15 = 15'd23758;
            8'd116: lut_q15 = 15'd23709; 8'd117: lut_q15 = 15'd23661; 8'd118: lut_q15 = 15'd23613; 8'd119: lut_q15 = 15'd23565;
            8'd120: lut_q15 = 15'd23518; 8'd121: lut_q15 = 15'd23470; 8'd122: lut_q15 = 15'd23423; 8'd123: lut_q15 = 15'd23377;
            8'd124: lut_q15 = 15'd23331; 8'd125: lut_q15 = 15'd23284; 8'd126: lut_q15 = 15'd23239; 8'd127: lut_q15 = 15'd23193;
            8'd128: lut_q15 = 15'd23125; 8'd129: lut_q15 = 15'd23036; 8'd130: lut_q15 = 15'd22947; 8'd131: lut_q15 = 15'd22860;
            8'd132: lut_q15 = 15'd22774; 8'd133: lut_q15 = 15'd22688; 8'd134: lut_q15 = 15'd22604; 8'd135: lut_q15 = 15'd22520;
            8'd136: lut_q15 = 15'd22437; 8'd137: lut_q15 = 15'd22356; 8'd138: lut_q15 = 15'd22275; 8'd139: lut_q15 = 15'd22195;
            8'd140: lut_q15 = 15'd22116; 8'd141: lut_q15 = 15'd22037; 8'd142: lut_q15 = 15'd21960; 8'd143: lut_q15 = 15'd21883;
            8'd144: lut_q15 = 15'd21808; 8'd145: lut_q15 = 15'd21732; 8'd146: lut_q15 = 15'd21658; 8'd147: lut_q15 = 15'd21585;
            8'd148: lut_q15 = 15'd21512; 8'd149: lut_q15 = 15'd21440; 8'd150: lut_q15 = 15'd21368; 8'd151: lut_q15 = 15'd21298;
            8'd152: lut_q15 = 15'd21228; 8'd153: lut_q15 = 15'd21159; 8'd154: lut_q15 = 15'd21090; 8'd155: lut_q15 = 15'd21022;
            8'd156: lut_q15 = 15'd20955; 8'd157: lut_q15 = 15'd20888; 8'd158: lut_q15 = 15'd20822; 8'd159: lut_q15 = 15'd20757;
            8'd160: lut_q15 = 15'd20692; 8'd161: lut_q15 = 15'd20628; 8'd162: lut_q15 = 15'd20564; 8'd163: lut_q15 = 15'd20501;
            8'd164: lut_q15 = 15'd20439; 8'd165: lut_q15 = 15'd20377; 8'd166: lut_q15 = 15'd20316; 8'd167: lut_q15 = 15'd20255;
            8'd168: lut_q15 = 15'd20195; 8'd169: lut_q15 = 15'd20135; 8'd170: lut_q15 = 15'd20076; 8'd171: lut_q15 = 15'd20017;
            8'd172: lut_q15 = 15'd19959; 8'd173: lut_q15 = 15'd19902; 8'd174: lut_q15 = 15'd19845; 8'd175: lut_q15 = 15'd19788;
            8'd176: lut_q15 = 15'd19732; 8'd177: lut_q15 = 15'd19676; 8'd178: lut_q15 = 15'd19621; 8'd179: lut_q15 = 15'd19566;
            8'd180: lut_q15 = 15'd19512; 8'd181: lut_q15 = 15'd19458; 8'd182: lut_q15 = 15'd19405; 8'd183: lut_q15 = 15'd19352;
            8'd184: lut_q15 = 15'd19299; 8'd185: lut_q15 = 15'd19247; 8'd186: lut_q15 = 15'd19196; 8'd187: lut_q15 = 15'd19144;
            8'd188: lut_q15 = 15'd19093; 8'd189: lut_q15 = 15'd19043; 8'd190: lut_q15 = 15'd18993; 8'd191: lut_q15 = 15'd18943;
            8'd192: lut_q15 = 15'd18894; 8'd193: lut_q15 = 15'd18845; 8'd194: lut_q15 = 15'd18797; 8'd195: lut_q15 = 15'd18749;
            8'd196: lut_q15 = 15'd18701; 8'd197: lut_q15 = 15'd18653; 8'd198: lut_q15 = 15'd18606; 8'd199: lut_q15 = 15'd18560;
            8'd200: lut_q15 = 15'd18513; 8'd201: lut_q15 = 15'd18467; 8'd202: lut_q15 = 15'd18422; 8'd203: lut_q15 = 15'd18376;
            8'd204: lut_q15 = 15'd18331; 8'd205: lut_q15 = 15'd18287; 8'd206: lut_q15 = 15'd18242; 8'd207: lut_q15 = 15'd18198;
            8'd208: lut_q15 = 15'd18155; 8'd209: lut_q15 = 15'd18111; 8'd210: lut_q15 = 15'd18068; 8'd211: lut_q15 = 15'd18025;
            8'd212: lut_q15 = 15'd17983; 8'd213: lut_q15 = 15'd17941; 8'd214: lut_q15 = 15'd17899; 8'd215: lut_q15 = 15'd17857;
            8'd216: lut_q15 = 15'd17816; 8'd217: lut_q15 = 15'd17775; 8'd218: lut_q15 = 15'd17734; 8'd219: lut_q15 = 15'd17694;
            8'd220: lut_q15 = 15'd17654; 8'd221: lut_q15 = 15'd17614; 8'd222: lut_q15 = 15'd17574; 8'd223: lut_q15 = 15'd17535;
            8'd224: lut_q15 = 15'd17496; 8'd225: lut_q15 = 15'd17457; 8'd226: lut_q15 = 15'd17418; 8'd227: lut_q15 = 15'd17380;
            8'd228: lut_q15 = 15'd17342; 8'd229: lut_q15 = 15'd17304; 8'd230: lut_q15 = 15'd17267; 8'd231: lut_q15 = 15'd17229;
            8'd232: lut_q15 = 15'd17192; 8'd233: lut_q15 = 15'd17155; 8'd234: lut_q15 = 15'd17119; 8'd235: lut_q15 = 15'd17082;
            8'd236: lut_q15 = 15'd17046; 8'd237: lut_q15 = 15'd17010; 8'd238: lut_q15 = 15'd16974; 8'd239: lut_q15 = 15'd16939;
            8'd240: lut_q15 = 15'd16904; 8'd241: lut_q15 = 15'd16869; 8'd242: lut_q15 = 15'd16834; 8'd243: lut_q15 = 15'd16799;
            8'd244: lut_q15 = 15'd16765; 8'd245: lut_q15 = 15'd16731; 8'd246: lut_q15 = 15'd16697; 8'd247: lut_q15 = 15'd16663;
            8'd248: lut_q15 = 15'd16629; 8'd249: lut_q15 = 15'd16596; 8'd250: lut_q15 = 15'd16563; 8'd251: lut_q15 = 15'd16530;
            8'd252: lut_q15 = 15'd16497; 8'd253: lut_q15 = 15'd16465; 8'd254: lut_q15 = 15'd16432; 8'd255: lut_q15 = 15'd16400;
            default: lut_q15 = 15'd16400;
        endcase
    end

    // ------------------------------------------------------------------ Shared 2-cycle 25x13 multiplier
    logic mul_hi_q;
    always_comb begin
        // Scale operands are also safe defaults when the product is unused.
        mul_a = {2'b01, fa_q[22:0]};
        mul_b = {2'b01, fb_q[22:0]};
        unique case (state)
            S_NR_Y2_A,  S_NR_Y2_B:  begin mul_a = {1'b0, y_q}; mul_b = {1'b0, y_q};  end
            S_NR_XY2_A, S_NR_XY2_B: begin mul_a = mx_q;        mul_b = {1'b0, y2_q}; end
            S_NR_MUL_A, S_NR_MUL_B: begin mul_a = {1'b0, y_q}; mul_b = corr_q;       end
            default: ;
        endcase
        mul_b_slice = mul_hi_q ? {1'b0, mul_b[24:13]} : mul_b[12:0];
        mul_part    = {13'd0, mul_a} * {25'd0, mul_b_slice};
        mul_prod    = {12'd0, mul_lo_q} + {mul_part[36:0], 13'd0};
    end

    // ------------------------------------------------------------------ NR post-mul helpers
    logic [49:0] nr_y2_rnd, nr_xy2_rnd, nr_ymul_rnd;
    logic [24:0] xy2_half_val, corr_next;
    logic [26:0] y_next_raw;
    logic [23:0] y_next_clamped;
    always_comb begin
        nr_y2_rnd      = mul_prod + 50'd4194304;  // + 2^22
        nr_xy2_rnd     = mul_prod + 50'd8388608;  // + 2^23
        nr_ymul_rnd    = mul_prod + 50'd4194304;  // + 2^22
        xy2_half_val   = nr_xy2_rnd[48:24];
        corr_next      = (THREE_HALVES_Q23 > xy2_half_val) ? (THREE_HALVES_Q23 - xy2_half_val) : 25'd0;
        y_next_raw     = nr_ymul_rnd[49:23];
        y_next_clamped = (y_next_raw >= 27'd8388608) ? 24'd8388608 : y_next_raw[23:0];
    end

    // ------------------------------------------------------------------ NR pack helper
    logic [31:0] nr_packed;
    logic        e_tmp_msb_unused;
    always_comb begin
        logic signed [8:0] e_tmp;
        if (y_q[23]) begin
            e_tmp     = 9'sd127 - $signed({half_exp_q[7], half_exp_q});
            nr_packed = {1'b0, e_tmp[7:0], y_q[22:0]};
        end else begin
            e_tmp     = 9'sd126 - $signed({half_exp_q[7], half_exp_q});
            nr_packed = {1'b0, e_tmp[7:0], y_q[21:0], 1'b0};
        end
        e_tmp_msb_unused = e_tmp[8];
    end

    // ------------------------------------------------------------------ FP32 FTZ RNE mul pack helper
    logic [31:0] fp_mul_res;
    always_comb begin
        logic        sa, sb, s_out;
        logic [7:0]  ea, eb;
        logic [22:0] fa, fb;
        logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;
        logic [23:0] m24;
        logic        guard, sticky, rup;
        logic [24:0] mr;
        logic signed [9:0] e_base, e_final;
        logic [22:0] frac;

        sa = fa_q[31]; ea = fa_q[30:23]; fa = fa_q[22:0];
        sb = fb_q[31]; eb = fb_q[30:23]; fb = fb_q[22:0];
        s_out  = sa ^ sb;
        a_nan  = (ea == 8'd255) && (fa != 23'd0);
        b_nan  = (eb == 8'd255) && (fb != 23'd0);
        a_inf  = (ea == 8'd255) && (fa == 23'd0);
        b_inf  = (eb == 8'd255) && (fb == 23'd0);
        a_zero = (ea == 8'd0);
        b_zero = (eb == 8'd0);

        if (mul_prod[47]) begin
            m24    = mul_prod[47:24];
            guard  = mul_prod[23];
            sticky = |mul_prod[22:0];
            e_base = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd126;
        end else begin
            m24    = mul_prod[46:23];
            guard  = mul_prod[22];
            sticky = |mul_prod[21:0];
            e_base = $signed({2'b00, ea}) + $signed({2'b00, eb}) - 10'sd127;
        end
        rup     = guard & (sticky | m24[0]);
        mr      = {1'b0, m24} + {24'd0, rup};
        e_final = e_base + (mr[24] ? 10'sd1 : 10'sd0);
        frac    = mr[24] ? mr[23:1] : mr[22:0];

        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) begin
            fp_mul_res = QNAN_U32;
        end else if (a_inf || b_inf) begin
            fp_mul_res = {s_out, PINF_U32[30:0]};
        end else if (a_zero || b_zero) begin
            fp_mul_res = 32'd0;
        end else if (e_final >= 10'sd255) begin
            fp_mul_res = {s_out, PINF_U32[30:0]};
        end else if (e_final <= 10'sd0) begin
            fp_mul_res = 32'd0;
        end else begin
            fp_mul_res = {s_out, e_final[7:0], frac};
        end
    end

    // ------------------------------------------------------------------ FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state     <= S_IDLE;
            iter_q    <= 1'b0;
            mul_hi_q  <= 1'b0;
            inv_rms_q <= ONE_F32;
            out_valid <= 1'b0;
            out       <= 32'd0;
        end else begin
            // Each A state is followed by its high-half B state. Register
            // the half select so it can drive the multiplier directly.
            mul_hi_q <= (state == S_NR_Y2_A) || (state == S_NR_XY2_A) ||
                        (state == S_NR_MUL_A) || (state == S_SC_XW_A) || (state == S_SC_FIN_A);
            out_valid <= 1'b0;
            unique case (state)
                S_IDLE: begin
                    if (in_valid) begin
                        if (!op) begin
                            // OP_RSQRT: check specials immediately (1-cycle fast path)
                            if (x_exp == 8'd255) begin
                                out_valid <= 1'b1;
                                if (x_frac != 23'd0 || x_sign) begin
                                    out       <= QNAN_U32;
                                    inv_rms_q <= QNAN_U32;
                                end else begin
                                    out       <= 32'd0;
                                    inv_rms_q <= 32'd0;
                                end
                            end else if (x_exp == 8'd0) begin
                                out_valid <= 1'b1;
                                out       <= PINF_U32;
                                inv_rms_q <= PINF_U32;
                            end else if (x_sign) begin
                                out_valid <= 1'b1;
                                out       <= QNAN_U32;
                                inv_rms_q <= QNAN_U32;
                            end else begin
                                iter_q <= 1'b0;
                                state  <= S_NR_Y2_A;
                            end
                        end else begin
                            // OP_SCALE: x_in * w_in * inv_rms_q
                            state <= S_SC_XW_A;
                        end
                    end
                end

                S_NR_Y2_A:  state <= S_NR_Y2_B;
                S_NR_Y2_B:  state <= S_NR_XY2_A;
                S_NR_XY2_A: state <= S_NR_XY2_B;
                S_NR_XY2_B: state <= S_NR_MUL_A;
                S_NR_MUL_A: state <= S_NR_MUL_B;
                S_NR_MUL_B: begin
                    if (iter_q == 1'b0) begin
                        iter_q <= 1'b1;
                        state  <= S_NR_Y2_A;
                    end else begin
                        state  <= S_NR_PACK;
                    end
                end
                S_NR_PACK: begin
                    inv_rms_q <= nr_packed;
                    out       <= nr_packed;
                    out_valid <= 1'b1;
                    state     <= S_IDLE;
                end

                S_SC_XW_A:  state <= S_SC_XW_B;
                S_SC_XW_B:  state <= S_SC_FIN_A;
                S_SC_FIN_A: state <= S_SC_FIN_B;
                S_SC_FIN_B: begin
                    out       <= fp_mul_res;
                    out_valid <= 1'b1;
                    state     <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // Datapath registers (written before read, no reset needed)
    always_ff @(posedge clk) begin
        unique case (state)
            S_IDLE: if (in_valid) begin
                if (!op) begin
                    half_exp_q <= x_half_exp;
                    mx_q       <= x_odd_exp ? {1'b1, x_frac, 1'b0} : {2'b01, x_frac};
                    y_q        <= {1'b0, lut_q15, 8'd0};
                end else begin
                    fa_q <= x_in;
                    fb_q <= w_in;
                end
            end
            S_NR_Y2_A, S_NR_XY2_A, S_NR_MUL_A, S_SC_XW_A, S_SC_FIN_A: begin
                mul_lo_q <= mul_part;
            end
            S_NR_Y2_B:  y2_q   <= nr_y2_rnd[46:23];
            S_NR_XY2_B: corr_q <= corr_next;
            S_NR_MUL_B: y_q    <= y_next_clamped;
            S_SC_XW_B: begin
                fa_q <= fp_mul_res;
                fb_q <= inv_rms_q;
            end
            default: ;
        endcase
    end

    // Sink truncated rounding bits cleanly for Verilator -Wall
    logic _unused_ok;
    assign _unused_ok = &{1'b0, e_tmp_msb_unused,
                          nr_y2_rnd[49:47], nr_y2_rnd[22:0],
                          nr_xy2_rnd[49], nr_xy2_rnd[23:0],
                          nr_ymul_rnd[22:0]};

`ifdef FORMAL
    // Formal properties:
    // 1. Bounded liveness: unit returns to IDLE within <= 13 cycles from any accepted job
    // 2. Handshake discipline: in_ready == (state == S_IDLE), out_valid only fires on completion
    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;
    always_comb if (!f_past_valid) assume (!rst_n);

    logic [3:0] f_busy_cnt;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) f_busy_cnt <= 4'd0;
        else        f_busy_cnt <= (state != S_IDLE) ? (f_busy_cnt + 4'd1) : 4'd0;
    end

    always_comb if (f_past_valid && rst_n) begin
        assert (f_busy_cnt <= 4'd13);
        assert (in_ready == (state == S_IDLE));
        assert (mul_hi_q == ((state == S_NR_Y2_B) || (state == S_NR_XY2_B) ||
                             (state == S_NR_MUL_B) || (state == S_SC_XW_B) || (state == S_SC_FIN_B)));
        if (state != S_IDLE) assert (!out_valid);
        // State legality (never enters undefined enum values 12..15)
        assert (state <= S_SC_FIN_B);
        // Exact cycle-to-state inductive invariant
        case (state)
            S_IDLE:     assert (f_busy_cnt == 4'd0 || (out_valid && (f_busy_cnt == 4'd4 || f_busy_cnt == 4'd13)));
            S_NR_Y2_A:  assert (f_busy_cnt == (iter_q ? 4'd6  : 4'd0));
            S_NR_Y2_B:  assert (f_busy_cnt == (iter_q ? 4'd7  : 4'd1));
            S_NR_XY2_A: assert (f_busy_cnt == (iter_q ? 4'd8  : 4'd2));
            S_NR_XY2_B: assert (f_busy_cnt == (iter_q ? 4'd9  : 4'd3));
            S_NR_MUL_A: assert (f_busy_cnt == (iter_q ? 4'd10 : 4'd4));
            S_NR_MUL_B: assert (f_busy_cnt == (iter_q ? 4'd11 : 4'd5));
            S_NR_PACK:  assert (f_busy_cnt == 4'd12 && iter_q == 1'b1);
            S_SC_XW_A:  assert (f_busy_cnt == 4'd0);
            S_SC_XW_B:  assert (f_busy_cnt == 4'd1);
            S_SC_FIN_A: assert (f_busy_cnt == 4'd2);
            S_SC_FIN_B: assert (f_busy_cnt == 4'd3);
            default:    assert (1'b0);
        endcase
    end
`endif
endmodule

`default_nettype wire
