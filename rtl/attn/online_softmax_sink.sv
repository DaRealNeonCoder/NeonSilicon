// online_softmax_sink: Streaming FlashAttention-style Online Softmax with Attention Sink.
//
// Supports both attention (use_sink=1: initializes m = sink_logit, l = 1.0) and
// MoE Top-4 router softmax (use_sink=0: initializes m = -Inf, l = 0.0).
//
// Arithmetic:
//   - Shared 3-stage FP32 RNE multiplier (subnormals FTZ)
//   - Shared 2-stage FP32 RNE adder/subtractor (subnormals FTZ)
//   - 3-stage 64-segment PWL exp(d) for d <= 0 (log2(e) range reduction + 2^(-f) ROM)
//   - 256-entry reciprocal LUT + 2 FP32 Newton-Raphson iterations for 1/l
//
// Bit-exact against model/softmax.py:OnlineSoftmaxSinkModel.
`default_nettype none

module online_softmax_sink (
    input  logic        clk,
    input  logic        rst_n,
    output logic        ready,
    input  logic        start,
    input  logic        use_sink,
    input  logic        score_valid,
    input  logic        finalize,
    input  logic [31:0] score_in,
    output logic        step_valid,
    output logic [31:0] scale_old,
    output logic [31:0] weight_t,
    output logic [31:0] m_out,
    output logic [31:0] l_out,
    output logic        inv_l_valid,
    output logic [31:0] inv_l
);
    localparam logic [31:0] QNAN_U32  = 32'h7FC0_0000;
    localparam logic [31:0] PINF_U32  = 32'h7F80_0000;
    localparam logic [31:0] NINF_U32  = 32'hFF80_0000;
    localparam logic [31:0] ONE_F32   = 32'h3F80_0000;
    localparam logic [31:0] TWO_F32   = 32'h4000_0000;
    localparam logic [16:0] LOG2E_Q16 = 17'd94548;

    function automatic logic [31:0] fp_to_key(input logic [31:0] bits);
        logic [31:0] norm;
        norm = (bits[30:0] == 31'd0) ? 32'd0 : bits;
        fp_to_key = norm[31] ? ~norm : {1'b1, norm[30:0]};
    endfunction

    function automatic logic [16:0] exp2_val_rom(input logic [5:0] idx);
        case (idx)
            6'd 0: exp2_val_rom = 17'd65536; 6'd 1: exp2_val_rom = 17'd64830; 6'd 2: exp2_val_rom = 17'd64132; 6'd 3: exp2_val_rom = 17'd63441;
            6'd 4: exp2_val_rom = 17'd62757; 6'd 5: exp2_val_rom = 17'd62081; 6'd 6: exp2_val_rom = 17'd61413; 6'd 7: exp2_val_rom = 17'd60751;
            6'd 8: exp2_val_rom = 17'd60097; 6'd 9: exp2_val_rom = 17'd59449; 6'd10: exp2_val_rom = 17'd58809; 6'd11: exp2_val_rom = 17'd58176;
            6'd12: exp2_val_rom = 17'd57549; 6'd13: exp2_val_rom = 17'd56929; 6'd14: exp2_val_rom = 17'd56316; 6'd15: exp2_val_rom = 17'd55709;
            6'd16: exp2_val_rom = 17'd55109; 6'd17: exp2_val_rom = 17'd54515; 6'd18: exp2_val_rom = 17'd53928; 6'd19: exp2_val_rom = 17'd53347;
            6'd20: exp2_val_rom = 17'd52773; 6'd21: exp2_val_rom = 17'd52204; 6'd22: exp2_val_rom = 17'd51642; 6'd23: exp2_val_rom = 17'd51085;
            6'd24: exp2_val_rom = 17'd50535; 6'd25: exp2_val_rom = 17'd49991; 6'd26: exp2_val_rom = 17'd49452; 6'd27: exp2_val_rom = 17'd48920;
            6'd28: exp2_val_rom = 17'd48393; 6'd29: exp2_val_rom = 17'd47871; 6'd30: exp2_val_rom = 17'd47356; 6'd31: exp2_val_rom = 17'd46846;
            6'd32: exp2_val_rom = 17'd46341; 6'd33: exp2_val_rom = 17'd45842; 6'd34: exp2_val_rom = 17'd45348; 6'd35: exp2_val_rom = 17'd44859;
            6'd36: exp2_val_rom = 17'd44376; 6'd37: exp2_val_rom = 17'd43898; 6'd38: exp2_val_rom = 17'd43425; 6'd39: exp2_val_rom = 17'd42958;
            6'd40: exp2_val_rom = 17'd42495; 6'd41: exp2_val_rom = 17'd42037; 6'd42: exp2_val_rom = 17'd41584; 6'd43: exp2_val_rom = 17'd41136;
            6'd44: exp2_val_rom = 17'd40693; 6'd45: exp2_val_rom = 17'd40255; 6'd46: exp2_val_rom = 17'd39821; 6'd47: exp2_val_rom = 17'd39392;
            6'd48: exp2_val_rom = 17'd38968; 6'd49: exp2_val_rom = 17'd38548; 6'd50: exp2_val_rom = 17'd38133; 6'd51: exp2_val_rom = 17'd37722;
            6'd52: exp2_val_rom = 17'd37316; 6'd53: exp2_val_rom = 17'd36914; 6'd54: exp2_val_rom = 17'd36516; 6'd55: exp2_val_rom = 17'd36123;
            6'd56: exp2_val_rom = 17'd35734; 6'd57: exp2_val_rom = 17'd35349; 6'd58: exp2_val_rom = 17'd34968; 6'd59: exp2_val_rom = 17'd34591;
            6'd60: exp2_val_rom = 17'd34219; 6'd61: exp2_val_rom = 17'd33850; 6'd62: exp2_val_rom = 17'd33486; 6'd63: exp2_val_rom = 17'd33125;
            default: exp2_val_rom = 17'd33125;
        endcase
    endfunction

    function automatic logic [9:0] exp2_delta_rom(input logic [5:0] idx);
        case (idx)
            6'd 0: exp2_delta_rom = 10'd706; 6'd 1: exp2_delta_rom = 10'd698; 6'd 2: exp2_delta_rom = 10'd691; 6'd 3: exp2_delta_rom = 10'd683;
            6'd 4: exp2_delta_rom = 10'd676; 6'd 5: exp2_delta_rom = 10'd669; 6'd 6: exp2_delta_rom = 10'd662; 6'd 7: exp2_delta_rom = 10'd654;
            6'd 8: exp2_delta_rom = 10'd647; 6'd 9: exp2_delta_rom = 10'd640; 6'd10: exp2_delta_rom = 10'd633; 6'd11: exp2_delta_rom = 10'd627;
            6'd12: exp2_delta_rom = 10'd620; 6'd13: exp2_delta_rom = 10'd613; 6'd14: exp2_delta_rom = 10'd607; 6'd15: exp2_delta_rom = 10'd600;
            6'd16: exp2_delta_rom = 10'd594; 6'd17: exp2_delta_rom = 10'd587; 6'd18: exp2_delta_rom = 10'd581; 6'd19: exp2_delta_rom = 10'd575;
            6'd20: exp2_delta_rom = 10'd568; 6'd21: exp2_delta_rom = 10'd562; 6'd22: exp2_delta_rom = 10'd556; 6'd23: exp2_delta_rom = 10'd550;
            6'd24: exp2_delta_rom = 10'd544; 6'd25: exp2_delta_rom = 10'd539; 6'd26: exp2_delta_rom = 10'd533; 6'd27: exp2_delta_rom = 10'd527;
            6'd28: exp2_delta_rom = 10'd521; 6'd29: exp2_delta_rom = 10'd516; 6'd30: exp2_delta_rom = 10'd510; 6'd31: exp2_delta_rom = 10'd505;
            6'd32: exp2_delta_rom = 10'd499; 6'd33: exp2_delta_rom = 10'd494; 6'd34: exp2_delta_rom = 10'd488; 6'd35: exp2_delta_rom = 10'd483;
            6'd36: exp2_delta_rom = 10'd478; 6'd37: exp2_delta_rom = 10'd473; 6'd38: exp2_delta_rom = 10'd468; 6'd39: exp2_delta_rom = 10'd463;
            6'd40: exp2_delta_rom = 10'd458; 6'd41: exp2_delta_rom = 10'd453; 6'd42: exp2_delta_rom = 10'd448; 6'd43: exp2_delta_rom = 10'd443;
            6'd44: exp2_delta_rom = 10'd438; 6'd45: exp2_delta_rom = 10'd434; 6'd46: exp2_delta_rom = 10'd429; 6'd47: exp2_delta_rom = 10'd424;
            6'd48: exp2_delta_rom = 10'd420; 6'd49: exp2_delta_rom = 10'd415; 6'd50: exp2_delta_rom = 10'd411; 6'd51: exp2_delta_rom = 10'd406;
            6'd52: exp2_delta_rom = 10'd402; 6'd53: exp2_delta_rom = 10'd398; 6'd54: exp2_delta_rom = 10'd393; 6'd55: exp2_delta_rom = 10'd389;
            6'd56: exp2_delta_rom = 10'd385; 6'd57: exp2_delta_rom = 10'd381; 6'd58: exp2_delta_rom = 10'd377; 6'd59: exp2_delta_rom = 10'd373;
            6'd60: exp2_delta_rom = 10'd369; 6'd61: exp2_delta_rom = 10'd365; 6'd62: exp2_delta_rom = 10'd361; 6'd63: exp2_delta_rom = 10'd357;
            default: exp2_delta_rom = 10'd357;
        endcase
    endfunction

    function automatic logic [15:0] rcp_lut_rom(input logic [7:0] idx);
        case (idx)
            8'd  0: rcp_lut_rom = 16'd65408; 8'd  1: rcp_lut_rom = 16'd65154; 8'd  2: rcp_lut_rom = 16'd64902; 8'd  3: rcp_lut_rom = 16'd64652;
            8'd  4: rcp_lut_rom = 16'd64404; 8'd  5: rcp_lut_rom = 16'd64158; 8'd  6: rcp_lut_rom = 16'd63913; 8'd  7: rcp_lut_rom = 16'd63671;
            8'd  8: rcp_lut_rom = 16'd63430; 8'd  9: rcp_lut_rom = 16'd63191; 8'd 10: rcp_lut_rom = 16'd62954; 8'd 11: rcp_lut_rom = 16'd62719;
            8'd 12: rcp_lut_rom = 16'd62485; 8'd 13: rcp_lut_rom = 16'd62253; 8'd 14: rcp_lut_rom = 16'd62023; 8'd 15: rcp_lut_rom = 16'd61795;
            8'd 16: rcp_lut_rom = 16'd61568; 8'd 17: rcp_lut_rom = 16'd61343; 8'd 18: rcp_lut_rom = 16'd61119; 8'd 19: rcp_lut_rom = 16'd60897;
            8'd 20: rcp_lut_rom = 16'd60677; 8'd 21: rcp_lut_rom = 16'd60458; 8'd 22: rcp_lut_rom = 16'd60241; 8'd 23: rcp_lut_rom = 16'd60026;
            8'd 24: rcp_lut_rom = 16'd59812; 8'd 25: rcp_lut_rom = 16'd59599; 8'd 26: rcp_lut_rom = 16'd59388; 8'd 27: rcp_lut_rom = 16'd59179;
            8'd 28: rcp_lut_rom = 16'd58971; 8'd 29: rcp_lut_rom = 16'd58764; 8'd 30: rcp_lut_rom = 16'd58559; 8'd 31: rcp_lut_rom = 16'd58356;
            8'd 32: rcp_lut_rom = 16'd58153; 8'd 33: rcp_lut_rom = 16'd57952; 8'd 34: rcp_lut_rom = 16'd57753; 8'd 35: rcp_lut_rom = 16'd57555;
            8'd 36: rcp_lut_rom = 16'd57358; 8'd 37: rcp_lut_rom = 16'd57163; 8'd 38: rcp_lut_rom = 16'd56968; 8'd 39: rcp_lut_rom = 16'd56776;
            8'd 40: rcp_lut_rom = 16'd56584; 8'd 41: rcp_lut_rom = 16'd56394; 8'd 42: rcp_lut_rom = 16'd56205; 8'd 43: rcp_lut_rom = 16'd56017;
            8'd 44: rcp_lut_rom = 16'd55831; 8'd 45: rcp_lut_rom = 16'd55646; 8'd 46: rcp_lut_rom = 16'd55462; 8'd 47: rcp_lut_rom = 16'd55279;
            8'd 48: rcp_lut_rom = 16'd55098; 8'd 49: rcp_lut_rom = 16'd54917; 8'd 50: rcp_lut_rom = 16'd54738; 8'd 51: rcp_lut_rom = 16'd54560;
            8'd 52: rcp_lut_rom = 16'd54383; 8'd 53: rcp_lut_rom = 16'd54207; 8'd 54: rcp_lut_rom = 16'd54033; 8'd 55: rcp_lut_rom = 16'd53859;
            8'd 56: rcp_lut_rom = 16'd53687; 8'd 57: rcp_lut_rom = 16'd53516; 8'd 58: rcp_lut_rom = 16'd53346; 8'd 59: rcp_lut_rom = 16'd53177;
            8'd 60: rcp_lut_rom = 16'd53009; 8'd 61: rcp_lut_rom = 16'd52842; 8'd 62: rcp_lut_rom = 16'd52676; 8'd 63: rcp_lut_rom = 16'd52511;
            8'd 64: rcp_lut_rom = 16'd52347; 8'd 65: rcp_lut_rom = 16'd52184; 8'd 66: rcp_lut_rom = 16'd52022; 8'd 67: rcp_lut_rom = 16'd51862;
            8'd 68: rcp_lut_rom = 16'd51702; 8'd 69: rcp_lut_rom = 16'd51543; 8'd 70: rcp_lut_rom = 16'd51385; 8'd 71: rcp_lut_rom = 16'd51228;
            8'd 72: rcp_lut_rom = 16'd51072; 8'd 73: rcp_lut_rom = 16'd50917; 8'd 74: rcp_lut_rom = 16'd50763; 8'd 75: rcp_lut_rom = 16'd50610;
            8'd 76: rcp_lut_rom = 16'd50458; 8'd 77: rcp_lut_rom = 16'd50306; 8'd 78: rcp_lut_rom = 16'd50156; 8'd 79: rcp_lut_rom = 16'd50007;
            8'd 80: rcp_lut_rom = 16'd49858; 8'd 81: rcp_lut_rom = 16'd49710; 8'd 82: rcp_lut_rom = 16'd49563; 8'd 83: rcp_lut_rom = 16'd49417;
            8'd 84: rcp_lut_rom = 16'd49272; 8'd 85: rcp_lut_rom = 16'd49128; 8'd 86: rcp_lut_rom = 16'd48985; 8'd 87: rcp_lut_rom = 16'd48842;
            8'd 88: rcp_lut_rom = 16'd48700; 8'd 89: rcp_lut_rom = 16'd48559; 8'd 90: rcp_lut_rom = 16'd48419; 8'd 91: rcp_lut_rom = 16'd48280;
            8'd 92: rcp_lut_rom = 16'd48141; 8'd 93: rcp_lut_rom = 16'd48003; 8'd 94: rcp_lut_rom = 16'd47867; 8'd 95: rcp_lut_rom = 16'd47730;
            8'd 96: rcp_lut_rom = 16'd47595; 8'd 97: rcp_lut_rom = 16'd47460; 8'd 98: rcp_lut_rom = 16'd47326; 8'd 99: rcp_lut_rom = 16'd47193;
            8'd100: rcp_lut_rom = 16'd47061; 8'd101: rcp_lut_rom = 16'd46929; 8'd102: rcp_lut_rom = 16'd46798; 8'd103: rcp_lut_rom = 16'd46668;
            8'd104: rcp_lut_rom = 16'd46539; 8'd105: rcp_lut_rom = 16'd46410; 8'd106: rcp_lut_rom = 16'd46282; 8'd107: rcp_lut_rom = 16'd46155;
            8'd108: rcp_lut_rom = 16'd46028; 8'd109: rcp_lut_rom = 16'd45902; 8'd110: rcp_lut_rom = 16'd45777; 8'd111: rcp_lut_rom = 16'd45652;
            8'd112: rcp_lut_rom = 16'd45528; 8'd113: rcp_lut_rom = 16'd45405; 8'd114: rcp_lut_rom = 16'd45283; 8'd115: rcp_lut_rom = 16'd45161;
            8'd116: rcp_lut_rom = 16'd45040; 8'd117: rcp_lut_rom = 16'd44919; 8'd118: rcp_lut_rom = 16'd44799; 8'd119: rcp_lut_rom = 16'd44680;
            8'd120: rcp_lut_rom = 16'd44561; 8'd121: rcp_lut_rom = 16'd44443; 8'd122: rcp_lut_rom = 16'd44326; 8'd123: rcp_lut_rom = 16'd44209;
            8'd124: rcp_lut_rom = 16'd44093; 8'd125: rcp_lut_rom = 16'd43977; 8'd126: rcp_lut_rom = 16'd43862; 8'd127: rcp_lut_rom = 16'd43748;
            8'd128: rcp_lut_rom = 16'd43634; 8'd129: rcp_lut_rom = 16'd43521; 8'd130: rcp_lut_rom = 16'd43408; 8'd131: rcp_lut_rom = 16'd43296;
            8'd132: rcp_lut_rom = 16'd43185; 8'd133: rcp_lut_rom = 16'd43074; 8'd134: rcp_lut_rom = 16'd42963; 8'd135: rcp_lut_rom = 16'd42854;
            8'd136: rcp_lut_rom = 16'd42744; 8'd137: rcp_lut_rom = 16'd42636; 8'd138: rcp_lut_rom = 16'd42528; 8'd139: rcp_lut_rom = 16'd42420;
            8'd140: rcp_lut_rom = 16'd42313; 8'd141: rcp_lut_rom = 16'd42207; 8'd142: rcp_lut_rom = 16'd42101; 8'd143: rcp_lut_rom = 16'd41996;
            8'd144: rcp_lut_rom = 16'd41891; 8'd145: rcp_lut_rom = 16'd41786; 8'd146: rcp_lut_rom = 16'd41683; 8'd147: rcp_lut_rom = 16'd41579;
            8'd148: rcp_lut_rom = 16'd41476; 8'd149: rcp_lut_rom = 16'd41374; 8'd150: rcp_lut_rom = 16'd41272; 8'd151: rcp_lut_rom = 16'd41171;
            8'd152: rcp_lut_rom = 16'd41070; 8'd153: rcp_lut_rom = 16'd40970; 8'd154: rcp_lut_rom = 16'd40870; 8'd155: rcp_lut_rom = 16'd40771;
            8'd156: rcp_lut_rom = 16'd40672; 8'd157: rcp_lut_rom = 16'd40574; 8'd158: rcp_lut_rom = 16'd40476; 8'd159: rcp_lut_rom = 16'd40378;
            8'd160: rcp_lut_rom = 16'd40281; 8'd161: rcp_lut_rom = 16'd40185; 8'd162: rcp_lut_rom = 16'd40089; 8'd163: rcp_lut_rom = 16'd39993;
            8'd164: rcp_lut_rom = 16'd39898; 8'd165: rcp_lut_rom = 16'd39804; 8'd166: rcp_lut_rom = 16'd39709; 8'd167: rcp_lut_rom = 16'd39616;
            8'd168: rcp_lut_rom = 16'd39522; 8'd169: rcp_lut_rom = 16'd39429; 8'd170: rcp_lut_rom = 16'd39337; 8'd171: rcp_lut_rom = 16'd39245;
            8'd172: rcp_lut_rom = 16'd39153; 8'd173: rcp_lut_rom = 16'd39062; 8'd174: rcp_lut_rom = 16'd38971; 8'd175: rcp_lut_rom = 16'd38881;
            8'd176: rcp_lut_rom = 16'd38791; 8'd177: rcp_lut_rom = 16'd38702; 8'd178: rcp_lut_rom = 16'd38613; 8'd179: rcp_lut_rom = 16'd38524;
            8'd180: rcp_lut_rom = 16'd38436; 8'd181: rcp_lut_rom = 16'd38348; 8'd182: rcp_lut_rom = 16'd38260; 8'd183: rcp_lut_rom = 16'd38173;
            8'd184: rcp_lut_rom = 16'd38087; 8'd185: rcp_lut_rom = 16'd38000; 8'd186: rcp_lut_rom = 16'd37915; 8'd187: rcp_lut_rom = 16'd37829;
            8'd188: rcp_lut_rom = 16'd37744; 8'd189: rcp_lut_rom = 16'd37659; 8'd190: rcp_lut_rom = 16'd37575; 8'd191: rcp_lut_rom = 16'd37491;
            8'd192: rcp_lut_rom = 16'd37407; 8'd193: rcp_lut_rom = 16'd37324; 8'd194: rcp_lut_rom = 16'd37241; 8'd195: rcp_lut_rom = 16'd37159;
            8'd196: rcp_lut_rom = 16'd37077; 8'd197: rcp_lut_rom = 16'd36995; 8'd198: rcp_lut_rom = 16'd36914; 8'd199: rcp_lut_rom = 16'd36833;
            8'd200: rcp_lut_rom = 16'd36752; 8'd201: rcp_lut_rom = 16'd36672; 8'd202: rcp_lut_rom = 16'd36592; 8'd203: rcp_lut_rom = 16'd36512;
            8'd204: rcp_lut_rom = 16'd36433; 8'd205: rcp_lut_rom = 16'd36354; 8'd206: rcp_lut_rom = 16'd36275; 8'd207: rcp_lut_rom = 16'd36197;
            8'd208: rcp_lut_rom = 16'd36119; 8'd209: rcp_lut_rom = 16'd36041; 8'd210: rcp_lut_rom = 16'd35964; 8'd211: rcp_lut_rom = 16'd35887;
            8'd212: rcp_lut_rom = 16'd35810; 8'd213: rcp_lut_rom = 16'd35734; 8'd214: rcp_lut_rom = 16'd35658; 8'd215: rcp_lut_rom = 16'd35583;
            8'd216: rcp_lut_rom = 16'd35507; 8'd217: rcp_lut_rom = 16'd35432; 8'd218: rcp_lut_rom = 16'd35358; 8'd219: rcp_lut_rom = 16'd35283;
            8'd220: rcp_lut_rom = 16'd35209; 8'd221: rcp_lut_rom = 16'd35136; 8'd222: rcp_lut_rom = 16'd35062; 8'd223: rcp_lut_rom = 16'd34989;
            8'd224: rcp_lut_rom = 16'd34916; 8'd225: rcp_lut_rom = 16'd34844; 8'd226: rcp_lut_rom = 16'd34771; 8'd227: rcp_lut_rom = 16'd34700;
            8'd228: rcp_lut_rom = 16'd34628; 8'd229: rcp_lut_rom = 16'd34557; 8'd230: rcp_lut_rom = 16'd34486; 8'd231: rcp_lut_rom = 16'd34415;
            8'd232: rcp_lut_rom = 16'd34344; 8'd233: rcp_lut_rom = 16'd34274; 8'd234: rcp_lut_rom = 16'd34204; 8'd235: rcp_lut_rom = 16'd34135;
            8'd236: rcp_lut_rom = 16'd34065; 8'd237: rcp_lut_rom = 16'd33996; 8'd238: rcp_lut_rom = 16'd33928; 8'd239: rcp_lut_rom = 16'd33859;
            8'd240: rcp_lut_rom = 16'd33791; 8'd241: rcp_lut_rom = 16'd33723; 8'd242: rcp_lut_rom = 16'd33655; 8'd243: rcp_lut_rom = 16'd33588;
            8'd244: rcp_lut_rom = 16'd33521; 8'd245: rcp_lut_rom = 16'd33454; 8'd246: rcp_lut_rom = 16'd33387; 8'd247: rcp_lut_rom = 16'd33321;
            8'd248: rcp_lut_rom = 16'd33255; 8'd249: rcp_lut_rom = 16'd33189; 8'd250: rcp_lut_rom = 16'd33124; 8'd251: rcp_lut_rom = 16'd33059;
            8'd252: rcp_lut_rom = 16'd32994; 8'd253: rcp_lut_rom = 16'd32929; 8'd254: rcp_lut_rom = 16'd32864; 8'd255: rcp_lut_rom = 16'd32800;
            default: rcp_lut_rom = 16'd32800;
        endcase
    endfunction

    typedef enum logic [4:0] {
        S_IDLE        = 5'd0,
        S_STEP_DIFF_A = 5'd1,
        S_STEP_DIFF_B = 5'd2,
        S_STEP_EXP_A  = 5'd3,
        S_STEP_EXP_B  = 5'd4,
        S_STEP_EXP_C  = 5'd5,
        S_STEP_MUL1   = 5'd6,
        S_STEP_MUL2   = 5'd7,
        S_STEP_MUL3   = 5'd8,
        S_STEP_LADD_A = 5'd9,
        S_STEP_LADD_B = 5'd10,
        S_NR_LY_M1    = 5'd11,
        S_NR_LY_M2    = 5'd12,
        S_NR_LY_M3    = 5'd13,
        S_NR_SUB_A    = 5'd14,
        S_NR_SUB_B    = 5'd15,
        S_NR_YN_M1    = 5'd16,
        S_NR_YN_M2    = 5'd17,
        S_NR_YN_M3    = 5'd18
    } state_t;

    state_t      state;
    logic [31:0] m_q, l_q;
    logic        has_val_q;
    logic [31:0] score_q, scale_q, weight_q;
    logic        gt_q;

    // NR registers
    logic [31:0] nr_m_q, nr_y_q;
    logic [7:0]  nr_exp_q;
    logic        nr_iter_q;

    // Shared FP32 operands
    logic [31:0] add_a_q, add_b_q;
    logic [31:0] mul_a_q, mul_b_q;
    logic [31:0] exp_d_q;

    assign ready = (state == S_IDLE);
    assign m_out = m_q;
    assign l_out = l_q;

    // ==================================================================
    // Shared 2-stage FP32 RNE Adder (subnormals FTZ)
    // ==================================================================
    logic        add_sbig_q, add_is_sub_q, add_spec_q;
    logic [7:0]  add_ebig_q;
    logic [31:0] add_spec_res_q;
    logic [27:0] add_mag_q;

    logic        add_sa, add_sb, add_a_nan, add_b_nan, add_a_inf, add_b_inf, add_a_zero, add_b_zero;
    logic [7:0]  add_ea, add_eb;
    logic [22:0] add_fa, add_fb;
    logic [23:0] add_ma, add_mb;
    logic        add_a_ge_b;
    logic [7:0]  add_ebig_c, add_esml_c, add_diff_c;
    logic [23:0] add_mbig_c, add_msml_c;
    logic        add_sbig_c, add_ssml_c;
    logic [26:0] add_a27_c, add_s_ext_c, add_b27_c;
    logic        add_stk_c;
    logic [27:0] add_mask_c;

    always_comb begin
        add_sa     = add_a_q[31];
        add_ea     = add_a_q[30:23];
        add_fa     = add_a_q[22:0];
        add_sb     = add_b_q[31];
        add_eb     = add_b_q[30:23];
        add_fb     = add_b_q[22:0];
        add_a_nan  = (add_ea == 8'd255) && (add_fa != 23'd0);
        add_b_nan  = (add_eb == 8'd255) && (add_fb != 23'd0);
        add_a_inf  = (add_ea == 8'd255) && (add_fa == 23'd0);
        add_b_inf  = (add_eb == 8'd255) && (add_fb == 23'd0);
        add_a_zero = (add_ea == 8'd0);
        add_b_zero = (add_eb == 8'd0);
        add_ma     = {1'b1, add_fa};
        add_mb     = {1'b1, add_fb};
        add_a_ge_b = (add_ea > add_eb) || ((add_ea == add_eb) && (add_ma >= add_mb));

        if (add_a_ge_b) begin
            add_ebig_c = add_ea; add_mbig_c = add_ma; add_sbig_c = add_sa;
            add_esml_c = add_eb; add_msml_c = add_mb; add_ssml_c = add_sb;
        end else begin
            add_ebig_c = add_eb; add_mbig_c = add_mb; add_sbig_c = add_sb;
            add_esml_c = add_ea; add_msml_c = add_ma; add_ssml_c = add_sa;
        end

        add_diff_c  = add_ebig_c - add_esml_c;
        add_a27_c   = {add_mbig_c, 3'b000};
        add_s_ext_c = {add_msml_c, 3'b000};
        if (add_diff_c == 8'd0) begin
            add_b27_c  = add_s_ext_c;
            add_stk_c  = 1'b0;
            add_mask_c = 28'd0;
        end else if (add_diff_c >= 8'd27) begin
            add_b27_c  = 27'd0;
            add_stk_c  = 1'b1;
            add_mask_c = 28'd0;
        end else begin
            add_mask_c = (28'd1 << add_diff_c[4:0]) - 28'd1;
            add_b27_c  = add_s_ext_c >> add_diff_c[4:0];
            add_stk_c  = |({1'b0, add_s_ext_c} & add_mask_c);
        end
    end

    // Stage 2 of FP32 Adder (CLZ + RNE pack)
    logic [31:0] add_res;
    logic [4:0]  add_msb_c, add_shl_c;
    logic [26:0] add_norm_c;
    logic [23:0] add_m24_c;
    logic        add_g_c, add_s_c, add_rup_c;
    logic [24:0] add_mr_c;
    logic signed [9:0] add_ebase_c, add_efinal_c;
    logic [22:0] add_frac_c;

    always_comb begin
        add_msb_c    = 5'd0;
        add_shl_c    = 5'd0;
        add_norm_c   = 27'd0;
        add_m24_c    = 24'd0;
        add_g_c      = 1'b0;
        add_s_c      = 1'b0;
        add_rup_c    = 1'b0;
        add_mr_c     = 25'd0;
        add_ebase_c  = 10'sd0;
        add_efinal_c = 10'sd0;
        add_frac_c   = 23'd0;

        if (add_spec_q) begin
            add_res = add_spec_res_q;
        end else if (add_is_sub_q && (add_mag_q == 28'd0)) begin
            add_res = 32'd0;
        end else begin
            if (!add_is_sub_q) begin
                if (add_mag_q[27]) begin
                    add_m24_c   = add_mag_q[27:4];
                    add_g_c     = add_mag_q[3];
                    add_s_c     = |add_mag_q[2:0];
                    add_ebase_c = $signed({2'b00, add_ebig_q}) + 10'sd1;
                end else begin
                    add_m24_c   = add_mag_q[26:3];
                    add_g_c     = add_mag_q[2];
                    add_s_c     = |add_mag_q[1:0];
                    add_ebase_c = $signed({2'b00, add_ebig_q});
                end
            end else begin
                for (int b = 0; b <= 26; b++) begin
                    if (add_mag_q[b]) add_msb_c = b[4:0];
                end
                add_shl_c   = 5'd26 - add_msb_c;
                add_norm_c  = add_mag_q[26:0] << add_shl_c;
                add_m24_c   = add_norm_c[26:3];
                add_g_c     = add_norm_c[2];
                add_s_c     = |add_norm_c[1:0];
                add_ebase_c = $signed({2'b00, add_ebig_q}) - $signed({5'b00000, add_shl_c});
            end
            add_rup_c    = add_g_c & (add_s_c | add_m24_c[0]);
            add_mr_c     = {1'b0, add_m24_c} + {24'd0, add_rup_c};
            add_efinal_c = add_ebase_c + (add_mr_c[24] ? 10'sd1 : 10'sd0);
            add_frac_c   = add_mr_c[24] ? add_mr_c[23:1] : add_mr_c[22:0];

            if (add_efinal_c >= 10'sd255) begin
                add_res = {add_sbig_q, PINF_U32[30:0]};
            end else if (add_efinal_c <= 10'sd0) begin
                add_res = 32'd0;
            end else begin
                add_res = {add_sbig_q, add_efinal_c[7:0], add_frac_c};
            end
        end
    end

    // ==================================================================
    // Shared 3-stage FP32 RNE Multiplier (24x12 + 24x12 + RNE pack)
    // ==================================================================
    logic [35:0] mul_lo_q;
    logic [47:0] mul_prod_q;
    logic        mul_sout_q, mul_spec_q;
    logic [31:0] mul_spec_res_q;
    logic [9:0]  mul_ea_p_eb_q;

    logic        mul_sa, mul_sb, mul_a_nan, mul_b_nan, mul_a_inf, mul_b_inf, mul_a_zero, mul_b_zero;
    logic [7:0]  mul_ea, mul_eb;
    logic [22:0] mul_fa, mul_fb;
    logic [23:0] mul_ma, mul_mb;
    logic [35:0] mul_lo_c, mul_hi_c;
    logic [31:0] mul_res;

    always_comb begin
        mul_sa     = mul_a_q[31];
        mul_ea     = mul_a_q[30:23];
        mul_fa     = mul_a_q[22:0];
        mul_sb     = mul_b_q[31];
        mul_eb     = mul_b_q[30:23];
        mul_fb     = mul_b_q[22:0];
        mul_a_nan  = (mul_ea == 8'd255) && (mul_fa != 23'd0);
        mul_b_nan  = (mul_eb == 8'd255) && (mul_fb != 23'd0);
        mul_a_inf  = (mul_ea == 8'd255) && (mul_fa == 23'd0);
        mul_b_inf  = (mul_eb == 8'd255) && (mul_fb == 23'd0);
        mul_a_zero = (mul_ea == 8'd0);
        mul_b_zero = (mul_eb == 8'd0);
        mul_ma     = {1'b1, mul_fa};
        mul_mb     = {1'b1, mul_fb};
        mul_lo_c   = mul_ma * mul_mb[11:0];
        mul_hi_c   = mul_ma * mul_mb[23:12];
    end

    logic        mul_nshift_c, mul_g_c, mul_s_c, mul_rup_c;
    logic [23:0] mul_m24_c;
    logic [24:0] mul_mr_c;
    logic signed [9:0] mul_efinal_c;
    logic [22:0] mul_frac_c;

    always_comb begin
        mul_nshift_c = mul_prod_q[47];
        mul_m24_c    = mul_nshift_c ? mul_prod_q[47:24] : mul_prod_q[46:23];
        mul_g_c      = mul_nshift_c ? mul_prod_q[23]    : mul_prod_q[22];
        mul_s_c      = mul_nshift_c ? (|mul_prod_q[22:0]) : (|mul_prod_q[21:0]);
        mul_rup_c    = mul_g_c & (mul_s_c | mul_m24_c[0]);
        mul_mr_c     = {1'b0, mul_m24_c} + {24'd0, mul_rup_c};
        mul_efinal_c = $signed({1'b0, mul_ea_p_eb_q[8:0]}) - 10'sd127
                     + (mul_nshift_c ? 10'sd1 : 10'sd0)
                     + (mul_mr_c[24] ? 10'sd1 : 10'sd0);
        mul_frac_c   = mul_mr_c[24] ? mul_mr_c[23:1] : mul_mr_c[22:0];

        if (mul_spec_q) begin
            mul_res = mul_spec_res_q;
        end else if (mul_efinal_c >= 10'sd255) begin
            mul_res = {mul_sout_q, PINF_U32[30:0]};
        end else if (mul_efinal_c <= 10'sd0) begin
            mul_res = 32'd0;
        end else begin
            mul_res = {mul_sout_q, mul_efinal_c[7:0], mul_frac_c};
        end
    end

    // ==================================================================
    // 3-stage exp_neg_pwl64(exp_d_q)
    // ==================================================================
    logic [40:0] exp_prod_q;
    logic [7:0]  exp_e_q;
    logic        exp_spec_q;
    logic [31:0] exp_spec_res_q;

    logic [4:0]  exp_k_q;
    logic [16:0] exp_val_q;
    logic [9:0]  exp_delta_q;
    logic [7:0]  exp_frac_q;
    logic        exp_zero_q, exp_one_q;

    logic [40:0] exp_z_c;
    logic [5:0]  exp_sh_c;
    logic [17:0] exp_lerp_c;
    logic [16:0] exp_mq16_c;
    logic [31:0] exp_res;

    always_comb begin
        exp_sh_c = 6'd0;
        exp_z_c  = 41'd0;
        if (exp_e_q >= 8'd103 && exp_e_q <= 8'd131) begin
            exp_sh_c = 6'(8'd152 - exp_e_q);
            exp_z_c  = exp_prod_q >> exp_sh_c;
        end

        exp_lerp_c = ({8'd0, exp_delta_q} * {10'd0, exp_frac_q}) + 18'd128;
        exp_mq16_c = exp_val_q - {7'd0, exp_lerp_c[17:8]};

        if (exp_spec_q) begin
            exp_res = exp_spec_res_q;
        end else if (exp_zero_q) begin
            exp_res = 32'd0;
        end else if (exp_one_q) begin
            exp_res = ONE_F32;
        end else if (exp_mq16_c[16]) begin
            exp_res = {1'b0, (8'd127 - {3'b000, exp_k_q}), 23'd0};
        end else begin
            exp_res = {1'b0, (8'd126 - {3'b000, exp_k_q}), exp_mq16_c[14:0], 8'd0};
        end
    end

    // Finalize exponent adjustment
    logic signed [9:0] nr_e_out_c;
    logic [31:0] nr_inv_l_c;
    always_comb begin
        nr_e_out_c = $signed({2'b00, mul_res[30:23]}) - ($signed({2'b00, nr_exp_q}) - 10'sd127);
        if (nr_e_out_c <= 10'sd0) begin
            nr_inv_l_c = 32'd0;
        end else if (nr_e_out_c >= 10'sd255) begin
            nr_inv_l_c = PINF_U32;
        end else begin
            nr_inv_l_c = {1'b0, nr_e_out_c[7:0], mul_res[22:0]};
        end
    end

    // ==================================================================
    // Sequential Control & Datapath
    // ==================================================================
    logic [15:0] rcp_init_c;
    assign rcp_init_c = rcp_lut_rom(l_q[22:15]);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state       <= S_IDLE;
            m_q         <= NINF_U32;
            l_q         <= 32'd0;
            has_val_q   <= 1'b0;
            step_valid  <= 1'b0;
            scale_old   <= 32'd0;
            weight_t    <= 32'd0;
            inv_l_valid <= 1'b0;
            inv_l       <= 32'd0;
            gt_q        <= 1'b0;
            nr_iter_q   <= 1'b0;
            score_q     <= 32'd0;
            scale_q     <= 32'd0;
            weight_q    <= 32'd0;
            nr_m_q      <= 32'd0;
            nr_y_q      <= 32'd0;
            nr_exp_q    <= 8'd0;
            add_a_q     <= 32'd0;
            add_b_q     <= 32'd0;
            mul_a_q     <= 32'd0;
            mul_b_q     <= 32'd0;
            exp_d_q     <= 32'd0;
        end else begin
            step_valid  <= 1'b0;
            inv_l_valid <= 1'b0;

            unique case (state)
                S_IDLE: begin
                    if (start) begin
                        if (use_sink) begin
                            m_q       <= score_in;
                            l_q       <= ONE_F32;
                            has_val_q <= 1'b1;
                        end else begin
                            m_q       <= NINF_U32;
                            l_q       <= 32'd0;
                            has_val_q <= 1'b0;
                        end
                    end else if (score_valid) begin
                        if (!has_val_q) begin
                            m_q        <= score_in;
                            l_q        <= ONE_F32;
                            has_val_q  <= 1'b1;
                            scale_old  <= 32'd0;
                            weight_t   <= ONE_F32;
                            step_valid <= 1'b1;
                        end else begin
                            score_q <= score_in;
                            if (fp_to_key(score_in) > fp_to_key(m_q)) begin
                                gt_q    <= 1'b1;
                                add_a_q <= m_q;
                                add_b_q <= {~score_in[31], score_in[30:0]};
                            end else begin
                                gt_q    <= 1'b0;
                                add_a_q <= score_in;
                                add_b_q <= {~m_q[31], m_q[30:0]};
                            end
                            state <= S_STEP_DIFF_A;
                        end
                    end else if (finalize) begin
                        if (l_q[30:23] == 8'd255) begin
                            inv_l_valid <= 1'b1;
                            inv_l       <= (l_q[22:0] != 23'd0) ? QNAN_U32 : 32'd0;
                        end else if (l_q[30:23] == 8'd0) begin
                            inv_l_valid <= 1'b1;
                            inv_l       <= {l_q[31], PINF_U32[30:0]};
                        end else if (l_q[31]) begin
                            inv_l_valid <= 1'b1;
                            inv_l       <= QNAN_U32;
                        end else begin
                            nr_m_q    <= {1'b0, 8'd127, l_q[22:0]};
                            nr_exp_q  <= l_q[30:23];
                            nr_y_q    <= {1'b0, 8'd126, rcp_init_c[14:0], 8'd0};
                            nr_iter_q <= 1'b0;
                            mul_a_q   <= {1'b0, 8'd127, l_q[22:0]};
                            mul_b_q   <= {1'b0, 8'd126, rcp_init_c[14:0], 8'd0};
                            state     <= S_NR_LY_M1;
                        end
                    end
                end

                S_STEP_DIFF_A: state <= S_STEP_DIFF_B;
                S_STEP_DIFF_B: begin
                    exp_d_q <= add_res;
                    state   <= S_STEP_EXP_A;
                end

                S_STEP_EXP_A: state <= S_STEP_EXP_B;
                S_STEP_EXP_B: state <= S_STEP_EXP_C;
                S_STEP_EXP_C: begin
                    if (gt_q) begin
                        m_q      <= score_q;
                        scale_q  <= exp_res;
                        weight_q <= ONE_F32;
                        mul_a_q  <= l_q;
                        mul_b_q  <= exp_res;
                        state    <= S_STEP_MUL1;
                    end else begin
                        scale_q  <= ONE_F32;
                        weight_q <= exp_res;
                        add_a_q  <= l_q;
                        add_b_q  <= exp_res;
                        state    <= S_STEP_LADD_A;
                    end
                end

                S_STEP_MUL1: state <= S_STEP_MUL2;
                S_STEP_MUL2: state <= S_STEP_MUL3;
                S_STEP_MUL3: begin
                    add_a_q <= mul_res;
                    add_b_q <= ONE_F32;
                    state   <= S_STEP_LADD_A;
                end

                S_STEP_LADD_A: state <= S_STEP_LADD_B;
                S_STEP_LADD_B: begin
                    l_q        <= add_res;
                    scale_old  <= scale_q;
                    weight_t   <= weight_q;
                    step_valid <= 1'b1;
                    state      <= S_IDLE;
                end

                S_NR_LY_M1: state <= S_NR_LY_M2;
                S_NR_LY_M2: state <= S_NR_LY_M3;
                S_NR_LY_M3: begin
                    add_a_q <= TWO_F32;
                    add_b_q <= {~mul_res[31], mul_res[30:0]};
                    state   <= S_NR_SUB_A;
                end

                S_NR_SUB_A: state <= S_NR_SUB_B;
                S_NR_SUB_B: begin
                    mul_a_q <= nr_y_q;
                    mul_b_q <= add_res;
                    state   <= S_NR_YN_M1;
                end

                S_NR_YN_M1: state <= S_NR_YN_M2;
                S_NR_YN_M2: state <= S_NR_YN_M3;
                S_NR_YN_M3: begin
                    if (!nr_iter_q) begin
                        nr_y_q    <= mul_res;
                        nr_iter_q <= 1'b1;
                        mul_a_q   <= nr_m_q;
                        mul_b_q   <= mul_res;
                        state     <= S_NR_LY_M1;
                    end else begin
                        inv_l       <= nr_inv_l_c;
                        inv_l_valid <= 1'b1;
                        state       <= S_IDLE;
                    end
                end

                default: state <= S_IDLE;
            endcase
        end
    end

    // Pipeline stage registers for shared units (written before read)
    always_ff @(posedge clk) begin
        // Adder Stage 1 capture (active during *_A states)
        if (state == S_STEP_DIFF_A || state == S_STEP_LADD_A || state == S_NR_SUB_A) begin
            add_sbig_q   <= add_sbig_c;
            add_ebig_q   <= add_ebig_c;
            add_is_sub_q <= (add_sbig_c != add_ssml_c);
            if (add_a_nan || add_b_nan || (add_a_inf && add_b_inf && (add_sa != add_sb))) begin
                add_spec_q     <= 1'b1;
                add_spec_res_q <= QNAN_U32;
            end else if (add_a_inf) begin
                add_spec_q     <= 1'b1;
                add_spec_res_q <= {add_sa, PINF_U32[30:0]};
            end else if (add_b_inf) begin
                add_spec_q     <= 1'b1;
                add_spec_res_q <= {add_sb, PINF_U32[30:0]};
            end else if (add_a_zero && add_b_zero) begin
                add_spec_q     <= 1'b1;
                add_spec_res_q <= 32'd0;
            end else if (add_a_zero) begin
                add_spec_q     <= 1'b1;
                add_spec_res_q <= {add_sb, add_eb, add_fb};
            end else if (add_b_zero) begin
                add_spec_q     <= 1'b1;
                add_spec_res_q <= {add_sa, add_ea, add_fa};
            end else begin
                add_spec_q     <= 1'b0;
                add_spec_res_q <= 32'd0;
                if (add_sbig_c == add_ssml_c) begin
                    add_mag_q <= {1'b0, add_a27_c} + {1'b0, (add_b27_c | {26'd0, add_stk_c})};
                end else begin
                    add_mag_q <= {1'b0, add_a27_c} - {1'b0, (add_b27_c | {26'd0, add_stk_c})};
                end
            end
        end

        // Multiplier Stage 1 capture (active during *_M1 / MUL1)
        if (state == S_STEP_MUL1 || state == S_NR_LY_M1 || state == S_NR_YN_M1) begin
            mul_lo_q      <= mul_lo_c;
            mul_sout_q    <= mul_sa ^ mul_sb;
            mul_ea_p_eb_q <= {2'b00, mul_ea} + {2'b00, mul_eb};
            if (mul_a_nan || mul_b_nan || (mul_a_inf && mul_b_zero) || (mul_b_inf && mul_a_zero)) begin
                mul_spec_q     <= 1'b1;
                mul_spec_res_q <= QNAN_U32;
            end else if (mul_a_inf || mul_b_inf) begin
                mul_spec_q     <= 1'b1;
                mul_spec_res_q <= {mul_sa ^ mul_sb, PINF_U32[30:0]};
            end else if (mul_a_zero || mul_b_zero) begin
                mul_spec_q     <= 1'b1;
                mul_spec_res_q <= 32'd0;
            end else begin
                mul_spec_q     <= 1'b0;
                mul_spec_res_q <= 32'd0;
            end
        end

        // Multiplier Stage 2 capture (active during *_M2 / MUL2)
        if (state == S_STEP_MUL2 || state == S_NR_LY_M2 || state == S_NR_YN_M2) begin
            mul_prod_q <= {12'd0, mul_lo_q} + {mul_hi_c, 12'd0};
        end

        // Exp Stage 1 capture
        if (state == S_STEP_EXP_A) begin
            exp_e_q    <= exp_d_q[30:23];
            exp_prod_q <= {1'b1, exp_d_q[22:0]} * LOG2E_Q16;
            if (exp_d_q[30:23] == 8'd255) begin
                exp_spec_q     <= 1'b1;
                exp_spec_res_q <= (exp_d_q[22:0] != 23'd0) ? QNAN_U32 : (exp_d_q[31] ? 32'd0 : ONE_F32);
            end else if (exp_d_q[30:23] == 8'd0 || !exp_d_q[31]) begin
                exp_spec_q     <= 1'b1;
                exp_spec_res_q <= ONE_F32;
            end else if (exp_d_q[30:23] >= 8'd132) begin
                exp_spec_q     <= 1'b1;
                exp_spec_res_q <= 32'd0;
            end else if (exp_d_q[30:23] <= 8'd102) begin
                exp_spec_q     <= 1'b1;
                exp_spec_res_q <= ONE_F32;
            end else begin
                exp_spec_q     <= 1'b0;
                exp_spec_res_q <= 32'd0;
            end
        end

        // Exp Stage 2 capture
        if (state == S_STEP_EXP_B) begin
            exp_zero_q  <= (exp_z_c >= 41'd393216);
            exp_one_q   <= (exp_z_c == 41'd0);
            exp_k_q     <= exp_z_c[18:14];
            exp_frac_q  <= exp_z_c[7:0];
            exp_val_q   <= exp2_val_rom(exp_z_c[13:8]);
            exp_delta_q <= exp2_delta_rom(exp_z_c[13:8]);
        end
    end

    logic _unused_ok;
    assign _unused_ok = &{1'b0, mul_ea_p_eb_q[9], exp_z_c[40:19], exp_lerp_c[7:0], exp_mq16_c[15], rcp_init_c[15]};

`ifdef FORMAL
    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;
    always_comb if (!f_past_valid) assume (!rst_n);

    always_comb if (f_past_valid && rst_n) begin
        // Legal FSM encoding
        assert (state <= S_NR_YN_M3);
        // ready is strictly exclusive with busy states
        assert (ready == (state == S_IDLE));
        // Output pulses never fire simultaneously
        assert (!(step_valid && inv_l_valid));
        // If step_valid or inv_l_valid fires, FSM just returned to S_IDLE
        if (step_valid || inv_l_valid) begin
            assert (state == S_IDLE);
        end
    end
`endif
endmodule

`default_nettype wire
