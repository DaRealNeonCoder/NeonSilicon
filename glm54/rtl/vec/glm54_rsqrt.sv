// Shared two-iteration Q2.23 Newton engine. Seed values match rmsnorm_lut.
// Each of the six operations uses one registered 25x25 multiplier.
module glm54_rsqrt (
    input logic clk, rst_n, in_valid,
    input logic [31:0] x,
    output logic in_ready, out_valid,
    output logic [31:0] inv
);
    wire [7:0] e = x[30:23];
    wire [7:0] lut_addr = {~e[0],x[22:16]};
    logic [14:0] lut_q15;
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

    typedef enum logic [2:0] {IDLE, ISSUE, M1, M2, M3, ROUND, APPLY, PACK} state_t;
    state_t state;
    logic [1:0] op;
    logic iter;
    logic [24:0] mx, y, y2, corr, a, b;
    logic [7:0] pack_exp;
    logic [24:0] rounded;
    wire [49:0] product;
    glm54_mul25 mul(.clk,.a,.b,.product);
    assign in_ready = state == IDLE;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= IDLE;
            out_valid <= 0;
            inv <= 0;
        end else begin
            out_valid <= 0;
            case (state)
                IDLE: if (in_valid) begin
                    if (e==0 || e==255 || x[31]) begin
                        out_valid <= 1;
                        if (e==0) inv <= 32'h7f800000;
                        else if (x==32'h7f800000) inv <= 0;
                        else inv <= 32'h7fc00000;
                    end else begin
                        op <= 0;
                        iter <= 0;
                        state <= ISSUE;
                    end
                end
                ISSUE: state <= M1;
                M1: state <= M2;
                M2: state <= M3;
                M3: state <= ROUND;
                ROUND: state <= APPLY;
                APPLY: begin
                    if (op==2) begin
                        if (iter) state <= PACK;
                        else state <= ISSUE;
                        iter <= 1;
                        op <= 0;
                    end else begin
                        op <= op+1'b1;
                        state <= ISSUE;
                    end
                end
                PACK: begin
                    inv <= y[23] ? {1'b0,pack_exp,y[22:0]} :
                                   {1'b0,pack_exp-1'b1,y[21:0],1'b0};
                    out_valid <= 1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
    always_ff @(posedge clk) begin
        if (state==IDLE && in_valid) begin
            // 127 - floor((e-127)/2)
            pack_exp <= 8'd191 - ({1'b0,e[7:1]} + {7'd0,e[0]});
            mx <= e[0] ? {2'b01,x[22:0]} : {1'b1,x[22:0],1'b0};
            y <= {2'b0,lut_q15,8'd0};
        end
        if (state==ISSUE) begin
            a <= op==1 ? mx : y;
            b <= op==0 ? y : op==1 ? y2 : corr;
        end
        if (state==ROUND)
            rounded <= op==1 ? product[48:24]+{24'd0,product[23]} :
                               product[47:23]+{24'd0,product[22]};
        if (state==APPLY) begin
            case (op)
                0: y2 <= rounded;
                1: corr <= rounded < 25'd12582912 ? 25'd12582912-rounded : 0;
                default: y <= rounded > 25'd8388608 ? 25'd8388608 : rounded;
            endcase
        end
    end
    wire unused_product = |{product[49],product[21:0]};
endmodule
