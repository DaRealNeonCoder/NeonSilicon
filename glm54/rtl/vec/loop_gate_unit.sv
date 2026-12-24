// WP-2.1: binary32 x + beta * (h - x), RNE after each operation.
// Seven stages per operation. Stall all lanes together.
module loop_gate_unit (
    input logic clk, rst_n,
    input logic in_valid, in_last,
    output logic in_ready,
    input logic [31:0] x, h, beta,
    output logic out_valid, out_last,
    input logic out_ready,
    output logic [31:0] y
);
    localparam int DEPTH = 21;
    logic [DEPTH-1:0] valid, last;
    logic [31:0] residual [0:13];
    logic [31:0] gain [0:6];
    logic [31:0] delta;
    wire advance = !out_valid || out_ready;
    assign in_ready = advance;
    assign out_valid = valid[DEPTH-1];
    assign out_last = last[DEPTH-1];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) valid <= 0;
        else if (advance) valid <= {valid[DEPTH-2:0],in_valid};
    end
    loop_add_pipe u_subtract (.clk, .advance, .a(h), .b({~x[31],x[30:0]}), .y(delta));

    // The exact product has 46 fractional bits. Treat subnormals as
    // exponent one without a hidden bit, then normalize the product once.
    function automatic logic signed [9:0] effective(input logic [7:0] e);
        effective = e == 0 ? 10'sd1 : $signed({2'b0,e});
    endfunction
    function automatic logic [53:0] normalize(input logic [47:0] value);
        logic [47:0] m;
        logic [5:0] count;
        m = value;
        count = 0;
        for (int i=5; i>=0; i--) begin
            if ((m >> (48-(1<<i))) == 0) begin
                m = m << (1<<i);
                count[i] = 1;
            end
        end
        normalize = {count,m};
    endfunction

    wire [30:0] a = delta[30:0];
    wire [30:0] b = gain[6][30:0];
    localparam logic [30:0] INF = 31'h7f800000;
    logic [5:0] sign, nan, inf, zero;
    logic [47:0] raw, normalized, delayed;
    logic [35:0] low, high;
    logic signed [9:0] partial_exp, input_exp;
    logic [23:0] ll, lh, hl, hh;
    wire [11:0] ah = {|a[30:23],a[22:12]};
    wire [11:0] bh = {|b[30:23],b[22:12]};
    logic [5:0] shift;
    logic [8:0] bias_d;
    logic signed [9:0] base_exp, norm_exp;
    wire [53:0] shifted = normalize(raw);
    // With bit 47 set, drop 24 bits. Underflow moves the rounding
    // position farther left. A shift of 49 always rounds to zero.
    wire [5:0] drop = norm_exp > 0 ? 6'd24 :
                      norm_exp < -23 ? 6'd49 : 6'd25 - norm_exp[5:0];
    logic [24:0] fraction_guard;
    logic sticky;
    logic [8:0] biased;
    wire round_up = fraction_guard[0] && (sticky || fraction_guard[1]);
    wire [24:0] rounded = {1'b0,fraction_guard[24:1]} + {24'd0,round_up};
    wire [8:0] final_exp = biased + {8'd0,rounded[24]};
    logic [31:0] scaled;

    always_ff @(posedge clk) begin
        if (advance) begin
            last <= {last[DEPTH-2:0],in_last};
            residual[0] <= x;
            gain[0] <= beta;
            for (int i=1; i<14; i++) residual[i] <= residual[i-1];
            for (int i=1; i<7; i++) gain[i] <= gain[i-1];
            sign <= {sign[4:0],delta[31] ^ gain[6][31]};
            nan <= {nan[4:0],(a > INF || b > INF ||
                              (a == INF && b == 0) || (b == INF && a == 0))};
            inf <= {inf[4:0],(a == INF || b == INF)};
            zero <= {zero[4:0],(a == 0 || b == 0)};

            ll <= a[11:0] * b[11:0];
            lh <= a[11:0] * bh;
            hl <= ah * b[11:0];
            hh <= ah * bh;
            low <= {lh,12'd0} + {12'd0,ll};
            high <= {hh,12'd0} + {12'd0,hl};
            raw <= {high,12'd0} + {12'd0,low};
            base_exp <= partial_exp;
            partial_exp <= input_exp;
            input_exp <= effective(a[30:23]) + effective(b[30:23]) - 10'sd126;
            normalized <= shifted[47:0];
            norm_exp <= base_exp - $signed({4'd0,shifted[53:48]});

            delayed <= normalized;
            shift <= drop - 1'b1;
            fraction_guard <= 25'(delayed >> shift);
            sticky <= |(delayed & ((48'd1 << shift)-1'b1));
            biased <= bias_d;
            bias_d <= norm_exp > 0 ? norm_exp[8:0] : 9'd1;

            if (nan[5]) scaled <= 32'h7fc00000;
            else if (inf[5]) scaled <= {sign[5],INF};
            else if (zero[5]) scaled <= {sign[5],31'd0};
            else if (final_exp >= 255) scaled <= {sign[5],INF};
            else if (!rounded[24] && !rounded[23]) scaled <= {sign[5],8'd0,rounded[22:0]};
            else scaled <= {sign[5],final_exp[7:0],rounded[22:0]};
        end
    end

    loop_add_pipe accumulate (.clk, .advance, .a(residual[13]), .b(scaled), .y);
endmodule
