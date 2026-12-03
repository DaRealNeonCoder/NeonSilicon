// mxdot_fma: acc = round(acc + 2^(E-128) * dx * dot), one rounding (SPEC sections 2.3, 4.4).
//
// One unit shared by all rows. It captures its operands when it accepts a job, so the frame
// FSM may overwrite dx and the activation buffer immediately (hazard H1). It reads the row's
// accumulator (acc_in / ovf_in, selected by `row`) during the job; the core guarantees that
// nothing else writes that accumulator while `busy` (CLEAR and READ wait for idle, H2 / H4).
//
// Stages, one cycle each (14 cycles of work, accept in IDLE):
//   CHK    special cases, |dot| normalized to bit 15 (dn = |dot| << lzd), 3*mx precomputed
//   MUL x8 radix-4 shift-add: dn (16 bits) * mx (24 bits), 2 bits of dn per cycle
//   ORDER  normalize the 40-bit product to bit 39, line up both operands as 40-bit
//          left-justified significands with the weight of bit 39, pick the larger magnitude
//   SHIFT  window = 1 carry + 40 + 3 bits; the smaller operand is shifted right by the weight
//          difference d, bits shifted out are ORed into `sticky`
//   ADD    S = big + small, or big - small - sticky (the borrow of the shifted-out bits)
//   NORM   leading-zero count of S, shift left so the leading one is at bit 43
//   ROUND  24 bits + guard + sticky, nearest-even, exponent, overflow / flush, write back
//
// Why one window rounds correctly: if d >= 2, the subtraction loses at most one leading bit,
// so the 24 kept bits, guard and sticky are all above the shifted-out region. If d <= 1,
// nothing is shifted out at all, so even full cancellation is exact. The golden model
// (model/mxdot_model.py) computes the exact sum, and the tests check this argument.
`default_nettype none

module mxdot_fma #(
    parameter int ROW_W = 2
) (
    input  logic                clk,
    input  logic                rst_n,
    // job
    input  logic                in_valid,
    output logic                in_ready,
    input  logic signed [16:0]  in_dot,
    input  logic        [7:0]   in_e,
    input  logic        [31:0]  in_dx,
    input  logic [ROW_W-1:0]    in_row,
    // accumulator of `row` (read during the job)
    output logic [ROW_W-1:0]    row,
    input  logic        [31:0]  acc_in,
    input  logic                ovf_in,
    // write back
    output logic                wr_en,
    output logic        [31:0]  wr_acc,
    output logic                wr_ovf,
    output logic                busy
);
    typedef enum logic [2:0] {S_IDLE, S_CHK, S_MUL, S_ORDER, S_SHIFT, S_ADD, S_NORM, S_ROUND} state_t;
    state_t state;

    // captured operands
    logic [ROW_W-1:0]   row_q;
    logic signed [16:0] dot_q;
    logic        [7:0]  e_q;
    logic        [31:0] dx_q;

    // CHK results
    logic        [3:0]  lzd_q;        // leading zeros of |dot| in 16 bits
    logic signed [9:0]  es_q;         // biased exponent of the scale
    logic               t_neg_q;      // sign of the term
    logic        [25:0] mx3_q;        // 3 * mx
    logic        [2:0]  mcnt;         // MUL iteration
    logic        [25:0] ph;           // multiplier register, high part
    logic        [15:0] pl;           // multiplier register, low part (dn shifts out, product in)

    // ORDER / SHIFT / ADD / NORM state
    logic        [39:0] mbig_q, msml_q;
    logic signed [9:0]  wbig_q;       // weight (log2) of bit 39 of the larger operand
    logic        [9:0]  d_q;          // weight difference, saturated
    logic               sbig_q, eff_sub_q;
    logic        [43:0] wb_q, ws_q;
    logic               sticky_q;
    logic        [44:0] s_q;          // bit 44 unused (no overflow), kept for clarity
    logic        [43:0] sn_q;
    logic        [5:0]  lz_q;

    // A job may be accepted in the write-back cycle (it is for another row), but `busy` stays
    // high through it, so CLEAR / READ never race the write (hazards H2, H4).
    assign in_ready = (state == S_IDLE);
    assign busy     = (state != S_IDLE) || wr_en;
    assign row      = row_q;

    // ---------------------------------------------------------------- CHK (combinational)
    logic        [7:0]  ex;
    logic        [23:0] mx;
    logic        [15:0] dabs;
    logic        [3:0]  lzd;
    logic signed [9:0]  es;
    always_comb begin
        ex   = dx_q[30:23];
        mx   = {1'b1, dx_q[22:0]};
        dabs = dot_q[16] ? 16'(-dot_q) : dot_q[15:0];   // |dot| <= 49152 < 2^16
        lzd  = 4'd15;
        for (int i = 0; i < 16; i++) if (dabs[i]) lzd = 4'(15 - i);
        es   = $signed({2'b00, ex}) + $signed({2'b00, e_q}) - 10'sd128;
    end

    // ---------------------------------------------------------------- MUL (combinational)
    logic [26:0] mul_t;
    logic [25:0] mul_pp;
    always_comb begin
        unique case (pl[1:0])
            2'd0: mul_pp = 26'd0;
            2'd1: mul_pp = {2'b00, mx};
            2'd2: mul_pp = {1'b0, mx, 1'b0};
            default: mul_pp = mx3_q;
        endcase
        mul_t = {1'b0, ph} + {1'b0, mul_pp};
    end

    // ---------------------------------------------------------------- ORDER (combinational)
    logic [39:0] prod, mt, ma;
    logic signed [9:0] wt, wa;
    logic acc_zero, a_big;
    always_comb begin
        prod = {ph[23:0], pl};                  // product < 2^40, >= 2^38 (dn >= 2^15, mx >= 2^23)
        mt   = prod[39] ? prod : {prod[38:0], 1'b0};
        // term = prod * 2^(es - 150 - lzd); weight of bit 39 of mt:
        wt   = es_q - 10'sd111 - $signed({6'b0, lzd_q}) - (prod[39] ? 10'sd0 : 10'sd1);
        acc_zero = (acc_in[30:0] == 31'd0);
        ma   = {1'b1, acc_in[22:0], 16'b0};
        wa   = $signed({2'b00, acc_in[30:23]}) - 10'sd127;
        a_big = !acc_zero && ((wa > wt) || ((wa == wt) && (ma >= mt)));
    end

    // ---------------------------------------------------------------- SHIFT (combinational)
    logic [43:0] placed, shifted, lost_mask;
    always_comb begin
        placed    = {1'b0, msml_q, 3'b000};
        if (d_q >= 10'd44) begin
            shifted   = 44'd0;
            lost_mask = {44{1'b1}};
        end else begin
            shifted   = placed >> d_q[5:0];
            lost_mask = ~({44{1'b1}} << d_q[5:0]);
        end
    end

    // ---------------------------------------------------------------- ADD (combinational)
    // Unified 3-segment (15+15+14) carry-select adder/subtractor:
    //   eff_sub_q=0: wb + ws + 0
    //   eff_sub_q=1: wb - ws - sticky = wb + ~ws + ~sticky
    logic [43:0] ws_eff;
    logic        add_cin;
    logic [14:0] sum0, sum1_0, sum1_1, sum1;
    logic [13:0] sum2_0, sum2_1, sum2;
    logic        c0, c1_0, c1_1, c1, c2_0, c2_1, c2;
    logic [44:0] add_res;
    always_comb begin
        ws_eff         = eff_sub_q ? ~ws_q : ws_q;
        add_cin        = eff_sub_q & ~sticky_q;
        {c0,   sum0}   = {1'b0, wb_q[14:0]}  + {1'b0, ws_eff[14:0]}  + {15'd0, add_cin};
        {c1_0, sum1_0} = {1'b0, wb_q[29:15]} + {1'b0, ws_eff[29:15]};
        {c1_1, sum1_1} = {1'b0, wb_q[29:15]} + {1'b0, ws_eff[29:15]} + 16'd1;
        c1             = c0 ? c1_1 : c1_0;
        sum1           = c0 ? sum1_1 : sum1_0;
        {c2_0, sum2_0} = {1'b0, wb_q[43:30]} + {1'b0, ws_eff[43:30]};
        {c2_1, sum2_1} = {1'b0, wb_q[43:30]} + {1'b0, ws_eff[43:30]} + 15'd1;
        c2             = c1 ? c2_1 : c2_0;
        sum2           = c1 ? sum2_1 : sum2_0;
        add_res        = {eff_sub_q ? ~c2 : c2, sum2, sum1, sum0};
    end

    // ---------------------------------------------------------------- NORM (combinational)
    logic [5:0] lz;
    always_comb begin
        lz = 6'd44;
        for (int i = 0; i < 44; i++) if (s_q[i]) lz = 6'(43 - i);
    end

    // ---------------------------------------------------------------- ROUND (combinational)
    logic [23:0] m24;
    logic        guard, sticky_r, rup;
    logic [24:0] mr;
    logic signed [10:0] er;
    always_comb begin
        m24      = sn_q[43:20];
        guard    = sn_q[19];
        sticky_r = (|sn_q[18:0]) | sticky_q;
        rup      = guard & (sticky_r | m24[0]);
        mr       = {1'b0, m24} + {24'd0, rup};
        // weight of bit 43 of S is wbig + 1, after the shift it is wbig + 1 - lz;
        // biased exponent = that + 127, plus one if rounding carried out
        er       = 11'(wbig_q) + 11'sd128 - $signed({5'b0, lz_q}) + (mr[24] ? 11'sd1 : 11'sd0);
    end

    // ---------------------------------------------------------------- control (reset)
    // CHK outcome: no change, overflow, or the arithmetic path
    logic chk_skip, chk_ovf;
    always_comb begin
        chk_skip = ovf_in || dot_q == 17'sd0 || ex == 8'd0 || (ex != 8'd255 && es <= 10'sd0);
        chk_ovf  = !chk_skip && (ex == 8'd255 || es >= 10'sd255);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state  <= S_IDLE;
            wr_en  <= 1'b0;
            wr_acc <= 32'd0;
            wr_ovf <= 1'b0;
            row_q  <= '0;
        end else begin
            wr_en <= 1'b0;
            unique case (state)
                S_IDLE:  if (in_valid) begin row_q <= in_row; state <= S_CHK; end
                S_CHK: begin
                    if (chk_skip) begin
                        state <= S_IDLE;                    // no change
                    end else if (chk_ovf) begin
                        wr_en  <= 1'b1;                     // dx Inf/NaN or scale overflow
                        wr_acc <= acc_in;
                        wr_ovf <= 1'b1;
                        state  <= S_IDLE;
                    end else begin
                        state  <= S_MUL;
                    end
                end
                S_MUL:   if (mcnt == 3'd7) state <= S_ORDER;
                S_ORDER: state <= S_SHIFT;
                S_SHIFT: state <= S_ADD;
                S_ADD:   state <= S_NORM;
                S_NORM:  state <= S_ROUND;
                S_ROUND: begin
                    wr_en  <= 1'b1;
                    wr_ovf <= 1'b0;
                    if (lz_q == 6'd44) begin
                        wr_acc <= 32'd0;                    // exact zero: +0
                    end else if (er >= 11'sd255) begin
                        wr_acc <= acc_in;
                        wr_ovf <= 1'b1;
                    end else if (er <= 11'sd0) begin
                        wr_acc <= 32'd0;                    // flush to +0
                    end else begin
                        wr_acc <= {sbig_q, er[7:0], (mr[24] ? mr[23:1] : mr[22:0])};
                    end
                    state <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

    // ---------------------------------------------------------------- datapath (no reset)
    // Every register here is written before it is read within a job, so none needs a reset.
    always_ff @(posedge clk) begin
        unique case (state)
            S_IDLE: if (in_valid) begin
                dot_q <= in_dot;
                e_q   <= in_e;
                dx_q  <= in_dx;
            end
            S_CHK: begin
                lzd_q   <= lzd;
                es_q    <= es;
                t_neg_q <= dx_q[31] ^ dot_q[16];
                mx3_q   <= {2'b00, mx} + {1'b0, mx, 1'b0};
                ph      <= 26'd0;
                pl      <= dabs << lzd;                    // dn, leading one at bit 15
                mcnt    <= 3'd0;
            end
            S_MUL: begin
                // {ph, pl} = ({ph + digit * mx, pl} >> 2): product bits shift into pl
                // as the multiplier digits shift out; ph stays < 2 * mx < 2^25.
                {ph, pl} <= {1'b0, mul_t, pl[15:2]};
                mcnt     <= mcnt + 3'd1;
            end
            S_ORDER: begin
                if (a_big) begin
                    mbig_q <= ma;  wbig_q <= wa;  sbig_q <= acc_in[31];
                    msml_q <= mt;  d_q    <= 10'(wa - wt);
                end else begin
                    mbig_q <= mt;  wbig_q <= wt;  sbig_q <= t_neg_q;
                    msml_q <= acc_zero ? 40'd0 : ma;
                    d_q    <= acc_zero ? 10'd0 : 10'(wt - wa);
                end
                eff_sub_q <= !acc_zero && (acc_in[31] != t_neg_q);
            end
            S_SHIFT: begin
                wb_q     <= {1'b0, mbig_q, 3'b000};
                ws_q     <= shifted;
                sticky_q <= |(placed & lost_mask);
            end
            S_ADD: begin
                s_q <= add_res;
            end
            S_NORM: begin
                lz_q <= lz;
                sn_q <= s_q[43:0] << lz;
            end
            default: ;
        endcase
    end

`ifdef FORMAL
    // ---------------------------------------------------------------- properties (V4)
    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;

    // operands of a running job never change (H1)
    always_ff @(posedge clk) if (f_past_valid && $past(rst_n) && rst_n
                                 && $past(state) != S_IDLE && state != S_IDLE) begin
        assert (dot_q == $past(dot_q));
        assert (dx_q  == $past(dx_q));
        assert (e_q   == $past(e_q));
        assert (row_q == $past(row_q));
    end

    // a job leaves IDLE for at most 14 cycles; the multiplier high part stays below 2^25
    logic [4:0] f_run;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) f_run <= '0;
        else        f_run <= (state != S_IDLE) ? f_run + 5'd1 : '0;
    end
    always_comb if (rst_n) begin
        assert (f_run <= 5'd14);
        if (state == S_MUL) assert (ph[25] == 1'b0);
        if (state != S_IDLE) assert (!in_ready);
    end
`endif
endmodule

`default_nettype wire
