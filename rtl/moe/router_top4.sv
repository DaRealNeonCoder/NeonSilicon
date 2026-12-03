// router_top4: Streaming Top-4 MoE router selector for gpt-oss-20b (N=32) and t4 (N=16).
//
// Accepts one IEEE 754 floating-point logit (FP32 or BF16, parameter W=32 or 16) per cycle
// with its expert index `in_id`. Uses the order-preserving bit transform
//     key(x) = x[W-1] ? ~x : {1'b1, x[W-2:0]}
// so IEEE float comparisons reduce to unsigned integer comparisons with zero FP hardware.
// Ties break deterministically in favor of the lower expert index (matching stable sort),
// assuming expert IDs arrive in increasing order 0 .. N-1 (strict `>` insertion).
`default_nettype none

module router_top4 #(
    parameter int W    = 32,   // 32 for FP32, 16 for BF16
    parameter int ID_W = 5     // 5 for 32 experts (gpt-oss-20b), 4 for 16 experts (t4)
) (
    input  logic            clk,
    input  logic            rst_n,
    input  logic            clear,              // reset top-4 slots to -Inf before a token's logits
    input  logic            in_valid,
    input  logic [W-1:0]      in_logit,           // IEEE 754 FP32 / BF16 bit pattern (non-NaN)
    input  logic [ID_W-1:0]   in_id,
    output logic [4*W-1:0]    top_logit_flat,     // descending: slot i at [i*W +: W]
    output logic [4*ID_W-1:0] top_id_flat,        // descending: slot i at [i*ID_W +: ID_W]
    output logic [3:0]        top_valid           // slot occupancy mask
);
    // Order-preserving unsigned key for IEEE 754 binary32 / bfloat16 (non-NaN).
    // Canonicalizes -0.0 to +0.0 so -0.0 and +0.0 compare equal (tie-breaks by arrival order).
    function automatic logic [W-1:0] fp_to_key(input logic [W-1:0] bits);
        logic [W-1:0] norm;
        norm = (bits[W-2:0] == '0) ? '0 : bits;
        fp_to_key = norm[W-1] ? ~norm : {1'b1, norm[W-2:0]};
    endfunction

    logic [W-1:0]    slot_logit [4];
    logic [W-1:0]    slot_key   [4];
    logic [ID_W-1:0] slot_id    [4];
    logic [3:0]      slot_v;

    logic [W-1:0] in_key;
    assign in_key = fp_to_key(in_logit);

    // Beat slot i if slot i is empty, or incoming key is strictly greater than slot i's key.
    // Strict `>` preserves earlier (lower-index) experts on equal logits.
    logic [3:0] gt;
    always_comb begin
        for (int i = 0; i < 4; i++) begin
            gt[i] = !slot_v[i] || (in_key > slot_key[i]);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            slot_v <= 4'b0000;
            for (int i = 0; i < 4; i++) begin
                slot_logit[i] <= '0;
                slot_key[i]   <= '0;
                slot_id[i]    <= '0;
            end
        end else if (clear) begin
            slot_v <= 4'b0000;
            for (int i = 0; i < 4; i++) begin
                slot_logit[i] <= '0;
                slot_key[i]   <= '0;
                slot_id[i]    <= '0;
            end
        end else if (in_valid) begin
            if (gt[0]) begin
                slot_logit[0] <= in_logit;      slot_key[0] <= in_key;      slot_id[0] <= in_id;      slot_v[0] <= 1'b1;
                slot_logit[1] <= slot_logit[0]; slot_key[1] <= slot_key[0]; slot_id[1] <= slot_id[0]; slot_v[1] <= slot_v[0];
                slot_logit[2] <= slot_logit[1]; slot_key[2] <= slot_key[1]; slot_id[2] <= slot_id[1]; slot_v[2] <= slot_v[1];
                slot_logit[3] <= slot_logit[2]; slot_key[3] <= slot_key[2]; slot_id[3] <= slot_id[2]; slot_v[3] <= slot_v[2];
            end else if (gt[1]) begin
                slot_logit[1] <= in_logit;      slot_key[1] <= in_key;      slot_id[1] <= in_id;      slot_v[1] <= 1'b1;
                slot_logit[2] <= slot_logit[1]; slot_key[2] <= slot_key[1]; slot_id[2] <= slot_id[1]; slot_v[2] <= slot_v[1];
                slot_logit[3] <= slot_logit[2]; slot_key[3] <= slot_key[2]; slot_id[3] <= slot_id[2]; slot_v[3] <= slot_v[2];
            end else if (gt[2]) begin
                slot_logit[2] <= in_logit;      slot_key[2] <= in_key;      slot_id[2] <= in_id;      slot_v[2] <= 1'b1;
                slot_logit[3] <= slot_logit[2]; slot_key[3] <= slot_key[2]; slot_id[3] <= slot_id[2]; slot_v[3] <= slot_v[2];
            end else if (gt[3]) begin
                slot_logit[3] <= in_logit;      slot_key[3] <= in_key;      slot_id[3] <= in_id;      slot_v[3] <= 1'b1;
            end
        end
    end

    always_comb begin
        for (int i = 0; i < 4; i++) begin
            top_logit_flat[i*W +: W]       = slot_logit[i];
            top_id_flat[i*ID_W +: ID_W]    = slot_id[i];
        end
        top_valid = slot_v;
    end

`ifdef FORMAL
    logic f_past_valid = 1'b0;
    always_ff @(posedge clk) f_past_valid <= 1'b1;
    always_comb if (!f_past_valid) assume (!rst_n);

    always_comb if (rst_n) begin
        // Occupancy prefix invariant: slots fill 0 -> 1 -> 2 -> 3
        if (slot_v[1]) assert (slot_v[0]);
        if (slot_v[2]) assert (slot_v[1]);
        if (slot_v[3]) assert (slot_v[2]);
        // Descending order invariant across all occupied slots
        if (slot_v[1]) assert (slot_key[0] >= slot_key[1]);
        if (slot_v[2]) assert (slot_key[1] >= slot_key[2]);
        if (slot_v[3]) assert (slot_key[2] >= slot_key[3]);
    end
`endif
endmodule

`default_nettype wire
