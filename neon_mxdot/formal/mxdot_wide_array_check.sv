`default_nettype none

module mxdot_wide_array_check #(
    parameter int ROWS = 2
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    in_valid,
    input  logic [255:0]            xq_blk,
    input  logic [ROWS*128-1:0]     codes_flat,
    input  logic [ROWS*8-1:0]       e_flat
);
    logic                    out_valid;
    logic [ROWS*17-1:0]      dots_flat;
    logic [ROWS*8-1:0]       e_out_flat;

    mxdot_wide_array #(
        .ROWS(ROWS)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .in_valid  (in_valid),
        .xq_blk    (xq_blk),
        .codes_flat(codes_flat),
        .e_flat    (e_flat),
        .out_valid (out_valid),
        .dots_flat (dots_flat),
        .e_out_flat(e_out_flat)
    );

    reg [1:0] past_valid = 2'd0;
    always @(posedge clk) begin
        past_valid <= {past_valid[0], 1'b1};
    end

    // Start in reset on cycle 0
    always @(posedge clk) begin
        if (past_valid == 2'd0)
            assume (!rst_n);
    end

    // 1. Reset behavior: async reset clears outputs immediately
    always @(*) begin
        if (!rst_n) begin
            assert (out_valid == 1'b0);
            assert (dots_flat == '0);
            assert (e_out_flat == '0);
        end
    end

    // 2. 2-cycle pipeline latency & 3. E8M0 scale passthrough & 4. Zero-input -> zero-output
    always @(posedge clk) begin
        if (past_valid == 2'b11 && rst_n && $past(rst_n) && $past(rst_n, 2)) begin
            assert (out_valid == $past(in_valid, 2));
            if (out_valid) begin
                assert (e_out_flat == $past(e_flat, 2));
                if ($past(xq_blk, 2) == 256'd0) begin
                    assert (dots_flat == '0);
                end
            end
        end
    end

    // 5. Exact 17-bit block dot bounds: |dot_r| <= 32 * 1536 = 49152
    genvar r;
    generate
        for (r = 0; r < ROWS; r++) begin : g_bounds
            logic signed [16:0] dot_r;
            assign dot_r = $signed(dots_flat[17*r +: 17]);
            always @(*) begin
                assert (dot_r >= -17'sd49152);
                assert (dot_r <=  17'sd49152);
            end
        end
    endgenerate
endmodule

`default_nettype wire
