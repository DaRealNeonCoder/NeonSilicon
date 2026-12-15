// Compositional formal stubs for the 5 independently k-induction-proven leaf
// modules instantiated by rtl/top/gpt_oss_vec_simd.sv:
//   - rmsnorm_lut        (proven in formal/rmsnorm_lut.sby)
//   - rmsnorm_scale_pipe (proven in formal/rmsnorm_scale_pipe.sby)
//   - swiglu_pwl64       (proven in formal/swiglu_pwl64.sby)
//   - rope_yarn          (proven in formal/rope_yarn.sby)
//   - vec_add_fp32       (proven in formal/vec_add_fp32.sby)
//
// Each stub preserves the exact proven port signature, async active-low reset,
// pipeline latency, idle output retention, and valid/ready backpressure contract
// while abstracting the heavy FP32 arithmetic into lightweight deterministic
// functions of the lane's own inputs so top-level wiring, bit-slicing, lockstep
// control, reset, and cross-lane isolation can be proven by unbounded k-induction.
`default_nettype none

module rmsnorm_lut (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic        op,
    input  logic [31:0] x_in,
    input  logic [31:0] w_in,
    output logic        out_valid,
    output logic [31:0] out,
    output logic [31:0] inv_rms_out
);
    localparam logic [31:0] ONE_F32 = 32'h3F80_0000;

    logic [3:0]  cnt;
    logic [31:0] latched_x;
    logic        _unused_ok;
    assign _unused_ok = &{1'b0, op, w_in};

    wire is_special = (x_in[30:23] == 8'hFF) || (x_in[30:23] == 8'd0) || x_in[31];
    assign in_ready = (cnt == 4'd0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cnt         <= 4'd0;
            out_valid   <= 1'b0;
            out         <= 32'd0;
            inv_rms_out <= ONE_F32;
            latched_x   <= 32'd0;
        end else begin
            if (in_valid && in_ready) begin
                if (is_special) begin
                    cnt         <= 4'd0;
                    out_valid   <= 1'b1;
                    out         <= x_in ^ 32'hA5A5_0001;
                    inv_rms_out <= x_in ^ 32'hA5A5_0001;
                end else begin
                    cnt       <= 4'd1;
                    out_valid <= 1'b0;
                    latched_x <= x_in;
                end
            end else if (cnt != 4'd0) begin
                if (cnt == 4'd12) begin
                    cnt         <= 4'd0;
                    out_valid   <= 1'b1;
                    out         <= latched_x ^ 32'h5A5A_0002;
                    inv_rms_out <= latched_x ^ 32'h5A5A_0002;
                end else begin
                    cnt       <= cnt + 4'd1;
                    out_valid <= 1'b0;
                end
            end else begin
                out_valid <= 1'b0;
            end
        end
    end
endmodule

module rmsnorm_scale_pipe (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [31:0] x_in,
    input  logic [31:0] w_in,
    input  logic [31:0] inv_rms,
    output logic        out_valid,
    output logic [31:0] out
);
    logic [3:0]  v_pipe;
    logic [31:0] d_pipe [0:2];

    wire [31:0] fn_val = x_in ^ {w_in[15:0], w_in[31:16]} ^ inv_rms;
    assign out_valid = v_pipe[3];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_pipe    <= 4'd0;
            d_pipe[0] <= 32'd0;
            d_pipe[1] <= 32'd0;
            d_pipe[2] <= 32'd0;
            out       <= 32'd0;
        end else begin
            v_pipe <= {v_pipe[2:0], in_valid};
            if (in_valid)  d_pipe[0] <= fn_val;
            if (v_pipe[0]) d_pipe[1] <= d_pipe[0];
            if (v_pipe[1]) d_pipe[2] <= d_pipe[1];
            if (v_pipe[2]) out       <= d_pipe[2];
        end
    end
endmodule

module swiglu_pwl64 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [31:0] gate,
    input  logic [31:0] up,
    output logic        out_valid,
    output logic [31:0] out
);
    logic [5:0]  v_pipe;
    logic [31:0] d_pipe [0:4];

    wire [31:0] fn_val = gate ^ {up[15:0], up[31:16]} ^ 32'h1357_2468;
    assign out_valid = v_pipe[5];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_pipe    <= 6'd0;
            d_pipe[0] <= 32'd0;
            d_pipe[1] <= 32'd0;
            d_pipe[2] <= 32'd0;
            d_pipe[3] <= 32'd0;
            d_pipe[4] <= 32'd0;
            out       <= 32'd0;
        end else begin
            v_pipe <= {v_pipe[4:0], in_valid};
            if (in_valid)  d_pipe[0] <= fn_val;
            if (v_pipe[0]) d_pipe[1] <= d_pipe[0];
            if (v_pipe[1]) d_pipe[2] <= d_pipe[1];
            if (v_pipe[2]) d_pipe[3] <= d_pipe[2];
            if (v_pipe[3]) d_pipe[4] <= d_pipe[3];
            if (v_pipe[4]) out       <= d_pipe[4];
        end
    end
endmodule

module rope_yarn (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    input  logic [31:0] x0,
    input  logic [31:0] x1,
    input  logic [15:0] phi,
    output logic        out_valid,
    output logic [31:0] y0,
    output logic [31:0] y1
);
    logic [6:0]  v_pipe;
    logic [31:0] y0_pipe [0:5];
    logic [31:0] y1_pipe [0:5];

    wire [31:0] fn_y0 = x0 ^ {phi, ~phi};
    wire [31:0] fn_y1 = x1 ^ {~phi, phi};
    assign out_valid = v_pipe[6];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v_pipe <= 7'd0;
            for (int k = 0; k < 6; k++) begin
                y0_pipe[k] <= 32'd0;
                y1_pipe[k] <= 32'd0;
            end
            y0 <= 32'd0;
            y1 <= 32'd0;
        end else begin
            v_pipe <= {v_pipe[5:0], in_valid};
            if (in_valid)  begin y0_pipe[0] <= fn_y0;      y1_pipe[0] <= fn_y1;      end
            if (v_pipe[0]) begin y0_pipe[1] <= y0_pipe[0]; y1_pipe[1] <= y1_pipe[0]; end
            if (v_pipe[1]) begin y0_pipe[2] <= y0_pipe[1]; y1_pipe[2] <= y1_pipe[1]; end
            if (v_pipe[2]) begin y0_pipe[3] <= y0_pipe[2]; y1_pipe[3] <= y1_pipe[2]; end
            if (v_pipe[3]) begin y0_pipe[4] <= y0_pipe[3]; y1_pipe[4] <= y1_pipe[3]; end
            if (v_pipe[4]) begin y0_pipe[5] <= y0_pipe[4]; y1_pipe[5] <= y1_pipe[4]; end
            if (v_pipe[5]) begin y0         <= y0_pipe[5]; y1         <= y1_pipe[5]; end
        end
    end
endmodule

module vec_add_fp32 #(
    parameter int PIPE_STAGES = 1
) (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        in_valid,
    output logic        in_ready,
    input  logic        in_last,
    input  logic [31:0] a,
    input  logic [31:0] b,
    output logic        out_valid,
    input  logic        out_ready,
    output logic        out_last,
    output logic [31:0] y
);
    wire [31:0] fn_y = a ^ {b[15:0], b[31:16]} ^ 32'h9E37_79B9;

    generate
        if (PIPE_STAGES == 2) begin : g_pipe2
            logic        s1_v, s1_last;
            logic [31:0] s1_y;

            wire s2_rdy = !out_valid || out_ready;
            assign in_ready = !s1_v || s2_rdy;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    s1_v      <= 1'b0;
                    s1_last   <= 1'b0;
                    s1_y      <= 32'd0;
                    out_valid <= 1'b0;
                    out_last  <= 1'b0;
                    y         <= 32'd0;
                end else begin
                    if (in_ready) begin
                        s1_v <= in_valid;
                        if (in_valid) begin
                            s1_last <= in_last;
                            s1_y    <= fn_y;
                        end
                    end
                    if (s2_rdy) begin
                        out_valid <= s1_v;
                        if (s1_v) begin
                            out_last <= s1_last;
                            y        <= s1_y;
                        end
                    end
                end
            end
        end else begin : g_pipe1
            assign in_ready = !out_valid || out_ready;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    out_valid <= 1'b0;
                    out_last  <= 1'b0;
                    y         <= 32'd0;
                end else if (in_ready) begin
                    out_valid <= in_valid;
                    if (in_valid) begin
                        out_last <= in_last;
                        y        <= fn_y;
                    end
                end
            end
        end
    endgenerate
endmodule

`default_nettype wire
