// FP-independent KV store boundary: Q8.8 to signed INT8 in units of 1/32.
// Nearest, ties away from zero, saturated. K and V share the same format.
`default_nettype none
module kv_quant_int8 #(parameter int N=1024) (
    input logic [N*16-1:0] kv_in,
    output logic [N*8-1:0] kv_out
);
    function automatic logic [7:0] quant(input logic signed [15:0] x);
        logic signed [16:0] rounded;
        rounded=(17'(x)+(x<0 ? 17'sd3 : 17'sd4))>>>3;
        quant=rounded>127 ? 8'h7f : (rounded < -128 ? 8'h80 : rounded[7:0]);
    endfunction
    for (genvar i=0;i<N;i++) begin : channel
        assign kv_out[i*8+:8]=quant(kv_in[i*16+:16]);
    end
endmodule
`default_nettype wire
