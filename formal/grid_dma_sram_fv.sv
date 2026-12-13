`default_nettype none
module grid_dma_sram_fv (
    input wire clk, rst_n, launch, load,
    input wire [2:0] length_minus_one, load_row,
    input wire [7:0] load_byte,
    input wire [1:0] sink_ready
);
    initial assume(!rst_n);
    wire [3:0] beats = 1 + {1'b0, length_minus_one};
    wire [1:0] idle, offer, accept, done, present, last;
    wire [75:0] addresses;
    wire [7:0] data [0:1];
    wire start = launch && (&idle);
    wire req_valid, req_ready, mismatch, rsp_valid, fault;
    wire [37:0] req_addr;
    wire [34815:0] rsp_data;
    wire read = req_valid && req_ready;
    wire [1:0] pop = present & sink_ready;

    for (genvar n=0; n<2; n++) begin : reader
        wire [17:0] addr;
        assign addresses[n*38+:38] = {20'b0, addr};
        weight_dma_burst #(.ADDR_W(18), .COUNT_W(4), .DATA_W(8),
                           .MAX_OUTSTANDING(2)) dma (
            .clk, .rst_n, .desc_valid(start), .desc_ready(idle[n]),
            .desc_base_addr(18'd4352), .desc_num_beats(beats),
            .desc_stride(16'd17408), .done(done[n]),
            .req_valid(offer[n]), .req_ready(accept[n]), .req_addr(addr),
            .rsp_valid, .rsp_rdata(rsp_data[7:0]), .out_valid(present[n]),
            .out_ready(sink_ready[n]), .out_data(data[n]), .out_last(last[n])
        );
    end
    grid_multicast #(.C(2)) multicast (
        .clk, .rst_n, .valid(offer), .addr(addresses), .ready(accept),
        .req_valid, .req_addr, .req_ready, .mismatch
    );
    grid_weight_sram #(.STACK(1), .STRIPES(8)) memory (
        .clk, .rst_n, .load(load && rst_n), .load_bank(5'd0),
        .load_stripe({17'b0, load_row}), .load_data({2040'b0, load_byte}),
        .req_valid, .req_addr, .req_ready, .rsp_valid, .rsp_data, .fault
    );

    // Score each descriptor independently of FIFO pointers. Preserve
    // initialized bytes across reset, just as the memory array does.
    logic [3:0] total, issued, returned;
    logic [7:0] initialized = 0;
    logic [7:0] contents [0:7], responses [0:7];
    logic check_byte;
    logic [7:0] expected_byte;
    logic interrupted = 0;
    always @(posedge clk) begin
        if (!rst_n) begin
            total <= 0;
            issued <= 0;
            returned <= 0;
            if (!$initstate && $past(read)) interrupted <= 1;
        end else begin
            assert(!fault && !mismatch);
            assert(req_valid == (&offer));
            assert(accept == {2{read}});
            assert(returned <= issued && issued <= total);
            assert(rsp_valid == $past(read));
            assert(issued == returned + rsp_valid);
            if (req_valid) begin
                assert(req_ready == !load);
                assert(req_addr == 4352 + issued * 17408);
            end
            if ($past(req_valid && !req_ready))
                assert(req_valid && req_addr == $past(req_addr));
            if (start) begin
                assert(issued == total && returned == total);
                total <= beats;
                issued <= 0;
                returned <= 0;
            end
            if (load) begin
                initialized[load_row] <= 1;
                contents[load_row] <= load_byte;
            end
            if (read) begin
                assert(issued < total);
                issued <= issued + 1;
                check_byte <= initialized[issued[2:0]];
                expected_byte <= contents[issued[2:0]];
            end
            if (rsp_valid) begin
                if (check_byte) assert(rsp_data[7:0] == expected_byte);
                responses[returned[2:0]] <= rsp_data[7:0];
                returned <= returned + 1;
            end
            cover(rsp_valid && check_byte && load);
            cover(read && $past(req_valid && load));
            cover(interrupted && (&done));
            cover(total == 8 && (&done));
            cover(done == 2'b01 && present[1] && !sink_ready[1]);
        end
    end

    for (genvar i=0; i<2; i++) begin : scoreboard
        logic [3:0] consumed;
        always @(posedge clk) begin
            if (!rst_n || start) consumed <= 0;
            else if (pop[i]) consumed <= consumed + 1;
            if (rst_n) begin
                assert(consumed <= returned && issued - consumed <= 2);
                assert(idle[i] == (consumed == total));
                assert(offer[i] == (issued < total && issued - consumed < 2));
                assert(present[i] == (consumed < returned));
                assert(done[i] == $past(rst_n && pop[i] && last[i]));
                if (present[i]) begin
                    assert(data[i] == responses[consumed[2:0]]);
                    assert(last[i] == (consumed + 1 == total));
                end
                if ($past(rst_n && present[i] && !sink_ready[i])) begin
                    assert(present[i] && data[i] == $past(data[i]));
                    assert(last[i] == $past(last[i]));
                end
                if ($past(offer[i] && !accept[i]))
                    assert(offer[i] && addresses[38*i+:38] == $past(addresses[38*i+:38]));
                cover(issued - consumed == 2 && offer[1-i] && !offer[i]);
            end
        end
    end
endmodule
`default_nettype wire
