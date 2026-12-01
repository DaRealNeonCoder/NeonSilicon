# Timing constraints for tt_um_neon_mxdot (SPEC section 9, M4 / M5).
# Target: 50 MHz. The host is synchronous to clk (decision D9) and changes inputs away from the
# rising edge, so each IO path gets a budget of 40% of the period for the pad and board.
create_clock -name clk -period 20.0 [get_ports clk]
set_clock_uncertainty 0.25 [get_clocks clk]
set_clock_transition 0.15 [get_clocks clk]

set io_delay 8.0
set_input_delay  $io_delay -clock clk [get_ports {ui_in[*] uio_in[*] ena}]
set_output_delay $io_delay -clock clk [get_ports {uo_out[*] uio_out[*] uio_oe[*]}]

set_driving_cell -lib_cell sky130_fd_sc_hd__buf_2 -pin X [all_inputs]
set_load 0.05 [all_outputs]

# rst_n is asynchronous: it only asserts the reset synchronizer, whose output is timed normally.
set_false_path -from [get_ports rst_n]
