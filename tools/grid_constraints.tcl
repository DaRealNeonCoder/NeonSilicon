# Common block boundary assumptions in ASAP7 library units (ps and fF).
report_units
create_clock -name core_clk -period 2400 [get_ports clk]
set_input_delay -clock core_clk 100 [all_inputs -no_clock]
set_output_delay -clock core_clk 100 [all_outputs]
set_input_transition 20 [all_inputs -no_clock]
set_load 2 [all_outputs]
