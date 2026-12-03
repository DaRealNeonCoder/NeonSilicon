# M7: synthesis of mxdot_wide_array (P=32 lanes x R=16 rows = 512 MACs/cycle) to sky130_fd_sc_hd.
# Run from neon_mxdot: LIB=<liberty> OUT=build/syn_wide yosys -c syn/synth_wide.tcl
yosys -import

set lib  $::env(LIB)
set out  $::env(OUT)
set rows [expr {[info exists ::env(WIDE_ROWS)] ? $::env(WIDE_ROWS) : 16}]
file mkdir $out

read_liberty -lib $lib
read_verilog -sv rtl/mxdot_lane.sv rtl/mxdot_wide_row.sv rtl/mxdot_wide_array.sv
hierarchy -check -top mxdot_wide_array -chparam ROWS $rows
synth -top mxdot_wide_array
dfflibmap -liberty $lib
abc -liberty $lib -D 5000
opt_clean
tee -o $out/area_by_module.txt stat -liberty $lib
flatten
opt_clean -purge
tee -o $out/area.txt stat -liberty $lib
check -assert
