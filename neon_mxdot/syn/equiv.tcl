# M4: equivalence of the RTL (gold) and the synthesized sky130 netlist (gate).
# Run from hw/neon_mxdot:  LIB=<liberty> NETLIST=build/syn/tt_um_neon_mxdot.v yosys -c syn/equiv.tcl
# The cells' logic comes from their Liberty "function" / "ff" groups (read_liberty without -lib).
# equiv_simple proves most points combinationally; equiv_induct handles the rest by induction
# over the matched registers. equiv_status -assert fails the run on any unproven point.
yosys -import

set lib $::env(LIB)
set net $::env(NETLIST)
set rows [expr {[info exists ::env(ROWS)] ? $::env(ROWS) : 4}]

read_verilog -sv rtl/mxdot_lane.sv rtl/mxdot_dotpath.sv rtl/mxdot_fma.sv rtl/mxdot_core.sv rtl/tt_um_neon_mxdot.sv
hierarchy -top tt_um_neon_mxdot -chparam ROWS $rows
proc; flatten; opt_clean; memory -nomap; memory_map; opt -fast
async2sync
rename tt_um_neon_mxdot gold
design -stash gold

read_liberty -ignore_miss_func $lib
read_verilog $net
hierarchy -top tt_um_neon_mxdot
flatten; opt_clean
async2sync
rename tt_um_neon_mxdot gate
design -stash gate

design -copy-from gold -as gold gold
design -copy-from gate -as gate gate
equiv_make gold gate equiv
hierarchy -top equiv
equiv_simple -seq 5
equiv_induct -seq 5
equiv_status -assert
