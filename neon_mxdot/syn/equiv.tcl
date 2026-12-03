# M4: sequential equivalence of the RTL (gold) and the synthesized sky130 netlist (gate).
# Run from neon_mxdot:  LIB=<liberty> NETLIST=build/syn/tt_um_neon_mxdot.v yosys -c syn/equiv.tcl
# Lowers both designs to bit-level synchronous AIGERs (matching async resets via async2sync and
# legalizing to posedge 0-init flops), then runs ABC's inductive sequential equivalence checker
# (dsec). Fails cleanly if "Networks are equivalent" is not reported.
yosys -import

set lib  $::env(LIB)
set net  $::env(NETLIST)
set rows [expr {[info exists ::env(ROWS)] ? $::env(ROWS) : 4}]
set outdir [file dirname $net]
set gold_aig "$outdir/equiv_gold.aig"
set gate_aig "$outdir/equiv_gate.aig"

read_verilog -sv rtl/mxdot_lane.sv rtl/mxdot_dotpath.sv rtl/mxdot_fma.sv rtl/mxdot_core.sv rtl/mxdot_bist.sv rtl/tt_um_neon_mxdot.sv
hierarchy -check -top tt_um_neon_mxdot -chparam ROWS $rows
prep -flatten -top tt_um_neon_mxdot
memory_map
techmap
opt -fast
async2sync
techmap
simplemap
setundef -zero -init
dfflegalize -cell {$_DFF_P_} 0
aigmap
opt_clean
write_aiger -zinit -symbols $gold_aig

design -reset
read_liberty -ignore_miss_func $lib
read_verilog $net
prep -flatten -top tt_um_neon_mxdot
async2sync
techmap
simplemap
setundef -zero -init
dfflegalize -cell {$_DFF_P_} 0
aigmap
opt_clean
write_aiger -zinit -symbols $gate_aig

set dsec_out [exec yosys-abc -c "dsec -F 6 -v $gold_aig $gate_aig"]
puts $dsec_out
if {![string match "*Networks are equivalent*" $dsec_out]} {
    error "M4 equivalence failed: ABC dsec did not prove RTL == netlist"
}
