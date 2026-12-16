# M4: synthesis of tt_um_neon_mxdot to sky130_fd_sc_hd with Yosys + ABC.
# Run from hw/neon_mxdot:  LIB=<liberty> OUT=build/syn yosys -c syn/synth.tcl
# Area is reported per module (hierarchy kept through mapping), then the design is flattened
# for the netlist. ABC maps with a 20 ns delay target and prints the worst combinational delay
# of each module ("Delay =" lines in the log): an estimate before placement, not signoff STA.
yosys -import

set lib  $::env(LIB)
set out  $::env(OUT)
set rows [expr {[info exists ::env(ROWS)] ? $::env(ROWS) : 4}]
file mkdir $out

read_liberty -lib $lib
# Prefer yosys-slang (read_slang) when the plugin is available; fall back to
# the built-in Yosys SystemVerilog frontend otherwise.
set use_slang 0
if {![catch {exec yosys -m slang -p "help"} slang_help]} {
    if {[string first "read_slang" $slang_help] >= 0} { set use_slang 1 }
}
if {$use_slang} {
    puts "INFO: using yosys-slang read_slang frontend"
    # read_slang elaborates the top itself, so apply the ROWS parameter via -G.
    read_slang --top tt_um_neon_mxdot -G ROWS=$rows rtl/mxdot_lane.sv rtl/mxdot_dotpath.sv rtl/mxdot_fma.sv rtl/mxdot_core.sv rtl/mxdot_bist.sv rtl/tt_um_neon_mxdot.sv
    hierarchy -check -top tt_um_neon_mxdot
} else {
    puts "INFO: yosys-slang plugin not found; using read_verilog -sv"
    read_verilog -sv rtl/mxdot_lane.sv rtl/mxdot_dotpath.sv rtl/mxdot_fma.sv rtl/mxdot_core.sv rtl/mxdot_bist.sv rtl/tt_um_neon_mxdot.sv
    hierarchy -check -top tt_um_neon_mxdot -chparam ROWS $rows
}
synth -top tt_um_neon_mxdot
dfflibmap -liberty $lib
abc -liberty $lib -D 20000
opt_clean
tee -o $out/area_by_module.txt stat -liberty $lib

flatten
opt_clean -purge
hilomap -singleton -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
setundef -zero
splitnets
opt_clean -purge
tee -o $out/area.txt stat -liberty $lib
check -assert
write_verilog -noattr -noexpr $out/tt_um_neon_mxdot.v
