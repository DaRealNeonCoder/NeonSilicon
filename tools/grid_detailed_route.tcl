# Route and extract an ASAP7 global checkpoint in a fresh OpenROAD process.
# TritonRoute and OpenRCX use the physical views stored in the ODB, so no
# timing libraries need to be resident while the detailed router runs.
set top $::env(TOP)
source [file join [file dirname [info script]] asap7_openroad.tcl]

read_db global.odb
if {[[ord::get_db_block] getName] ne $top} { error "Unexpected layout for $top" }
set_routing_layers -signal M2-M7 -clock M4-M7
read_guides route.guide

begin_asap7_metrics detailed_route pre_route_estimate
set route_args {}
if {$top eq "grid_acc"} {
    set route_args {-or_seed 13 -drc_report_iter_step 5}
}
detailed_route {*}$route_args -output_drc drc.rpt
if {![design_is_routed]} { error "Detailed route left unrouted nets in $top" }
check_antennas -report_file antenna.rpt
utl::metric_int route__antenna_violation_count [ant::antenna_violation_count]
set fillers {}
foreach vt {R L SL} {
    lappend fillers FILLER_ASAP7_75t_${vt} FILLERxp5_ASAP7_75t_${vt}
}
filler_placement $fillers
global_connect
check_asap7_power_grid
report_asap7_cell_metrics
utl::pop_metrics_stage

write_db routed.odb
write_def routed.def
extract_parasitics -ext_model_file [file join $::env(PLATFORM) rcx_patterns.rules]
write_spef routed.spef
puts "NEON_ROUTED $top"
puts "NEON_DONE"
