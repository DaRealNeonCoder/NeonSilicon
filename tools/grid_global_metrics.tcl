# Recover global-route metrics from a written ODB after the route process exits.
set top $::env(TOP)
set p $::env(PLATFORM)
set dir [file dirname [info script]]
source [file join $dir asap7_openroad.tcl]
read_lef $p/asap7_tech_1x_201209.lef
foreach vt {R L SL} { read_lef $p/asap7sc7p5t_28_${vt}_1x_220121a.lef }
read_asap7_liberties {TT}
read_db global.odb
if {[[ord::get_db_block] getName] ne $top} { error "Unexpected global-route database" }
source [file join $dir grid_constraints.tcl]
source $p/setRC.tcl
set_propagated_clock [all_clocks]
estimate_parasitics -global_routing
begin_asap7_metrics global_route pre_route_estimate
utl::metric_int design__route_corner_count 1
utl::metric_int design__timing_eco 0
utl::metric_int design__repair_enabled 0
report_asap7_cell_metrics
report_asap7_timing_metrics
report_clock_min_period
puts "NEON_DONE"
