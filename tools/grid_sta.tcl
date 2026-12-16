# Independent STA from a completed detailed route and SPEF.
set top $::env(TOP)
set script_dir [file dirname [info script]]
source [file join $script_dir asap7_openroad.tcl]

set corner TT
if {[info exists ::env(ASAP7_CORNER)]} {
    set corner $::env(ASAP7_CORNER)
}
if {$corner ni {TT SS FF}} {
    error "ASAP7_CORNER must be TT, SS, or FF"
}
read_asap7_liberties [list $corner]
read_db routed.odb
if {[[ord::get_db_block] getName] ne $top} { error "Unexpected layout for $top" }
source [file join $script_dir grid_constraints.tcl]
set_propagated_clock [all_clocks]
read_spef routed.spef
report_parasitic_annotation -report_unannotated
puts "NEON_STA_CORNER $corner"
puts "NEON_EXTRACTED $top"
begin_asap7_metrics extracted_$corner post_route_extracted
report_asap7_cell_metrics
report_asap7_timing_metrics
report_clock_skew_metric
utl::pop_metrics_stage
report_design_area
report_clock_min_period
report_worst_slack -max -digits 3
report_worst_slack -min -digits 3
report_check_types -max_slew -violators -digits 3
report_checks -path_delay max -digits 3
report_checks -path_delay min -digits 3
puts "NEON_DONE"
