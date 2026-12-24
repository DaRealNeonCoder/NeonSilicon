# ASAP7 SS/TT/FF timing with RVT/LVT/SLVT cells. Run from the output directory.
set p $::env(PLATFORM)
set top $::env(TOP)
set script_dir [file dirname [info script]]
source [file join $script_dir asap7_openroad.tcl]

# A routing baseline may omit timing ECOs. Keep the same SDC and report
# actual violations at every stage, including independent extracted STA.
set timing_eco 1
set design_repair 1
if {[info exists ::env(ASAP7_REPAIR_DESIGN)]} {
    set design_repair $::env(ASAP7_REPAIR_DESIGN)
}
if {[info exists ::env(ASAP7_TIMING_ECO)]} {
    set timing_eco $::env(ASAP7_TIMING_ECO)
}
set setup_margin [expr {$top eq "grid_acc" ? 300 : 0}]
if {[info exists ::env(ASAP7_SETUP_MARGIN_PS)]} {
    set setup_margin $::env(ASAP7_SETUP_MARGIN_PS)
    if {![string is double -strict $setup_margin] || $setup_margin < 0 || ![expr {abs($setup_margin) < Inf}]} {
        error "ASAP7_SETUP_MARGIN_PS must be a finite nonnegative number"
    }
}
read_lef $p/asap7_tech_1x_201209.lef
foreach vt {R L SL} {
    read_lef $p/asap7sc7p5t_28_${vt}_1x_220121a.lef
}
# Reduce placement memory for large designs. Extracted STA still runs
# separately on TT, SS and FF using the final SPEF.
set corners {TT SS FF}
if {[info exists ::env(ASAP7_ROUTE_TT_ONLY)] && $::env(ASAP7_ROUTE_TT_ONLY)} {
    set corners {TT}
}
read_asap7_liberties $corners
read_verilog $::env(NETLIST)
link_design $top
source [file join $script_dir grid_constraints.tcl]

begin_asap7_metrics floorplan pre_route_estimate
utl::metric_int design__timing_eco $timing_eco
utl::metric_int design__repair_enabled $design_repair
utl::metric_int design__route_corner_count [llength $corners]
initialize_floorplan -utilization 35 -aspect_ratio 1 -core_space 1.08 -site asap7sc7p5t
source $p/make_tracks.tcl
source $p/setRC.tcl
source $p/global_connect.tcl
tapcell -distance 25 -tapcell_master TAPCELL_ASAP7_75t_R -endcap_master TAPCELL_ASAP7_75t_R
global_connect
source $p/grid_strategy-M1-M2-M5-M6.tcl
pdngen
set_routing_layers -signal M2-M7 -clock M4-M7
set_global_routing_layer_adjustment M2-M7 0.25
place_pins -hor_layers M4 -ver_layers M5
report_asap7_cell_metrics
utl::pop_metrics_stage

begin_asap7_metrics global_place pre_route_estimate
# Leave a site on each side for grid_acc M1 signal pin access.
if {$top eq "grid_acc"} {
    set_placement_padding -global -left 1 -right 1
}
global_placement -density 0.55
if {!$design_repair && [info exists ::env(NEON_PLACEMENT_DB)]} {
    set checkpoint $::env(NEON_PLACEMENT_DB)
    write_db "$checkpoint.tmp"
    file rename -force "$checkpoint.tmp" $checkpoint
    puts "NEON_PLACEMENT_CHECKPOINT $checkpoint"
}
if {$design_repair} {
    estimate_parasitics -placement
    repair_design
} else {
    puts "NEON_DESIGN_REPAIR disabled"
}
if {$timing_eco} {
    detailed_placement
    estimate_parasitics -placement
    repair_timing -setup -setup_margin $setup_margin -skip_pin_swap -repair_tns 100
}
puts "NEON_LEGALIZE $top"
detailed_placement
estimate_parasitics -placement
report_asap7_cell_metrics
report_asap7_timing_metrics
utl::pop_metrics_stage

begin_asap7_metrics cts pre_route_estimate
set cts_args {-buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R} -root_buf BUFx8_ASAP7_75t_R}
if {$timing_eco && [info exists sta::cmd_args(clock_tree_synthesis)] &&
    [string match *-useful_skew* $sta::cmd_args(clock_tree_synthesis)]} {
    lappend cts_args -useful_skew
    set useful_skew requested
} else {
    set useful_skew unavailable
}
puts "NEON_CTS_USEFUL_SKEW $useful_skew"
utl::metric clock__useful_skew $useful_skew
clock_tree_synthesis {*}$cts_args
set delay_buffer_count [llength [get_cells -quiet delaybuf_*]]
utl::metric_int clock__delay_buffer_count $delay_buffer_count
puts "NEON_CTS_DELAY_BUFFERS $delay_buffer_count"
set_propagated_clock [all_clocks]
if {$timing_eco} {
    detailed_placement
    estimate_parasitics -placement
    repair_timing -hold -setup_margin $setup_margin
}
detailed_placement
estimate_parasitics -placement
check_placement
report_clock_skew
report_clock_skew_metric
report_asap7_cell_metrics
report_asap7_timing_metrics
utl::pop_metrics_stage

begin_asap7_metrics global_route pre_route_estimate
puts "NEON_START_GLOBAL_ROUTE $top"
global_route
if {$timing_eco || $design_repair} {
    estimate_parasitics -global_routing
    global_route -start_incremental
}
if {$timing_eco} {
    repair_timing -setup -setup_margin $setup_margin -skip_pin_swap -repair_tns 100
    repair_timing -hold -setup_margin $setup_margin
    repair_timing -recover_power 10 -setup_margin $setup_margin
}
# Repair slew after hold buffering and power recovery, with headroom for routed RC.
if {$design_repair} { repair_design -slew_margin 20 }
if {$timing_eco || $design_repair} {
    detailed_placement
    global_route -end_incremental
}
repair_antennas -jumper_only
write_guides route.guide
estimate_parasitics -global_routing
global_connect
report_asap7_cell_metrics
report_asap7_timing_metrics
puts "NEON_GLOBAL $top"
report_checks -digits 3
report_clock_min_period
report_worst_slack -max -digits 3
report_worst_slack -min -digits 3
write_db global.odb
check_asap7_power_grid
utl::pop_metrics_stage
puts "NEON_DONE"
