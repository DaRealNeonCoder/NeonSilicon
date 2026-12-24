# Resume a placed ASAP7 design in separate processes to bound peak memory.
set top $::env(TOP)
set p $::env(PLATFORM)
set dir [file dirname [info script]]
source [file join $dir asap7_openroad.tcl]
set phase $::env(NEON_PHASE)
if {$phase eq "cts"} {
    read_asap7_liberties {TT}
    read_db $::env(NEON_PLACED)
} elseif {$phase eq "global_route"} {
    read_db cts.odb
} else {
    error "Unexpected checkpoint phase $phase"
}
if {[[ord::get_db_block] getName] ne $top} { error "Unexpected layout for $top" }
set_routing_layers -signal M2-M7 -clock M4-M7
set_global_routing_layer_adjustment M2-M7 0.25
if {$phase eq "cts"} {
    source [file join $dir grid_constraints.tcl]
    source $p/setRC.tcl
    # Only structural floorplan counts are available from the restored ODB.
    begin_asap7_metrics floorplan pre_route_estimate
    utl::metric_int design__restored_placement 1
    utl::metric_int design__timing_eco 0
    utl::metric_int design__repair_enabled 0
    utl::metric_int design__route_corner_count 1
    report_asap7_cell_metrics
    utl::pop_metrics_stage
    begin_asap7_metrics global_place pre_route_estimate
    detailed_placement
    estimate_parasitics -placement
    report_asap7_cell_metrics
    report_asap7_timing_metrics
    utl::pop_metrics_stage
    begin_asap7_metrics cts pre_route_estimate
    clock_tree_synthesis -buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R} -root_buf BUFx8_ASAP7_75t_R
    set_propagated_clock [all_clocks]
    detailed_placement
    check_placement
    global_connect
    write_db cts.odb
    report_asap7_cell_metrics
    utl::pop_metrics_stage
} else {
    # Physical routing only. Signoff timing runs later on the extracted SPEF.
    begin_asap7_metrics global_route pre_route_estimate
    global_route -critical_nets_percentage 0 -verbose
    repair_antennas -jumper_only
    write_guides route.guide
    global_connect
    write_db global.odb
    report_asap7_cell_metrics
    utl::pop_metrics_stage
}
puts "NEON_DONE"
