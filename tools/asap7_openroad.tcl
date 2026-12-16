# Shared setup for the standalone ASAP7 physical and timing flows.
proc read_asap7_liberties {corners} {
    set multi_corner [expr {[llength $corners] > 1}]
    set scene_api [expr {$multi_corner && [llength [info commands define_scene]] > 0}]
    if {$multi_corner && !$scene_api} {
        define_corners {*}$corners
    }
    foreach corner $corners {
        set corner_args {}
        if {$multi_corner && !$scene_api} {
            set corner_args [list -corner $corner]
        }
        set libraries {}
        foreach vt {RVT LVT SLVT} {
            foreach {family rev} {SEQ 220123 INVBUF 220122 SIMPLE 211120 AO 211120 OA 211120} {
                if {$family eq "SIMPLE" && $vt eq "RVT" && $corner eq "FF"} {
                    set rev 250407
                }
                set name asap7sc7p5t_${family}_${vt}_${corner}_nldm_${rev}.lib
                set path [file join $::env(ASAP7_DIR) $name]
                read_liberty {*}$corner_args $path
                lappend libraries $path
            }
        }
        if {$scene_api} {
            dict set scene_libraries $corner $libraries
        }
    }
    if {$scene_api} {
        foreach corner $corners {
            define_scene $corner -liberty [dict get $scene_libraries $corner]
        }
        set_scene [lindex $corners 0]
    }
}

proc begin_asap7_metrics {stage measurement_kind} {
    utl::push_metrics_stage ${stage}__{}
    utl::metric measurement_kind $measurement_kind
}

proc report_asap7_timing_metrics {} {
    report_worst_slack_metric -setup
    report_worst_slack_metric -hold
    report_tns_metric -setup
    report_tns_metric -hold
    report_fmax_metric
    report_erc_metrics
    # Preserve the register-only Fmax definition used in the original logs.
    foreach clock [all_clocks] {
        set period [sta::find_clk_min_period $clock 0]
        if {$period > 0} {
            utl::metric_float timing__reg_to_reg__fmax__clock:[get_name $clock] [expr {1.0 / $period}]
        }
    }
}

proc report_asap7_cell_metrics {} {
    report_design_area_metrics
    set vt_counts [dict create R 0 L 0 SL 0]
    foreach inst [[ord::get_db_block] getInsts] {
        set master [$inst getMaster]
        if {[$master getType] eq "CORE" && [regexp {_ASAP7_75t_(R|L|SL)$} [$master getName] -> vt]} {
            dict incr vt_counts $vt
        }
    }
    foreach {vt tag} {R rvt L lvt SL slvt} {
        utl::metric_int design__instance__count__${tag} [dict get $vt_counts $vt]
    }
}

proc check_asap7_power_grid {} {
    set unconnected 0
    foreach inst [[ord::get_db_block] getInsts] {
        foreach pin [$inst getITerms] {
            set type [[$pin getMTerm] getSigType]
            if {$type in {POWER GROUND} && [$pin getNet] eq "NULL"} {
                incr unconnected
            }
        }
    }
    utl::metric_int power__grid__unconnected_pins $unconnected
    puts "NEON_PDN_UNCONNECTED_PINS $unconnected"
    foreach net {VDD VSS} {
        set status pass
        if {[catch {check_power_grid -net $net} message]} {
            set status fail
            puts "NEON_PDN_CHECK_ERROR $net $message"
        }
        utl::metric power__grid__connectivity__${net} $status
        puts "NEON_PDN_CONNECTIVITY $net $status"
    }
}
