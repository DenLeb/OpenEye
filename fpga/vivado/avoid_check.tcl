# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
#
# Check after routing which cells and routing switches (PIPs) of a design lie in avoided tiles.
# Sourced by create_project.tcl (-avoid_regions, -avoid_rects, -check_rects); can also be used on
# an opened implementation, e.g. to check an existing project against other tiles:
#
#   open_project p.xpr; open_run impl_1
#   source avoid_check.tcl
#   avoid_use [rects_tiles {SLICE_X22Y86:SLICE_X41Y103 SLICE_X22Y116:SLICE_X41Y133}] "defect rects"

# Tiles between the corners of a slice rectangle (also BRAM, DSP and interconnect columns).
proc rect_tiles {r} {
    return [rects_tiles [list $r]]
}

# Tiles of several slice rectangles, as one collection. (Expanding collections with {*} into a Tcl
# list would cut them at tcl.collectionResultDisplayLimit, 500 objects by default.)
proc rects_tiles {rects} {
    set terms {}
    foreach r $rects {
        lassign [split $r :] a b
        foreach c [list $a $b] { if {![llength [get_sites -quiet $c]]} { error "slice rectangle: site $c does not exist on this device" } }
        set ta [get_tiles -of_objects [get_sites $a]]; set tb [get_tiles -of_objects [get_sites $b]]
        set x0 [expr {min([get_property GRID_POINT_X $ta], [get_property GRID_POINT_X $tb])}]
        set x1 [expr {max([get_property GRID_POINT_X $ta], [get_property GRID_POINT_X $tb])}]
        set y0 [expr {min([get_property GRID_POINT_Y $ta], [get_property GRID_POINT_Y $tb])}]
        set y1 [expr {max([get_property GRID_POINT_Y $ta], [get_property GRID_POINT_Y $tb])}]
        lappend terms "(GRID_POINT_X >= $x0 && GRID_POINT_X <= $x1 && GRID_POINT_Y >= $y0 && GRID_POINT_Y <= $y1)"
    }
    return [get_tiles -filter [join $terms " || "]]
}

# Report the cells and the nets with PIPs in `tiles` and return {cells nets pips}. Only routing
# switches inside the tiles use their configuration bits; nets that merely pass on a long wire do
# not count. Clock and reset nets of the PS and the BUFG_PS (fixed at the PS) are only reported.
# The summary line starts with "INFO: <kind>:"; kind avoid_regions/avoid_rects is read by
# dse/openeye_dse/build.py.
proc avoid_use {tiles label {kind avoid_regions} {prefix "INFO:  "}} {
    set cells [get_cells -quiet -of_objects [get_sites -quiet -of_objects $tiles]]
    foreach c [filter -quiet $cells {REF_NAME == BUFG_PS}] { puts "$prefix PS clock buffer (fixed at the PS, not checked) $c [get_property LOC $c]" }
    set cells [filter -quiet $cells {REF_NAME != BUFG_PS}]
    set tset [dict create]
    foreach t $tiles { dict set tset $t 1 }
    set touch [filter -quiet [get_nets -quiet -of_objects [get_nodes -quiet -of_objects $tiles]] {TYPE != POWER && TYPE != GROUND}]
    # Only the clock nets of the BUFG_PS are excluded; a net on a BUFG of the PL (e.g. -reset_bufg)
    # is checked like any other net.
    set ps_nets {}
    set checked {}
    foreach n $touch {
        set ps [string match {*/pl_clk_unbuffered*} $n]
        if {[string match {*/pl_resetn0*} $n]} { set ps 1 }
        if {[get_property TYPE $n] eq "GLOBAL_CLOCK"} {
            set drv [get_cells -quiet -of_objects [get_pins -quiet -leaf -of_objects $n -filter {DIRECTION == OUT}]]
            if {[llength [filter -quiet $drv {REF_NAME == BUFG_PS}]]} { set ps 1 }
        }
        if {$ps} { lappend ps_nets $n } else { lappend checked $n }
    }
    set nets {}
    set pips 0
    foreach n $checked {
        # a PIP is named <tile>/<tile type>.<from>-><to>
        set used {}
        foreach p [get_pips -quiet -of_objects $n] {
            set t [lindex [split $p /] 0]
            if {[dict exists $tset $t]} { lappend used $t }
        }
        if {[llength $used]} {
            lappend nets $n
            incr pips [llength $used]
            puts "$prefix net $n uses [llength $used] PIPs in [lsort -unique $used]"
        }
    }
    puts "INFO: $kind: [llength $tiles] tiles, [llength $cells] cells, [llength $touch] nets touch $label, [llength $nets] use $pips PIPs there"
    foreach n $ps_nets { puts "$prefix clock or reset net of the PS (not checked) $n" }
    return [list [llength $cells] [llength $nets] $pips]
}
