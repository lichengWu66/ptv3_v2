# =============================================================================
# vivado_synth.tcl  –  Vivado 综合实现脚本
# =============================================================================
set PART "xcku060-ffva1156-2-i"
set TOP  "ptv3_top"

set RTL_SOURCES {
    rtl/utils/sat_cast_i32_i8.v
    rtl/utils/popcount128.v
    rtl/core/pe_mac.v
    rtl/core/pe_array.v
    rtl/core/lut_engine.v
    rtl/core/dyt_norm.v
    rtl/core/spatial_reg3d.v
    rtl/core/bitmap_builder.v
    rtl/core/linear_proj.v
    rtl/core/fine_grain_attn.v
    rtl/memory/feat_bank_mem.v
    rtl/memory/weight_bank_mem.v
    rtl/memory/bitmap_bram.v
    rtl/memory/coord_bram.v
    rtl/memory/qkv_bram.v
    rtl/control/axi_master.v
    rtl/control/ctrl_fsm.v
    rtl/control/cpe_ctrl.v
    rtl/control/attn_ctrl.v
    rtl/control/mlp_ctrl.v
    rtl/ptv3_top.v
}

create_project ptv3_ku060 ./ptv3_ku060 -part $PART -force
set_property target_language Verilog [current_project]
foreach f $RTL_SOURCES { add_files -norecurse $f }
add_files -fileset constrs_1 -norecurse constraints/ptv3_ku060.xdc
add_files -norecurse rtl/lut_params_i8.hex
set_property top $TOP [current_fileset]

puts "=== SYNTHESIS ==="
synth_design -top $TOP -part $PART \
    -strategy "Flow_PerfOptimized_high" \
    -flatten_hierarchy rebuilt \
    -retiming \
    -directive AlternateRoutability

file mkdir reports
report_timing_summary -file reports/synth_timing.rpt
report_utilization    -file reports/synth_util.rpt -hierarchical
report_drc            -file reports/synth_drc.rpt

puts "=== OPT ==="
opt_design -directive AggressiveExplore

puts "=== PLACE ==="
place_design -directive AltSpreadLogic_high
phys_opt_design -directive AggressiveFanoutOpt
report_timing_summary -file reports/placed_timing.rpt

puts "=== ROUTE ==="
route_design -directive AggressiveExplore

report_timing_summary -file reports/routed_timing.rpt -max_paths 20
report_utilization    -file reports/routed_util.rpt   -hierarchical
report_power          -file reports/routed_power.rpt

file mkdir bitstream
write_bitstream -force bitstream/ptv3_ku060.bit
puts "=== DONE ==="
