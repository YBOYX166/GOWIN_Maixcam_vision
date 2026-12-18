# =====================================================================
# 命令行综合 + 布局布线（Gowin EDA）
#   用法：
#     /Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/bin/gw_sh \
#         run_build.tcl
# =====================================================================
open_project spi_lcd.gprj
set_option -use_cpu_as_gpio 1
set_option -use_sspi_as_gpio 1
set_option -global_freq 100
set_option -top_module top
set_option -place_option 2
set_option -route_option 1
puts "PROJECT_OPENED"
run syn
puts "SYN_DONE"
run pnr
puts "PNR_DONE"
