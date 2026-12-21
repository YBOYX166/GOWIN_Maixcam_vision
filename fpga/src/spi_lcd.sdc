# =====================================================================
# SPI 视频 + RGB LCD 最小工程时序约束
#   50MHz 输入 -> PLL -> 33.33MHz(LCD) / 150MHz(SPI 过采样)
#   注意：Gowin SDC 不支持行续接符 '\'，每条命令必须写在一行内。
# =====================================================================
create_clock -name clk50 -period 20.000 [get_ports {Clk}]

create_generated_clock -name lcd_clk -source [get_ports {Clk}] -master_clock clk50 -multiply_by 2 -divide_by 3 [get_pins {u_pll/u_pll_0/PLL_inst/CLKOUT0}]
create_generated_clock -name spi_clk -source [get_ports {Clk}] -master_clock clk50 -multiply_by 2 [get_pins {u_pll/u_pll_0/PLL_inst/CLKOUT2}]
create_generated_clock -name mem400 -source [get_ports {Clk}] -master_clock clk50 -multiply_by 8 -divide_by 1 [get_pins {u_pll/u_pll_0/PLL_inst/CLKOUT1}]
create_generated_clock -name ddr_clk_x1 -source [get_pins {u_pll/u_pll_0/PLL_inst/CLKOUT1}] -master_clock mem400 -divide_by 4 [get_pins {u_ddr3/gw3_top/u_ddr_phy_top/fclkdiv/CLKOUT}]
create_clock -name eth_rxc -period 8.000 [get_ports {eth_rxc}]
create_generated_clock -name eth_clk125 -source [get_ports {Clk}] -master_clock clk50 -multiply_by 5 -divide_by 2 [get_pins {u_eth_pll/PLL_inst/CLKOUT0}]

set_clock_groups -asynchronous -group [get_clocks {clk50}] -group [get_clocks {lcd_clk}] -group [get_clocks {spi_clk}] -group [get_clocks {mem400}] -group [get_clocks {ddr_clk_x1}] -group [get_clocks {eth_clk125}] -group [get_clocks {eth_rxc}]

set_false_path -from [get_ports {Rst_n Key0 Key1 Gpio1[0] Gpio1[1] Gpio1[2] Gpio1[3] Gpio1[4] Gpio1[5] Gpio1[7]}]
# Gpio0[11] 是送给面板的像素时钟本身，不是数据；慢速状态/调试输出不套高速时序
set_false_path -to [get_ports {Gpio0[11] Led[0] Led[1] uart_tx Gpio1[6] Gpio1[8] Gpio1[9] Gpio1[11] Gpio1[13] Gpio1[15] Gpio1[17]}]

set_output_delay -clock lcd_clk -max 5.0 [get_ports {Gpio0[*] Gpio1[28]}]
set_output_delay -clock lcd_clk -min -2.0 [get_ports {Gpio0[*] Gpio1[28]}]
