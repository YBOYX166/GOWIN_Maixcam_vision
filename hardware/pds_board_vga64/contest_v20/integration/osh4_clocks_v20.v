// 27 MHz -> 1080 MHz VCO -> 40/54 MHz. Independent 125 MHz MAC from
// the established 40 MHz reference chain. DDR has its own differential
// 125 MHz source, DDR3 core_clk and asynchronous history bridge.
module osh4_clocks_v20(
    input wire clk,output wire core,tx,locked
);
    wire ref40,base_ok,net_ok;
    assign locked=base_ok && net_ok;
    GTP_GPLL #(
        .CLKIN_FREQ(27.0),.STATIC_RATIOI(1),.STATIC_RATIOM(2),
        .STATIC_RATIOF(20.0),.STATIC_DUTYF(20),
        .STATIC_RATIO0(27.0),.STATIC_DUTY0(27),
        .STATIC_RATIO1(20),.STATIC_DUTY1(20)
    ) base_pll(
        .CLKIN1(clk),.CLKOUT0(ref40),.CLKOUT1(core),.LOCK(base_ok),
        .RST(1'b0),.CLKIN_SEL(1'b0),.CLKIN2(1'b0),.CLKFB(1'b0),
        .PLL_PWD(1'b0),.CLKOUT0_SYN(1'b0),.CLKOUT1_SYN(1'b0),
        .DPS_CLK(1'b0),.DPS_EN(1'b0),.DPS_DIR(1'b0),.APB_CLK(1'b0),
        .APB_RST_N(1'b0),.APB_ADDR(5'b0),.APB_SEL(1'b0),
        .APB_EN(1'b0),.APB_WRITE(1'b0),.APB_WDATA(16'b0));
    GTP_GPLL #(
        .CLKIN_FREQ(40.0),.STATIC_RATIOI(1),.STATIC_RATIOM(1),
        .STATIC_RATIOF(25.0),.STATIC_DUTYF(25),.STATIC_RATIO0(8.0),.STATIC_DUTY0(8)
    ) eth_pll(
        .CLKIN1(ref40),.CLKOUT0(tx),.LOCK(net_ok),
        .RST(!base_ok),.CLKIN_SEL(1'b0),.CLKIN2(1'b0),.CLKFB(1'b0),
        .PLL_PWD(1'b0),.CLKOUT0_SYN(1'b0),.DPS_CLK(1'b0),.DPS_EN(1'b0),
        .DPS_DIR(1'b0),.APB_CLK(1'b0),.APB_RST_N(1'b0),.APB_ADDR(5'b0),
        .APB_SEL(1'b0),.APB_EN(1'b0),.APB_WRITE(1'b0),.APB_WDATA(16'b0));
endmodule
