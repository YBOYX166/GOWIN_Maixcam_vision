// Pin wrapper. Model the pull-ups and a sensor that can only pull SDA low.
module tb_hd_sensor_pins_v20 #(parameter integer MODE=2)(
    input wire clk,rst,pclk_a,pclk_b,vs_a,vs_b,href_a,href_b,
    input wire [1:0] pull_down,output wire [1:0] scl,sda,
    output wire cam1_reset,cam2_reset,init_ok,phase_ok,output wire [31:0] status
);
    tri1 [2:1] io_clk,io_data;
    assign io_data[1]=pull_down[0] ? 1'b0:1'bz;
    assign io_data[2]=pull_down[1] ? 1'b0:1'bz;
    assign scl=io_clk;
    assign sda=io_data;
    hd_sensor_v20 #(.MODE(MODE)) dut(
        .clk(clk),.rst(rst),.pclk_a(pclk_a),.pclk_b(pclk_b),
        .vs_a(vs_a),.vs_b(vs_b),.href_a(href_a),.href_b(href_b),
        .i2c_scl(io_clk),.i2c_sda(io_data),.cam1_reset(cam1_reset),
        .cam2_reset(cam2_reset),.init_ok(init_ok),.phase_ok(phase_ok),.status(status));
endmodule
