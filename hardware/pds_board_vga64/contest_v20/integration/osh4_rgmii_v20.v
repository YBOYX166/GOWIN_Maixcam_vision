// A single TX clock drives all six DDR cells. The 8211F adds the delay
// only after phy_v8 has read back TXCR.ctl; do not shift TXC here.
module osh4_rgmii_v20(
    input wire tx,trst,en,input wire [7:0] octet,
    output wire txc,txctl,output wire [3:0] txd
);
    reg launch;
    reg [7:0] data;
    always @(posedge tx)begin
        launch<=en && !trst;
        data<=en && !trst ? octet : 8'd0;
    end
    GTP_ODDR_E1 clock_cell(.CLK(tx),.D0(1'b1),.D1(1'b0),.CE(1'b1),.RS(1'b0),.Q(txc));
    GTP_ODDR_E1 valid_cell(.CLK(tx),.D0(launch),.D1(launch),.CE(1'b1),.RS(1'b0),.Q(txctl));
    genvar i;
    generate for(i=0;i<4;i=i+1)begin:lanes
        GTP_ODDR_E1 data_cell(.CLK(tx),.D0(data[i]),.D1(data[i+4]),.CE(1'b1),.RS(1'b0),.Q(txd[i]));
    end endgenerate
endmodule
