// REGISTERED=0 retains the direct V9 path with descriptor diagnostics.
// REGISTERED=1 uses the existing two-register input adapter. Keep the
// per-eye reset_v8, including its four source-clock release cycles.
module dvp_camera_v20 #(
    parameter W=640,H=480,AW=4,REGISTERED=1
)(
    input wire pclk,reset,vsync,href,
    input wire [7:0] din,
    output wire vs_toggle,overflow,
    input wire clk,rst,retire,
    input wire [9:0] rd,
    output wire available,
    output wire [31:0] sequence_id,
    output wire [9:0] row,
    output wire ending,bad,
    output wire [7:0] luma,
    output wire [31:0] detail
);
    wire [9:0] sampled;
    generate if(REGISTERED) begin: registered_input
        osh4_dvp_io_v20 pads(.pclk(pclk),.pins({vsync,href,din}),.aligned(sampled));
    end else begin: direct_input
        assign sampled={vsync,href,din};
    end endgenerate
    dvp_tagged_lines_v20 #(.W(W),.H(H),.AW(AW)) lines(
        .pclk(pclk),.reset(reset),.vsync(sampled[9]),.href(sampled[8]),.din(sampled[7:0]),
        .vs_toggle(vs_toggle),.overflow(overflow),.clk(clk),.rst(rst),.retire(retire),
        .rd(rd),.available(available),.sequence_id(sequence_id),.row(row),
        .ending(ending),.bad(bad),.luma(luma),.detail(detail));
endmodule
