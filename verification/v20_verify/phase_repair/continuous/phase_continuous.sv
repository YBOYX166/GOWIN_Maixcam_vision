// No DVP shortcuts. Only the sensor-management transactions are stubbed.
// Leave the actual power delay, two format monitors, watchdog and servo intact.
module hd_init_v20 #(
    parameter MODE=0, FRAME_SYNC=1, CLK_FREQ=0, POR_CYCLES=0, RST_CYCLES=0, AE_CYCLES=0
)(
    input wire clk,rst,vsync1,vsync2,vts_valid,vts_eye,
    input wire [15:0] vts_value,
    inout wire [2:0] i2c_scl,i2c_sda,
    output wire cam1_ok,cam2_ok,ae_locked,init_done,flip_verified,startup_fault,
    output wire vts_ready,vts_failed,output reg vts_done,
    output wire [15:0] first_bad_addr,output wire [3:0] err_flags
);
    assign {cam1_ok,cam2_ok,ae_locked,init_done,flip_verified}={5{!rst}};
    assign {startup_fault,vts_failed,first_bad_addr,err_flags}=0;
    assign vts_ready=!rst;
    always @(posedge clk)vts_done<=!rst && vts_valid;
endmodule

module phase_lane #(parameter FAST=0)(
    input wire clk,core,pa,pb,rst,va,vb,ha,hb,
    input wire [7:0] a,b,
    output wire init_ok,
    output wire [7:0] flags, output wire [15:0] pixels,
    output wire [31:0] fid,issued,broken,refused,lines,
    output wire signed [31:0] dt,output wire [63:0] tick
);
    tri [2:1] scl,sda;
    wire phase_ok;
    wire [31:0] status;
    hd_sensor_v20 #(.MODE(2),.RECOVER_SHORT(FAST)) sensors(
        .clk(clk),.rst(rst),.pclk_a(pa),.pclk_b(pb),.vs_a(va),.vs_b(vb),
        .href_a(ha),.href_b(hb),.i2c_scl(scl),.i2c_sda(sda),
        .init_ok(init_ok),.phase_ok(phase_ok),.status(status));
    // As in osh4_pipeline_v20, assuming a sealed grid, healthy link and
    // active streaming session. No backpressure from a depth core.
    reg [2:0] gate;
    always @(posedge core)
        if(rst)gate<=0;else gate<={gate[1:0],phase_ok};
    wire valid,sof,eol,finish,cancel,pair;
    wire [1:0] overflow;
    wire [31:0] unpaired;
    hd_ingress_v20 #(.FMT(1),.AW(3)) eyes(
        .clk(core),.rst(rst),.enable(gate[2]),.session_id(32'd1),
        .pclk_a(pa),.vs_a(va),.href_a(ha),.a(a),
        .pclk_b(pb),.vs_b(vb),.href_b(hb),.b(b),
        .s_ready(1'b1),.core_abort(1'b0),.s_valid(valid),.s_sof(sof),.s_eol(eol),
        .s_end(finish),.s_cancel(cancel),.s_raw_l(pixels[7:0]),.s_raw_r(pixels[15:8]),
        .s_frame_id(fid),.s_timestamp(tick),.s_dt_cyc(dt),
        .s_line_l(lines[15:0]),.s_line_r(lines[31:16]),.pair_event(pair),
        .issued(issued),.broken(broken),.refused(refused),
        .unpaired(unpaired),.overflow(overflow));
    wire unexpected=|overflow || |unpaired || |status[7:6] || |status[15:12];
    assign flags={unexpected,pair,gate[2],cancel,finish,eol,sof,valid};
endmodule

module phase_continuous(
    input wire clk,core,pa,pb,rst,va,vb,ha,hb,input wire [7:0] a,b,
    output wire initialized,
    output wire [7:0] flags0,flags1,output wire [15:0] pixels0,pixels1,
    output wire [31:0] fid0,fid1,issued0,issued1,broken0,broken1,
    output wire [31:0] refused0,refused1,lines0,lines1,dt0,dt1,
    output wire [63:0] tick0,tick1
);
    wire init0,init1;
    assign initialized=init0 && init1;
    phase_lane #(.FAST(0)) strict(
        .init_ok(init0),.flags(flags0),.pixels(pixels0),.fid(fid0),.lines(lines0),
        .issued(issued0),.broken(broken0),.refused(refused0),.dt(dt0),.tick(tick0),.*);
    phase_lane #(.FAST(1)) trial(
        .init_ok(init1),.flags(flags1),.pixels(pixels1),.fid(fid1),.lines(lines1),
        .issued(issued1),.broken(broken1),.refused(refused1),.dt(dt1),.tick(tick1),.*);
endmodule
