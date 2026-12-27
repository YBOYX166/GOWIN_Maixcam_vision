// Simulation fixture only. All three receivers share the same two
// post-capture buses. No SCCB device or external IO timing is modeled.
module pad_pair(
    input wire clk,rst,pa,pb,
    input wire [9:0] a,b,
    output wire [1:0] sync_event,format_good,overflow,
    output wire valid,sof,eol,commit,cancel,
    output wire [7:0] left,right,faults,
    output wire [31:0] frame,issued,broken,refused,unpaired,
    output wire [63:0] stamp,
    output wire signed [31:0] dt,
    output wire [15:0] period_a,period_b
);
    wire [9:0] x,y;
    osh4_dvp_io_v20 aa(pa,a,x);
    osh4_dvp_io_v20 bb(pb,b,y);
    hd_sensor_format_v20 first(pa,rst,x[9],x[8],sync_event[0],format_good[0]);
    hd_sensor_format_v20 second(pb,rst,y[9],y[8],sync_event[1],format_good[1]);
    hd_ingress_v20 #(.FMT(1),.AW(3),.SWAP(0)) ingress(
        .clk(clk),.rst(rst),.enable(1'b1),.session_id(32'hda123456),
        .pclk_a(pa),.vs_a(x[9]),.href_a(x[8]),.a(x[7:0]),
        .pclk_b(pb),.vs_b(y[9]),.href_b(y[8]),.b(y[7:0]),
        .s_ready(1'b1),.core_abort(1'b0),
        .s_valid(valid),.s_sof(sof),.s_eol(eol),.s_end(commit),.s_cancel(cancel),
        .s_raw_l(left),.s_raw_r(right),.s_frame_id(frame),.s_timestamp(stamp),
        .s_dt_cyc(dt),.s_line_l(period_a),.s_line_r(period_b),.overflow(overflow),
        .unpaired(unpaired),.refused(refused),.broken(broken),.issued(issued),.faults(faults),
        .s_swap(),.s_session_id(),.now_27(),.pair_event(),.line_a_54(),.line_b_54(),.skew_54()
    );
endmodule
