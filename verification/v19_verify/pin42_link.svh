// Test template. The two marked fragments come straight from the sealed
// board and path (or its transformed in-memory copy). Short image geometry is
// applied by testbench defparam; the production default depth is 16 lines.
module PIN42_LINK #(parameter W=9,H=3)(
    input wire clk,rst,pc1,pc2, input wire [9:0] left,right,
    input wire ready
);
    wire vs1=left[9], h1=left[8], vs2=right[9], h2=right[8];
    wire [7:0] din1=left[7:0],din2=right[7:0];
    wire [1:0] overflow;
    wire cr1,cr2,tv1,tv2,lv,rv,le,re,lb,rb,lp,rp;
    wire [9:0] ly,ry,rd;
    wire [31:0] lf,rf,current_id;
    wire [7:0] a,b;
    // DVP_FRAGMENT
    defparam cam_a.W=W, cam_a.H=H, cam_b.W=W, cam_b.H=H;
    // As on the board, HREF goes directly to the independent 27 MHz CDC.
    wire cam1_href=h1,cam2_href=h2,c1_vs_tog=tv1,c2_vs_tog=tv2,rst_n=!rst;
    wire [63:0] mono_time,pair_tL,pair_tR;
    wire line_valid,pair_valid;
    wire [31:0] pair_id,c1_fcnt,c2_fcnt,pair_fcnt,stale_drops,line_left,line_right;
    wire signed [31:0] pair_dt_cyc;
    wire signed [15:0] pair_dline;
    // TIMESTAMP_FRAGMENT
    reg [1:0] pair_pipe;
    always @(posedge clk)
        if (rst) pair_pipe<=0;
        else pair_pipe<={pair_pipe[0],pair_valid};
    wire ticket_ok,ticket_v,ticket_hold;
    wire [31:0] tlseq,trseq,tid,h_left,h_right;
    wire [63:0] tstamp;
    wire signed [15:0] tphase;
    wire signed [31:0] tskew;
    wire launch,fire,sof,eol,commit,cancel,active;
    wire [31:0] ok,lost;
    wire [7:0] faults;
    // Isolate arrival, parity and terminal validation. No claim of AEC, servo,
    // geometry, clock qualification, real stereo work or MAC participation.
    wire drained=fire && eol && ly==H-1;
    pair_boundary_v9 boundary(
        clk,rst,1'b1,pair_pipe[1],active,1'b1,
        c1_fcnt,c2_fcnt,pair_id,pair_tL,pair_dline,pair_dt_cyc,line_left,line_right,
        ticket_ok,ticket_v,tlseq,trseq,tid,tstamp,tphase,tskew,h_left,h_right,ticket_hold);
    line_pair_v9 #(.W(W),.H(H)) rows(
        clk,rst,ticket_ok,ticket_v,tlseq,trseq,tid,tphase,
        lv,rv,lf,rf,ly,ry,le,re,lb,rb,lp,rp,rd,
        1'b1,ready,drained,1'b0,launch,fire,sof,eol,commit,cancel,
        current_id,ok,lost,active,faults);
endmodule
