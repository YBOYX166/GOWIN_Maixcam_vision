// Two independent DVP clocks into the 54 MHz HD depth core. Only each
// camera's complete lines cross via dual-port RAM. Consecutive exposures
// never share an SOF, even when the previous EOF arrives on the next VSYNC.
module hd_ingress_v20 #(
    parameter integer FMT=0, AW=3, SWAP=0, LIMIT=2400000
)(
    input wire clk,rst,enable,input wire [31:0] session_id,
    input wire pclk_a,vs_a,href_a,input wire [7:0] a,
    input wire pclk_b,vs_b,href_b,input wire [7:0] b,
    input wire s_ready,core_abort,
    output wire s_valid,s_sof,s_eol,s_end,s_cancel,
    output wire [7:0] s_raw_l,s_raw_r,
    output reg [31:0] s_frame_id,s_session_id,output reg [63:0] s_timestamp,
    output reg signed [31:0] s_dt_cyc,output reg [15:0] s_line_l,s_line_r,
    output wire s_swap,output wire [63:0] now_27,
    output wire [1:0] overflow,output wire [31:0] unpaired,
    output reg [31:0] refused,broken,issued,output reg [7:0] faults,
    output wire pair_event,output wire [31:0] line_a_54,line_b_54,
    output wire signed [31:0] skew_54
);
    localparam W=1280,H=720;
    wire va,vb,ta,tb,ea,eb,ba,bb,pop_a,pop_b;
    wire [31:0] fa,fb,acount,bcount,pair_id;
    wire [10:0] address;
    wire [9:0] ya,yb;
    wire [7:0] la,lb;
    wire [63:0] now54,sa,sb;
    wire line_mode;
    hd_dvp_rows_v20 #(.FMT(FMT),.AW(AW)) first(
        pclk_a,rst,vs_a,href_a,a,ta,overflow[0],
        clk,rst,pop_a,address,va,fa,ya,ea,ba,la);
    hd_dvp_rows_v20 #(.FMT(FMT),.AW(AW)) second(
        pclk_b,rst,vs_b,href_b,b,tb,overflow[1],
        clk,rst,pop_b,address,vb,fb,yb,eb,bb,lb);
    pair_timestamp_v6 #(.MEASURE_HREF(1),.LINE_CYCLES(1728),.MAX_SKEW_CYC(324000)) stamp(
        .clk(clk),.rst_n(!rst),.cam1_vs_tog_async(ta),.cam2_vs_tog_async(tb),
        .href_left_async(href_a),.href_right_async(href_b),
        .mono_time(now54),.pair_valid(pair_event),.pair_id(pair_id),
        .pair_t_left(sa),.pair_t_right(sb),.pair_dt_cyc(skew_54),
        .stat_cam1_frames(acount),.stat_cam2_frames(bcount),
        .line_left(line_a_54),.line_right(line_b_54),.line_valid(line_mode),
        .stat_stale_drops(unpaired));
    assign now_27=now54>>1;
    assign s_swap=SWAP!=0;
    assign {s_raw_r,s_raw_l}=s_swap ? {la,lb} : {lb,la};
    wire [15:0] period_a=line_a_54[16:1]+line_a_54[0],period_b=line_b_54[16:1]+line_b_54[0];
    wire [15:0] shortest=(period_a<period_b) ? period_a : period_b;
    wire [15:0] longest=(period_a<period_b) ? period_b : period_a;
    wire [31:0] delta=sa[32:1]-sb[32:1];
    wire [31:0] mag=delta[31] ? -delta : delta;
    wire permit=enable && session_id!=0 && line_mode && shortest>=16 &&
                longest-shortest<=4 && mag<=shortest;

    // One pending descriptor covers the VSYNC/terminal crossing. The
    // timestamp, sequence numbers and measured periods are inseparable.
    reg active,pending,sent;
    reg [31:0] pa,pb,pid,psid,pdt,seq_a,seq_b,age;
    reg [63:0] pts;
    reg [15:0] pla,plb;
    reg [10:0] x;
    reg [9:0] y;
    reg skip;
    reg [31:0] skip_a,skip_b;
    wire launch=pending && !active;
    wire [31:0] lag_a=(active ? seq_a : pending ? pa : acount)-fa;
    wire [31:0] lag_b=(active ? seq_b : pending ? pb : bcount)-fb;
    wire older_a=lag_a!=0 && !lag_a[31];
    wire older_b=lag_b!=0 && !lag_b[31];
    wire at_start=!sent && x==0 && y==0;
    wire both=va && vb && !(at_start && (older_a || older_b));
    wire malformed=both && (fa!=seq_a || fb!=seq_b || ba || bb ||
            (sent ? (!ea || !eb || ya!=H || yb!=H) : (ea || eb || ya!=y || yb!=y)));
    wire timeout=age>=LIMIT;
    wire rejected=active && (!enable || session_id!=s_session_id ||
                             timeout || malformed || (core_abort && !at_start));
    assign s_cancel=rejected && !at_start && !core_abort;
    assign s_end=active && sent && both && !rejected;
    assign s_valid=active && !sent && both && !rejected;
    assign s_sof=s_valid && at_start;
    assign s_eol=s_valid && x==W-1;
    wire fire=s_valid && s_ready;
    wire release_line=(fire && s_eol) || s_end;
    assign address=fire ? (s_eol ? 11'd0 : x+1'b1) : x;
    assign pop_a=release_line || (va && ((older_a && (!active || at_start)) ||
                             (!active && (!enable || (skip && fa==skip_a)))));
    assign pop_b=release_line || (vb && ((older_b && (!active || at_start)) ||
                             (!active && (!enable || (skip && fb==skip_b)))));

    always @(posedge clk)begin
        if(rst)begin
            pending<=0;active<=0;sent<=0;age<=0;
            pa<=0;pb<=0;pid<=0;psid<=0;pdt<=0;pts<=0;pla<=0;plb<=0;
            skip<=0;skip_a<=0;skip_b<=0;seq_a<=0;seq_b<=0;x<=0;y<=0;
            s_frame_id<=0;s_session_id<=0;s_timestamp<=0;s_dt_cyc<=0;
            s_line_l<=0;s_line_r<=0;
            issued<=0;broken<=0;refused<=0;faults<=0;
        end else begin
            if(launch)begin
                active<=1;pending<=0;age<=0;sent<=0;x<=0;y<=0;
                seq_a<=pa;seq_b<=pb;
                s_frame_id<=pid;s_session_id<=psid;s_timestamp<=pts;
                s_dt_cyc<=pdt;s_line_l<=pla;s_line_r<=plb;
            end
            if(pair_event)begin
                if(!permit || (pending && !launch))begin
                    refused<=refused+1'b1;
                    skip<=1;skip_a<=acount;skip_b<=bcount;
                end else begin
                    pending<=1;pa<=acount;pb<=bcount;pid<=pair_id;psid<=session_id;
                    pts<=s_swap ? (sb>>1) : (sa>>1);
                    pdt<=s_swap ? -delta : delta;
                    pla<=s_swap ? period_b : period_a;
                    plb<=s_swap ? period_a : period_b;
                end
            end
            if(active)begin
                age<=age+1'b1;
                if(rejected || s_end)begin
                    active<=0;sent<=0;x<=0;y<=0;
                    if(rejected)begin
                        broken<=broken+1'b1;
                        skip<=1;skip_a<=seq_a;skip_b<=seq_b;
                        faults<=faults | {3'b0,timeout,malformed,core_abort,
                                         session_id!=s_session_id,!enable};
                    end else issued<=issued+1'b1;
                end else if(fire)begin
                    if(s_eol)begin
                        x<=0;
                        if(y==H-1)sent<=1;else y<=y+1'b1;
                    end else x<=x+1'b1;
                end
            end
            if(launch && skip && pa!=skip_a && pb!=skip_b && !pair_event)skip<=0;
        end
    end
endmodule
