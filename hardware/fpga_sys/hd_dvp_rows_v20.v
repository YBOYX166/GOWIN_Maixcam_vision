// Per-eye, dual-clock 1280x720 DVP line store. Each descriptor references
// exactly one private line slot until the 54 MHz reader retires it.
// FMT=0 luma-only byte stream, 1 RGB565 high byte first, 2 YUYV.
// FMT=0 requires actual sensor/bridge luma, never raw Bayer.
module hd_dvp_rows_v20 #(
    parameter integer FMT=0, AW=3
)(
    input wire pclk,arst,vsync,href,input wire [7:0] data,
    output reg vs_toggle,overflow,
    input wire clk,rst,pop,input wire [10:0] column,
    output wire valid,output wire [31:0] frame_id,output wire [9:0] row,
    output wire terminal,bad,output reg [7:0] luma
);
    localparam W=1280,H=720;
    localparam ROWS=1<<AW;
    (* ASYNC_REG="TRUE" *) reg [2:0] release_clock;
    always @(posedge pclk or posedge arst)
        if(arst)release_clock<=3'b111;
        else release_clock<={release_clock[1:0],1'b0};
    wire reset=release_clock[2];
    (* syn_ramstyle="block_ram" *) reg [7:0] pixels[0:ROWS*2048-1];
    (* syn_ramstyle="block_ram" *) reg [43:0] labels[0:ROWS-1];
    reg [AW:0] wp,rp,wg,rg;
    (* ASYNC_REG="TRUE" *) reg [AW:0] rs1,rs2,ws1,ws2;
    wire full=wg=={~rs2[AW:AW-1],rs2[AW-2:0]};
    wire empty=ws2==rg;
    wire [AW:0] wn=wp+1'b1,rn=rp+1'b1;
    wire [AW-1:0] dst=wp[AW-1:0],src=rp[AW-1:0];
    reg [31:0] sequence_id;
    reg [10:0] x;
    reg [9:0] y;
    reg [7:0] hi;
    reg fv,hv,half,seen,poison,notified;
    wire [7:0] red={hi[7:3],hi[7:5]},green={hi[2:0],data[7:5],hi[2:1]};
    wire [7:0] blue={data[4:0],data[4:2]};
    wire [9:0] light={2'b0,red}+{1'b0,green,1'b0}+{2'b0,blue};
    wire [7:0] sample=(FMT==0) ? data : (FMT==1) ? light[9:2] : hi;
    wire take=(FMT==0) || half;
    wire vs=vsync && !fv;
    wire eol=hv && !href && !vsync && seen;
    wire last=vs && seen;
    wire valid_row=!poison && !half && x==W && y<H;
    // Publish one poison marker on a short/long line or FIFO overflow.
    // If there is no room even at VSYNC, the missing frame ID is detected
    // downstream. No stale line is ever marked as part of the next frame.
    wire reject=seen && !vs && (poison || (eol && !valid_row));
    wire push=!reset && !full && !notified && (last || eol || reject);
    always @(posedge pclk) begin
        if(!reset && seen && !poison && !full && !vsync && href && take && x<W && y<H)
            pixels[{dst,x}]<=sample;
        if(push)labels[dst]<={sequence_id,y,last || reject,
                               reject || (last && (poison || y!=H || hv || href || half))};
    end

    always @(posedge pclk)begin
        if(reset)begin
            wp<=0;wg<=0;rs1<=0;rs2<=0;sequence_id<=0;
            fv<=0;hv<=0;x<=0;y<=0;hi<=0;half<=0;
            seen<=0;poison<=0;notified<=0;vs_toggle<=0;overflow<=0;
        end else begin
            fv<=vsync;hv<=href;rs1<=rg;rs2<=rs1;
            if(push)begin wp<=wn;wg<=wn^(wn>>1);if(reject)notified<=1;end
            if(vs)begin
                sequence_id<=sequence_id+1'b1;vs_toggle<=~vs_toggle;
                if(seen && full)overflow<=1;
                seen<=1;poison<=href;half<=0;x<=0;y<=0;notified<=0;
            end else if(seen)begin
                if(vsync)begin
                    if(href)poison<=1;
                end else if(href)begin
                    if(full)begin poison<=1;overflow<=1;end
                    if(x>=W || y>=H || (FMT<0 || FMT>2))poison<=1;
                    if(!half)hi<=data;
                    if(take && x<=W)x<=x+1'b1;
                    if(FMT!=0)half<=!half;
                end else if(hv)begin
                    if(!valid_row || full)poison<=1;
                    if(full)overflow<=1;
                    if(y<=H)y<=y+1'b1;
                    x<=0;half<=0;
                end
            end
        end
    end
    reg [43:0] tag;
    reg primed;
    always @(posedge clk)begin
        luma<=pixels[{src,column}];
        tag<=labels[src];
    end
    assign {frame_id,row,terminal,bad}=tag;
    assign valid=!empty && primed;
    always @(posedge clk)begin
        if(rst)begin rp<=0;rg<=0;ws1<=0;ws2<=0;primed<=0;end
        else begin
            ws1<=wg;ws2<=ws1;
            primed<=!empty && !pop;
            if(pop && valid)begin rp<=rn;rg<=rn^(rn>>1);end
        end
    end
endmodule
