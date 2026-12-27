// Optional 8-exposure recorder for OSH4 STILL. Same-clock memory interface,
// not a PHY. Contract matches ddr_port_v7's in-order AW -> W and AR -> R
// handshakes, with the full 256-bit data beat instead of half-beats.
// ARM must precede the first SOF. DMA never stalls the source. Any overflow,
// bad line, terminal failure or memory error latches fault until joint reset.
// Reserve 64 MiB at BANK*64 MiB before enabling. Default cannot issue writes.
module osh4_history_v20 #(
    parameter ENABLE=1'b0,
    parameter ALLOW_RAW_ONLY=1'b0,
    parameter [1:0] BANK=2'd1
)(
    input wire clk,rst,arm,cal_done,
    input wire s_valid,s_sof,s_eol,s_commit,s_abort,
    input wire [55:0] s_pixel,
    input wire [31:0] s_frame_id,s_calib_id,s_cfg_epoch,s_session_id,
    input wire [63:0] s_timestamp,
    input wire signed [31:0] s_dt_cyc,
    input wire [15:0] s_line_l,s_line_r,
    input wire s_swap,
    input wire [31:0] s_commit_ticks,
    output wire [27:0] axi_awaddr,axi_araddr,
    output wire axi_awvalid,axi_arvalid,
    input wire axi_awready,axi_wready,axi_arready,axi_rvalid,
    output reg [255:0] axi_wdata,
    output wire [31:0] axi_wstrb,
    input wire [255:0] axi_rdata,
    input wire m_ready,m_complete,m_failed,
    output wire m_valid,m_sof,m_eol,m_commit,
    output reg m_abort,
    output wire [55:0] m_pixel,
    output wire [31:0] m_frame_id,m_calib_id,m_cfg_epoch,m_session_id,
    output wire [63:0] m_timestamp,
    output wire signed [31:0] m_dt_cyc,
    output wire [15:0] m_line_l,m_line_r,
    output wire m_swap,
    output reg [31:0] m_commit_ticks,
    output wire busy,playing,
    output reg done,
    output reg [3:0] fault,captured,replayed,
    output reg [5:0] peak_writes
);
    localparam [2:0] IDLE=0,SOF=1,SAVE=2,DRAIN=3,LOAD=4,READ=5,FINAL=6,STOP=7;
    localparam [2:0] FREE=0,WA=1,WD=2,RA=3,RD=4;
    localparam [17:0] LAST=18'd230399;
    reg [2:0] state,bus,slot;
    reg [17:0] index;
    reg [10:0] x;
    reg [9:0] y;
    reg [31:0] prev_id,prev_cal,prev_epoch,prev_session;
    reg [63:0] prev_tick;
    reg prev_swap;
    reg [15:0] watchdog;
    reg owner_ok,fence_ok,fence;
    reg [167:0] pack;
    reg [31:0] crc,check_crc;
    reg [223:0] quad;
    reg holding;
    reg [256:0] headers[0:7],header;
    reg [31:0] ages[0:7];
    (* syn_ramstyle="block_ram" *) reg [255:0] fifo[0:31];
    reg [5:0] wp,rp;
    wire [5:0] depth=wp-rp;
    wire full=depth==32;
    assign busy=state!=IDLE && state!=STOP;
    assign playing=state==LOAD || state==READ || state==FINAL;
    wire recording=state==SOF || state==SAVE || state==DRAIN;
    wire first=state==SOF && s_valid && s_sof;
    wire take=first || (state==SAVE && s_valid);
    wire eol=x==1279;
    wire last=eol && y==719;
    wire [63:0] elapsed=s_timestamp-prev_tick;
    wire changed=s_frame_id!=prev_id+1'b1 || s_calib_id!=prev_cal ||
                 s_cfg_epoch!=prev_epoch || s_session_id!=prev_session ||
                 s_swap!=prev_swap || elapsed==0 || elapsed[63];
    wire [15:0] min_line=s_line_l<s_line_r ? s_line_l : s_line_r;
    wire [15:0] gap=s_line_l<s_line_r ? s_line_r-s_line_l : s_line_l-s_line_r;
    wire [31:0] abs_dt=s_dt_cyc[31] ? ~s_dt_cyc+1'b1 : s_dt_cyc;
    wire bad_header=(slot!=0 && changed) || (s_calib_id==0 && !ALLOW_RAW_ONLY) ||
                    s_session_id==0 || s_cfg_epoch==0 || min_line<16 ||
                    gap>4 || abs_dt>{16'd0,min_line};
    wire raw_only=first ? s_calib_id==0 : prev_cal==0;
    wire [55:0] incoming=raw_only ? {8'd0,16'hffff,16'd0,s_pixel[15:0]} : s_pixel;
    wire invalid_code=incoming[47:32]>=6144 && incoming[47:32]!=16'hffff;
    assign {m_frame_id,m_timestamp,m_calib_id,m_cfg_epoch,m_session_id,
            m_dt_cyc,m_line_l,m_line_r,m_swap}=header;
    assign m_pixel=quad[55:0];
    assign m_valid=state==READ && holding;
    assign m_sof=m_valid && index==0 && x==0;
    assign m_eol=m_valid && eol;
    assign m_commit=state==FINAL && m_complete && !m_failed && cal_done && !axi_rvalid;
    wire advance=m_valid && m_ready;
    wire push=take && x[1:0]==3;
    wire pop=(state==SAVE || state==DRAIN) && bus==FREE && wp!=rp;
    wire [31:0] next_crc;
    wire [31:0] seed=first ? ~(s_frame_id^s_session_id) :
                     (m_sof ? ~(m_frame_id^m_session_id) : crc);
    // Protect the order of every four pixels and bind it to the capture
    // identity. Never regenerate a clean OSH4 terminal from a bad memory beat.
    contest_crc_v9 guard(seed,playing ? m_pixel : incoming,next_crc);

    assign axi_awaddr={BANK,slot,index,5'b0};
    assign axi_araddr=axi_awaddr;
    assign axi_awvalid=bus==WA;
    assign axi_arvalid=bus==RA;
    assign axi_wstrb=32'hffffffff;
    wire returned=bus==RD && axi_rvalid;
    wire malformed=take && ((state==SAVE && s_sof) || s_eol!=eol || invalid_code);
    wire owner_bad=(s_abort && (state!=SOF || slot!=0)) ||
                   (s_commit && state==SAVE) ||
                   (state==DRAIN && (s_valid || (s_commit && (owner_ok || s_commit_ticks==0))));
    wire [3:0] error=
        (!cal_done && busy) ? 1 :
        (bus!=FREE && &watchdog) ? 2 :
        (first && bad_header) ? 3 :
        (malformed || (first && (s_commit || s_abort))) ? 4 :
        (push && full) ? 5 :
        (recording && owner_bad) ? 6 :
        (returned && fence && axi_rdata!=axi_wdata) ? 7 :
        (advance && x[1:0]==3 && ~next_crc!=check_crc) ? 8 :
        (playing && m_failed) ? 9 :
        (axi_rvalid && bus!=RD && busy) ? 10 : 0;

    // One outstanding native command. The last full-width write is
    // followed by a readback of the same address before sealing a slot.
    always @(posedge clk)begin
        if(push && !full)fifo[wp[4:0]]<={~next_crc,incoming,pack};
        if(pop)axi_wdata<=fifo[rp[4:0]];
        if(first)headers[slot]<={s_frame_id,s_timestamp,s_calib_id,s_cfg_epoch,
                                s_session_id,s_dt_cyc,s_line_l,s_line_r,s_swap};
        if(state==DRAIN && s_commit)ages[slot]<=s_commit_ticks;
        if(state==LOAD)begin header<=headers[slot];m_commit_ticks<=ages[slot];end
    end
    always @(posedge clk)begin
        if(rst)begin
            state<=IDLE;bus<=FREE;slot<=0;index<=0;x<=0;y<=0;wp<=0;rp<=0;
            watchdog<=0;owner_ok<=0;fence_ok<=0;fence<=0;holding<=0;
            done<=0;m_abort<=0;fault<=0;captured<=0;replayed<=0;peak_writes<=0;
        end else begin
            done<=0;m_abort<=0;
            if(depth>peak_writes)peak_writes<=depth;
            if(bus==FREE)watchdog<=0;
            else watchdog<=watchdog+1'b1;
            if(push && !full)wp<=wp+1'b1;
            if(pop)rp<=rp+1'b1;
            if(take || advance)begin
                crc<=next_crc;
                if(eol)begin x<=0;y<=last ? 10'd0 : y+1'b1;end
                else x<=x+1'b1;
            end
            if(take)pack<={incoming,pack[167:56]};
            case(bus)
                FREE:begin
                    if(pop)bus<=WA;
                    else if(state==READ && !holding)begin fence<=0;bus<=RA;end
                end
                WA:if(axi_awready)bus<=WD;
                WD:if(axi_wready)begin
                    if(index==LAST)begin fence<=1;bus<=RA;end
                    else begin index<=index+1'b1;bus<=FREE;end
                end
                RA:if(axi_arready)bus<=RD;
                RD:if(axi_rvalid)begin
                    bus<=FREE;
                    if(fence)fence_ok<=1;
                    else begin
                        check_crc<=axi_rdata[255:224];quad<=axi_rdata[223:0];holding<=1;
                    end
                end
                default:bus<=FREE;
            endcase
            case(state)
                IDLE:if(arm && ENABLE && cal_done)begin
                    state<=SOF;captured<=0;replayed<=0;slot<=0;index<=0;
                    x<=0;y<=0;wp<=0;rp<=0;peak_writes<=0;
                end
                SOF:if(first)begin
                    prev_id<=s_frame_id;prev_tick<=s_timestamp;prev_cal<=s_calib_id;
                    prev_epoch<=s_cfg_epoch;prev_session<=s_session_id;prev_swap<=s_swap;
                    state<=SAVE;owner_ok<=0;fence_ok<=0;
                end
                SAVE:if(take && last)state<=DRAIN;
                DRAIN:begin
                    if(s_commit)owner_ok<=1;
                    if(owner_ok && fence_ok)begin
                        captured<=captured+1'b1;index<=0;slot<=slot+1'b1;
                        state<=slot==7 ? LOAD : SOF;
                    end
                end
                LOAD:begin state<=READ;holding<=0;index<=0;end
                READ:if(advance)begin
                    quad<=quad>>56;
                    if(x[1:0]==3)begin
                        holding<=0;
                        if(index==LAST)state<=FINAL;
                        else index<=index+1'b1;
                    end
                end
                FINAL:if(m_commit)begin
                    replayed<=replayed+1'b1;slot<=slot+1'b1;
                    if(slot==7)begin done<=1;state<=IDLE;end
                    else state<=LOAD;
                end
                default:state<=STOP;
            endcase
            if(error!=0 && state!=STOP)begin
                state<=STOP;fault<=error;done<=0;m_abort<=playing;
            end
        end
    end
endmodule
