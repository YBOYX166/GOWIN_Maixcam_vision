// One ingress owner. Metric mode sends LIVE immediately and records a
// separate history on command. RAW_ONLY has no LIVE or depth-carrier path.
// A memory fault disables ONLY the recorder. A terminal frame is published
// by the existing OSH4 queues only after its owner commits successfully.
module osh4_transport_v20 #(
    parameter RAW_ONLY=1'b1, ENABLE_HISTORY=1'b0,
    parameter [47:0] SRC_MAC=0, DST_MAC=0,
    parameter [31:0] SRC_IP=0, DST_IP=0,
    parameter [15:0] PORT=16'd52010
)(
    input wire clk,rst,tx,trst,dclk,drst,ddr_init_done,link,
    input wire arm,
    output wire available,
    output reg busy,done,
    input wire m_valid,m_sof,m_eol,m_commit,m_abort,
    output wire m_ready,
    input wire [55:0] m_pixel, // conf, q6, rect_r, rect_l, raw_r, raw_l
    input wire [31:0] m_frame_id,m_calib_id,m_cfg_epoch,m_session_id,m_commit_ticks,
    input wire [63:0] m_timestamp,
    input wire signed [31:0] m_dt_cyc,
    input wire [15:0] m_line_l,m_line_r,
    input wire m_swap,
    output wire tx_en,output wire [7:0] octet,
    output wire [31:0] live_commits,live_rejects,
    output wire [31:0] live_packets,hist_packets,
    output wire [4:0] live_peak,
    output wire [2:0] hist_peak,
    output wire [5:0] peak_writes,
    output wire [3:0] peak_blocks,
    output wire [31:0] write_blocks,read_blocks,
    output wire [3:0] captured,replayed,history_fault,
    output wire [11:0] ddr_errors,
    output reg [7:0] fault,
    output wire [27:0] axi_awaddr,axi_araddr,
    output wire [3:0] axi_awlen,axi_awuser_id,axi_arlen,axi_aruser_id,
    output wire axi_awvalid,axi_arvalid,
    output wire [255:0] axi_wdata,
    output wire [31:0] axi_wstrb,
    input wire axi_awready,axi_wready,axi_arready,axi_rvalid,
    input wire [3:0] axi_wusero_id,axi_rid,
    input wire axi_wusero_last,axi_rlast,
    input wire [255:0] axi_rdata
);
    wire [27:0] wa,ra;
    wire wav,rav,war,wr,rar,rv;
    wire [31:0] strb;
    wire [255:0] wd,rd;
    wire ddr_ready;
    osh4_ddr_bridge_v20 #(.ENABLE(ENABLE_HISTORY)) bridge(
        .clk(clk),.rst(rst),.dclk(dclk),.drst(drst),.ddr_init_done(ddr_init_done),
        .s_awaddr(wa),.s_araddr(ra),.s_awvalid(wav),.s_arvalid(rav),
        .s_wdata(wd),.s_rdata(rd),.s_wstrb(strb),.s_awready(war),
        .s_wready(wr),.s_arready(rar),.s_rvalid(rv),
        .ready(ddr_ready),.errors(ddr_errors),.peak_blocks(peak_blocks),
        .write_blocks(write_blocks),.read_blocks(read_blocks),
        .axi_awaddr(axi_awaddr),.axi_araddr(axi_araddr),
        .axi_awlen(axi_awlen),.axi_arlen(axi_arlen),
        .axi_awuser_id(axi_awuser_id),.axi_aruser_id(axi_aruser_id),
        .axi_awvalid(axi_awvalid),.axi_arvalid(axi_arvalid),
        .axi_awready(axi_awready),.axi_arready(axi_arready),
        .axi_wdata(axi_wdata),.axi_wstrb(axi_wstrb),.axi_wready(axi_wready),
        .axi_wusero_id(axi_wusero_id),.axi_wusero_last(axi_wusero_last),
        .axi_rdata(axi_rdata),.axi_rvalid(axi_rvalid),.axi_rid(axi_rid),.axi_rlast(axi_rlast));

    // Re-arm only after the previous batch has fully drained its last MAC.
    // A poisoned history requires joint reset. Never replay an old session.
    reg [4:0] prep;
    reg [29:0] timer;
    reg dma_done;
    wire h_done,h_ready,h_complete,h_failed,h_swap,h_abort;
    wire h_valid,h_sof,h_eol,h_commit;
    wire [55:0] h_pixel;
    wire [31:0] h_id,h_session,h_epoch,h_cal,h_age;
    wire signed [31:0] h_dt;
    wire [15:0] h_left,h_right;
    wire [63:0] h_stamp;
    wire [31:0] discards,rejects;
    wire l_pause,h_pause,h_en;
    wire [7:0] h_byte;
    wire mux_fault;
    reg clear_hist;
    wire hist_rst=rst || clear_hist;
    (* ASYNC_REG="TRUE" *) reg [3:0] hold;
    wire clear_tx=trst || hist_rst;
    // Synchronize reset release; clamp the per-arm counters as well.
    always @(posedge tx or posedge clear_tx)
        if(clear_tx)hold<=15;else hold<={hold[2:0],1'b0};
    wire hist_trst=hold[3];
    reg sent;
    reg [1:0] tx_error;
    (* ASYNC_REG="TRUE" *) reg [2:0] status1,status2,ls;
    always @(posedge tx)begin
        if(hist_trst)begin sent<=0;tx_error<=0;end
        else begin
            sent<=hist_packets==40320;
            tx_error<={mux_fault,discards!=0};
        end
    end
    always @(posedge clk)begin
        if(rst)begin status1<=0;status2<=0;ls<=0;end
        else begin
            status1<={sent,tx_error};
            status2<=status1;
            ls<={ls[1:0],link};
        end
    end
    assign available=ENABLE_HISTORY && !busy && fault==0 && ddr_ready &&
                     history_fault==0 && ls[2] && !status2[1];
    wire launch=arm && available;
    always @(posedge clk)begin
        if(rst)begin
            prep<=0;clear_hist<=1;timer<=0;busy<=0;done<=0;dma_done<=0;fault<=0;
        end else begin
            if(prep!=0)prep<=prep-1'b1;
            if(prep==12)clear_hist<=0;
            if(launch)begin
                prep<=24;clear_hist<=1;timer<=0;busy<=1;done<=0;dma_done<=0;
            end
            if(busy)begin
                timer<=timer+1'b1;
                if(h_done)dma_done<=1;
                if(!ls[2])fault[0]<=1;
                if(!ddr_ready)fault[1]<=1;
                if(prep==0 && history_fault!=0)fault[2]<=1;
                if(prep==0 && status2[0])fault[3]<=1;
                if(prep==0 && status2[1])fault[4]<=1;
                if(prep==0 && rejects!=0)fault[5]<=1;
                if(timer==30'd864000000)fault[6]<=1;
                if(prep==0 && m_valid && m_sof && captured<8 &&
                    ((m_calib_id==0)!=RAW_ONLY))fault[7]<=1;
                if(prep==0 && dma_done && status2[2] && fault==0)begin
                    done<=1;busy<=0;
                end
            end
            if(fault!=0)begin busy<=0;done<=0;end
        end
    end

    osh4_history_v20 #(.ENABLE(ENABLE_HISTORY),.ALLOW_RAW_ONLY(RAW_ONLY)) store(
        .clk(clk),.rst(hist_rst),.arm(prep==1),.cal_done(ddr_ready && fault==0),
        .s_valid(m_valid),.s_sof(m_sof),.s_eol(m_eol),.s_commit(m_commit),
        .s_abort(m_abort),.s_pixel(m_pixel),.s_commit_ticks(m_commit_ticks),
        .s_frame_id(m_frame_id),.s_timestamp(m_timestamp),.s_calib_id(m_calib_id),
        .s_cfg_epoch(m_cfg_epoch),.s_session_id(m_session_id),.s_dt_cyc(m_dt_cyc),
        .s_line_l(m_line_l),.s_line_r(m_line_r),.s_swap(m_swap),
        .axi_awaddr(wa),.axi_araddr(ra),.axi_awvalid(wav),.axi_arvalid(rav),
        .axi_wdata(wd),.axi_rdata(rd),.axi_wstrb(strb),.axi_awready(war),
        .axi_wready(wr),.axi_arready(rar),.axi_rvalid(rv),
        .m_ready(h_ready),.m_complete(h_complete),.m_failed(h_failed),
        .m_valid(h_valid),.m_sof(h_sof),.m_eol(h_eol),.m_commit(h_commit),
        .m_abort(h_abort),.m_pixel(h_pixel),.m_frame_id(h_id),.m_timestamp(h_stamp),
        .m_calib_id(h_cal),.m_cfg_epoch(h_epoch),.m_session_id(h_session),
        .m_dt_cyc(h_dt),.m_line_l(h_left),.m_line_r(h_right),.m_swap(h_swap),
        .m_commit_ticks(h_age),.busy(),.playing(),.done(h_done),.fault(history_fault),
        .captured(captured),.replayed(replayed),.peak_writes(peak_writes));

    osh4_stream_v20 #(.AW(2),.ALLOW_RAW_ONLY(RAW_ONLY),
        .SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),.SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(PORT)) history(
        .clk(clk),.rst(hist_rst),.m_valid(h_valid),.m_sof(h_sof),.m_eol(h_eol),
        .m_still(1'b1),.m_ready(h_ready),.m_raw_l(h_pixel[7:0]),.m_raw_r(h_pixel[15:8]),
        .m_rect_l(h_pixel[23:16]),.m_rect_r(h_pixel[31:24]),.m_q6(h_pixel[47:32]),
        .m_conf(h_pixel[55:48]),.m_refined(h_pixel[55]),.m_frame_id(h_id),
        .m_timestamp(h_stamp),.m_calib_id(h_cal),.m_cfg_epoch(h_epoch),
        .m_session_id(h_session),.m_dt_cyc(h_dt),.m_line_l(h_left),.m_line_r(h_right),
        .m_swap(h_swap),.m_commit(h_commit),.m_abort(h_abort),.m_commit_ticks(h_age),
        .active(),.complete(h_complete),.failed(h_failed),.commits(),
        .rejects(rejects),.overruns(),.tx(tx),.trst(hist_trst),.link(link),.tx_pause(h_pause),
        .tx_en(h_en),.octet(h_byte),.tx_packets(hist_packets),.tx_discards(discards),
        .peak_slots(hist_peak));
    generate if(RAW_ONLY)begin:calibration
        // The quota scheduler earns slots only from LIVE. Bypass it here.
        assign m_ready=1;
        assign mux_fault=0;
        assign h_pause=0;
        assign l_pause=0;
        assign tx_en=h_en;
        assign octet=h_byte;
        assign live_packets=0;
        assign live_commits=0;
        assign live_rejects=0;
        assign live_peak=0;
    end else begin:metric
        wire l_en;
        wire [7:0] l_byte;
        osh4_stream_v20 #(.AW(4),
            .SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),.SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(PORT)) live(
            .clk(clk),.rst(rst),.m_valid(m_valid),.m_sof(m_sof),.m_eol(m_eol),
            .m_still(1'b0),.m_ready(m_ready),.m_raw_l(m_pixel[7:0]),.m_raw_r(m_pixel[15:8]),
            .m_rect_l(m_pixel[23:16]),.m_rect_r(m_pixel[31:24]),.m_q6(m_pixel[47:32]),
            .m_conf(m_pixel[55:48]),.m_refined(m_pixel[55]),.m_frame_id(m_frame_id),
            .m_timestamp(m_timestamp),.m_calib_id(m_calib_id),.m_cfg_epoch(m_cfg_epoch),
            .m_session_id(m_session_id),.m_dt_cyc(m_dt_cyc),.m_line_l(m_line_l),.m_line_r(m_line_r),
            .m_swap(m_swap),.m_commit(m_commit),.m_abort(m_abort),.m_commit_ticks(m_commit_ticks),
            .active(),.complete(),.failed(),.commits(live_commits),
            .rejects(live_rejects),.overruns(),.tx(tx),.trst(trst),.link(link),.tx_pause(l_pause),
            .tx_en(l_en),.octet(l_byte),.tx_packets(),.tx_discards(),.peak_slots(live_peak));
        osh4_mux_v20 mux(
            .tx(tx),.trst(trst),.live_en(l_en),.still_en(h_en),
            .live_octet(l_byte),.still_octet(h_byte),
            .live_pause(l_pause),.still_pause(h_pause),.tx_en(tx_en),.octet(octet),
            .fault(mux_fault),.live_packets(live_packets),.still_packets(),
            .cut_packets(),.frame_stills());
    end endgenerate
endmodule
