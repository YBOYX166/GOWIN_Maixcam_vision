// Synthetic endpoints, testbench only. No PHY, no DRAM controller.
module tb_osh4_mix(
    input wire clk,tx,rst,
    input wire [55:0] live_pixel,
    input wire live_valid,live_sof,live_eol,live_commit,
`ifdef OSH4_HISTORY
    input wire arm,cal_done,
    output wire [27:0] axi_awaddr,axi_araddr,
    output wire axi_awvalid,axi_arvalid,
    input wire axi_awready,axi_wready,axi_arready,axi_rvalid,
    output wire [255:0] axi_wdata,
    output wire [31:0] axi_wstrb,
    input wire [255:0] axi_rdata,
    output wire [3:0] history_fault,captured,replayed,
    output wire [5:0] peak_writes,
`else
    input wire [55:0] hist_pixel,
    input wire hist_valid,hist_sof,hist_eol,hist_commit,
`endif
    input wire [31:0] live_id,
    input wire [63:0] live_tick,
    input wire [31:0] live_age,
    output wire hist_ready,hist_complete,live_ready,live_complete,
    output wire bad,tx_en,output wire [7:0] octet,
    output wire [4:0] live_peak,
    output wire [2:0] hist_peak,
    output wire [31:0] live_packets,hist_packets,live_commits,hist_commits
);
    localparam [47:0] SRC=48'h020000000001, DST=48'h020000000002;
    localparam [31:0] A=32'hc0000201, B=32'hc0000202;
    wire live_pause,hist_pause,live_en,hist_en,err_live,err_hist,err_mux;
    wire [31:0] rejects_l,rejects_h,cut;
    wire [7:0] live_byte,hist_byte;
`ifdef OSH4_HISTORY
    wire [55:0] hist_pixel;
    wire hist_valid,hist_sof,hist_eol,hist_commit,hist_abort,hist_swap;
    wire [31:0] hist_id,hist_age,hist_cal,hist_epoch,hist_session;
    wire [63:0] hist_stamp;
    wire signed [31:0] hist_dt;
    wire [15:0] hist_l,hist_r;
    osh4_history_v20 #(.ENABLE(1'b1)) store(
        .clk(clk),.rst(rst),.arm(arm),.cal_done(cal_done),
        .s_valid(live_valid),.s_sof(live_sof),.s_eol(live_eol),.s_abort(1'b0),
        .s_commit(live_commit),.s_commit_ticks(live_age),.s_pixel(live_pixel),
        .s_frame_id(live_id),.s_timestamp(live_tick),.s_calib_id(32'h10203040),
        .s_cfg_epoch(32'd20),.s_session_id(32'h11223344),.s_dt_cyc(-32'sd104),
        .s_line_l(16'd864),.s_line_r(16'd865),.s_swap(1'b0),
        .axi_awaddr(axi_awaddr),.axi_araddr(axi_araddr),.axi_awvalid(axi_awvalid),
        .axi_arvalid(axi_arvalid),.axi_awready(axi_awready),.axi_wready(axi_wready),
        .axi_arready(axi_arready),.axi_rvalid(axi_rvalid),.axi_wdata(axi_wdata),
        .axi_wstrb(axi_wstrb),.axi_rdata(axi_rdata),.m_ready(hist_ready),
        .m_complete(hist_complete),.m_failed(err_hist),.m_valid(hist_valid),
        .m_sof(hist_sof),.m_eol(hist_eol),.m_abort(hist_abort),.m_commit(hist_commit),
        .m_pixel(hist_pixel),.m_frame_id(hist_id),.m_timestamp(hist_stamp),.m_calib_id(hist_cal),
        .m_cfg_epoch(hist_epoch),.m_session_id(hist_session),.m_dt_cyc(hist_dt),
        .m_line_l(hist_l),.m_line_r(hist_r),.m_swap(hist_swap),.m_commit_ticks(hist_age),
        .busy(),.playing(),.done(),.fault(history_fault),.captured(captured),
        .replayed(replayed),.peak_writes(peak_writes));
`else
    wire hist_abort=0,hist_swap=0;
    wire [31:0] hist_id=9,hist_cal=32'h10203040,hist_epoch=20,hist_session=32'h11223344;
    wire [63:0] hist_stamp=64'd4297019296;
    wire signed [31:0] hist_dt=-32'sd104;
    wire [15:0] hist_l=864,hist_r=865;
    wire [31:0] hist_age=647136;
`endif
    assign bad=err_live || err_hist || err_mux || rejects_l!=0 || rejects_h!=0 || cut!=0;
    osh4_stream_v20 #(.AW(4),.SRC_MAC(SRC),.DST_MAC(DST),.SRC_IP(A),.DST_IP(B)) live(
        .clk(clk),.rst(rst),.m_valid(live_valid),.m_sof(live_sof),.m_eol(live_eol),
        .m_still(1'b0),.m_ready(live_ready),.m_raw_l(live_pixel[7:0]),.m_raw_r(live_pixel[15:8]),
        .m_rect_l(live_pixel[23:16]),.m_rect_r(live_pixel[31:24]),.m_q6(live_pixel[47:32]),
        .m_conf(live_pixel[55:48]),.m_refined(live_pixel[55]),.m_frame_id(live_id),
        .m_timestamp(live_tick),.m_calib_id(32'h10203040),.m_cfg_epoch(32'd20),
        .m_session_id(32'h11223344),.m_dt_cyc(-32'sd104),.m_line_l(16'd864),.m_line_r(16'd865),
        .m_swap(1'b0),.m_commit(live_commit),.m_abort(1'b0),.m_commit_ticks(live_age),
        .active(),.complete(live_complete),.failed(err_live),.commits(live_commits),
        .rejects(rejects_l),.overruns(),.tx(tx),.trst(rst),.link(1'b1),.tx_pause(live_pause),
        .tx_en(live_en),.octet(live_byte),.tx_packets(),.tx_discards(),.peak_slots(live_peak));
    osh4_stream_v20 #(.AW(2),.SRC_MAC(SRC),.DST_MAC(DST),.SRC_IP(A),.DST_IP(B)) hist(
        .clk(clk),.rst(rst),.m_valid(hist_valid),.m_sof(hist_sof),.m_eol(hist_eol),
        .m_still(1'b1),.m_ready(hist_ready),.m_raw_l(hist_pixel[7:0]),.m_raw_r(hist_pixel[15:8]),
        .m_rect_l(hist_pixel[23:16]),.m_rect_r(hist_pixel[31:24]),.m_q6(hist_pixel[47:32]),
        .m_conf(hist_pixel[55:48]),.m_refined(hist_pixel[55]),.m_frame_id(hist_id),
        .m_timestamp(hist_stamp),.m_calib_id(hist_cal),.m_cfg_epoch(hist_epoch),
        .m_session_id(hist_session),.m_dt_cyc(hist_dt),.m_line_l(hist_l),.m_line_r(hist_r),
        .m_swap(hist_swap),.m_commit(hist_commit),.m_abort(hist_abort),.m_commit_ticks(hist_age),
        .active(),.complete(hist_complete),.failed(err_hist),.commits(hist_commits),
        .rejects(rejects_h),.overruns(),.tx(tx),.trst(rst),.link(1'b1),.tx_pause(hist_pause),
        .tx_en(hist_en),.octet(hist_byte),.tx_packets(),.tx_discards(),.peak_slots(hist_peak));
    osh4_mux_v20 mux(
        .tx(tx),.trst(rst),.live_en(live_en),.still_en(hist_en),
        .live_octet(live_byte),.still_octet(hist_byte),
        .live_pause(live_pause),.still_pause(hist_pause),.tx_en(tx_en),.octet(octet),
        .fault(err_mux),.live_packets(live_packets),.still_packets(hist_packets),
        .cut_packets(cut),.frame_stills());
endmodule
