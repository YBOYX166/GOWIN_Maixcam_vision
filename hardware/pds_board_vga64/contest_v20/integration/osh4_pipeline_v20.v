// DVP to TX. Sensor, PHY negotiation, PLL and DDR hard IP are external.
// ENABLE=0 is an inert default. Only a UART command admits capture.
module osh4_pipeline_v20 #(
    parameter [7:0] MODE=0, parameter [31:0] BUILD_ID=0, parameter CANDIDATE=1'b0,
    parameter ENABLE=1'b0, RAW_ONLY=1'b1, ENABLE_HISTORY=1'b0, SWAP=1'b0,
    parameter [47:0] SRC_MAC=0, DST_MAC=0,
    parameter [31:0] SRC_IP=0, DST_IP=0,
    parameter [15:0] PORT=16'd52010, EPOCH=16'd1,
    parameter [31:0] GRID_ID=0, GRID_CRC=0,
    parameter integer FX_INT=0, FY_INT=0, CX_INT=0, CY_INT=0, FB_MM_Q6=0
)(
    input wire clk,rst,tx,trst,dclk,drst,ddr_init_done,link,sensor_ok,
    input wire uart_rx,output wire uart_tx,
    input wire pclk_a,vs_a,href_a,pclk_b,vs_b,href_b,
    input wire [7:0] a,b,
    input wire lut_v,lut_sop,lut_eop,input wire [7:0] lut_byte,
    input wire grid_sealed,grid_fault,
    input wire [31:0] grid_crc,
    input wire [14:0] grid_bytes,
    input wire [4:0] grid_acks,
    output wire lut_ack,installed,grid_error,
    output wire tx_en,output wire [7:0] octet,
    output wire busy,done,available,streaming,
    output wire [31:0] session,issued,broken,refused,
    output wire [1:0] overflow,
    output wire [31:0] live_commits,live_rejects,live_packets,hist_packets,
    output wire [4:0] live_peak,
    output wire [2:0] hist_peak,
    output wire [5:0] peak_writes,
    output wire [3:0] peak_blocks,
    output wire [31:0] write_blocks,read_blocks,
    output wire [3:0] captured,replayed,history_fault,
    output wire [11:0] ddr_errors,
    output wire [7:0] fault,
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
    localparam NET_OK=(PORT!=0 && SRC_IP!=0 && DST_IP!=0 && SRC_IP!=DST_IP &&
                       SRC_MAC!=0 && DST_MAC!=0 && SRC_MAC!=DST_MAC &&
                       !SRC_MAC[40] && !DST_MAC[40]);
    localparam GRID_OK=RAW_ONLY ? GRID_ID==0 && GRID_CRC==0 && ENABLE_HISTORY :
                      GRID_ID!=0 && GRID_CRC!=0 && GRID_ID!=32'h06000001 &&
                      GRID_CRC!=32'h5a0a959d && FX_INT>0 && FY_INT>0 && FB_MM_Q6>0;
    localparam OPERATE=ENABLE && !CANDIDATE && NET_OK && GRID_OK && EPOCH!=0;
    (* ASYNC_REG="TRUE" *) reg [2:0] link_ok,phase_ok;
    always @(posedge clk)begin
        if(rst)begin link_ok<=0;phase_ok<=0;end
        else begin link_ok<={link_ok[1:0],link};phase_ok<={phase_ok[1:0],sensor_ok};end
    end
    wire arm;
    wire profile_ready=OPERATE && installed && !grid_error;
    wire allow=profile_ready && link_ok[2] && phase_ok[2];
    wire enabled=allow && (RAW_ONLY ? busy && captured<8 : streaming);
    osh4_control_v20 #(.RAW_ONLY(RAW_ONLY),.SWAP(SWAP),.SRC_IP(SRC_IP),
                       .CANDIDATE(CANDIDATE),.MODE(MODE),.BUILD_ID(BUILD_ID),
                       .GRID_ID(GRID_ID),.EPOCH(EPOCH),.PORT(PORT)) command(
        .clk(clk),.rst(rst),.uart_rx(uart_rx),.uart_tx(uart_tx),.link(link_ok[2]),
        .sensor(phase_ok[2]),.grid_ready(profile_ready),.available(available),.busy(busy),.done(done),
        .grid_sealed(grid_sealed),.grid_fault(grid_fault),.grid_crc(grid_crc),
        .grid_bytes(grid_bytes),.grid_acks(grid_acks),
        .ddr_errors(ddr_errors),.history_fault(history_fault),
        .captured(captured),.replayed(replayed),.fault(fault),.issued(issued),
        .arm(arm),.live(streaming),.session_id(session));

    wire s_valid,s_ready,s_sof,s_eol,s_end,s_cancel,s_swap,core_abort;
    wire [7:0] s_raw_l,s_raw_r;
    wire [31:0] s_frame_id,s_session_id;
    wire [63:0] s_timestamp,now_27;
    wire signed [31:0] s_dt_cyc;
    wire [15:0] s_line_l,s_line_r;
    hd_ingress_v20 #(.FMT(1),.AW(3),.SWAP(SWAP ? 1 : 0)) eyes(
        .clk(clk),.rst(rst),.enable(enabled),.session_id(session),
        .pclk_a(pclk_a),.vs_a(vs_a),.href_a(href_a),.a(a),
        .pclk_b(pclk_b),.vs_b(vs_b),.href_b(href_b),.b(b),
        .s_ready(s_ready),.core_abort(core_abort),.s_valid(s_valid),
        .s_sof(s_sof),.s_eol(s_eol),.s_end(s_end),.s_cancel(s_cancel),
        .s_raw_l(s_raw_l),.s_raw_r(s_raw_r),.s_frame_id(s_frame_id),.s_session_id(s_session_id),
        .s_timestamp(s_timestamp),.s_dt_cyc(s_dt_cyc),.s_line_l(s_line_l),.s_line_r(s_line_r),
        .s_swap(s_swap),.now_27(now_27),.overflow(overflow),.unpaired(),
        .refused(refused),.broken(broken),.issued(issued),.faults(),
        .pair_event(),.line_a_54(),.line_b_54(),.skew_54());

    wire m_valid,m_sof,m_eol,m_ready,m_commit,m_abort,m_swap;
    wire [55:0] m_pixel;
    wire [31:0] m_frame_id,m_calib_id,m_cfg_epoch,m_session_id,m_commit_ticks;
    wire [63:0] m_timestamp;
    wire signed [31:0] m_dt_cyc;
    wire [15:0] m_line_l,m_line_r;
    generate if(CANDIDATE)begin:commissioning
        osh4_grid_check_v20 #(.GRID_CRC(GRID_CRC),.EPOCH(EPOCH[7:0])) check_grid(
            .clk(clk),.rst(rst),.lut_v(lut_v),.lut_sop(lut_sop),.lut_eop(lut_eop),
            .lut_byte(lut_byte),.lut_ack(lut_ack),.installed(installed),.grid_error(grid_error));
        assign s_ready=0;
        assign core_abort=0;
        assign {m_valid,m_sof,m_eol,m_commit,m_abort}=5'd0;
        assign m_pixel=0;
        assign m_frame_id=0;
        assign m_session_id=0;
        assign m_timestamp=0;
        assign m_commit_ticks=0;
        assign m_dt_cyc=0;
        assign m_line_l=0;
        assign m_line_r=0;
        assign m_swap=0;
        assign m_calib_id=0;
        assign m_cfg_epoch=0;
    end else if(RAW_ONLY)begin:raw
        assign installed=1;
        assign grid_error=0;
        assign lut_ack=0;
        assign s_ready=m_ready;
        assign core_abort=0;
        assign {m_valid,m_sof,m_eol,m_commit,m_abort}={s_valid,s_sof,s_eol,s_end,s_cancel};
        assign m_pixel={8'd0,16'hffff,16'd0,s_raw_r,s_raw_l};
        assign m_frame_id=s_frame_id;
        assign m_session_id=s_session_id;
        assign m_timestamp=s_timestamp;
        assign m_commit_ticks=now_27[31:0]-s_timestamp[31:0];
        assign m_dt_cyc=s_dt_cyc;
        assign m_line_l=s_line_l;
        assign m_line_r=s_line_r;
        assign m_swap=s_swap;
        assign m_calib_id=0;
        assign m_cfg_epoch={16'd0,EPOCH};
    end else begin:metric
        assign core_abort=m_abort;
        hd_depth_path_v20 #(
            .BUF_ROWS(32),.LOOKAHEAD_Y(12),.LOOKBACK_Y(12),.IDLE_LIMIT(16384),
            .GRID_CRC(GRID_CRC),.GRID_ID(GRID_ID),.GRID_EPOCH(EPOCH),
            .FX_INT(FX_INT),.FY_INT(FY_INT),.CX_INT(CX_INT),.CY_INT(CY_INT),
            .FB_MM_Q6(FB_MM_Q6)
        ) depth(
            .clk(clk),.rst(rst),.lut_v(lut_v),.lut_byte(lut_byte),.lut_sop(lut_sop),
            .lut_eop(lut_eop),.lut_ack(lut_ack),.installed(installed),.grid_error(grid_error),
            .s_valid(s_valid),.s_sof(s_sof),.s_eol(s_eol),.s_end(s_end),.s_cancel(s_cancel),
            .s_ready(s_ready),.s_raw_l(s_raw_l),.s_raw_r(s_raw_r),.s_frame_id(s_frame_id),
            .s_timestamp(s_timestamp),.s_session_id(s_session_id),.s_dt_cyc(s_dt_cyc),
            .s_line_l(s_line_l),.s_line_r(s_line_r),.s_swap(s_swap),.now_27(now_27),
            .plane_enable(1'b0),.plane_a(24'sd0),.plane_b(24'sd0),.plane_c(32'sd0),
            .plane_margin(16'd0),.m_ready(m_ready),.m_valid(m_valid),.m_sof(m_sof),.m_eol(m_eol),
            .m_raw_l(m_pixel[7:0]),.m_raw_r(m_pixel[15:8]),.m_rect_l(m_pixel[23:16]),
            .m_rect_r(m_pixel[31:24]),.m_conf(m_pixel[55:48]),.m_q6(m_pixel[47:32]),.m_refined(),
            .m_frame_id(m_frame_id),.m_timestamp(m_timestamp),.m_calib_id(m_calib_id),
            .m_cfg_epoch(m_cfg_epoch),.m_session_id(m_session_id),.m_dt_cyc(m_dt_cyc),
            .m_line_l(m_line_l),.m_line_r(m_line_r),.m_swap(m_swap),
            .m_commit_ticks(m_commit_ticks),.m_commit(m_commit),.m_abort(m_abort),
            .commits(),.aborts(),.core_done(),.core_drops(),.active(),.faults(),.join_errors(),
            .raw_peak(),.rect_peak(),.obs_valid(),.obs_sector_alert(),
            .loc_valid(),.loc_result_valid(),.loc_frame_error(),.loc_x0(),.loc_x1(),.loc_y0(),
            .loc_y1(),.loc_x_mm(),.loc_y_mm(),.loc_z_mm());
    end endgenerate
    osh4_transport_v20 #(
        .RAW_ONLY(RAW_ONLY),.ENABLE_HISTORY(ENABLE_HISTORY && OPERATE),
        .SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),.SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(PORT)
    ) transport(
        .arm(arm),.m_valid(m_valid),.m_sof(m_sof),.m_eol(m_eol),
        .m_commit(m_commit),.m_abort(m_abort),.m_ready(m_ready),.m_pixel(m_pixel),
        .m_frame_id(m_frame_id),.m_calib_id(m_calib_id),.m_cfg_epoch(m_cfg_epoch),
        .m_session_id(m_session_id),.m_commit_ticks(m_commit_ticks),.m_timestamp(m_timestamp),
        .m_dt_cyc(m_dt_cyc),.m_line_l(m_line_l),.m_line_r(m_line_r),.m_swap(m_swap),
        .clk(clk),.rst(rst),.tx(tx),.trst(trst),.dclk(dclk),.drst(drst),
        .ddr_init_done(ddr_init_done),.link(link),
        .busy(busy),.done(done),.available(available),.tx_en(tx_en),.octet(octet),
        .live_commits(live_commits),.live_rejects(live_rejects),.live_packets(live_packets),
        .hist_packets(hist_packets),.live_peak(live_peak),.hist_peak(hist_peak),
        .peak_writes(peak_writes),.peak_blocks(peak_blocks),
        .write_blocks(write_blocks),.read_blocks(read_blocks),
        .captured(captured),.replayed(replayed),.history_fault(history_fault),
        .ddr_errors(ddr_errors),.fault(fault),
        .axi_awaddr(axi_awaddr),.axi_araddr(axi_araddr),
        .axi_awlen(axi_awlen),.axi_arlen(axi_arlen),
        .axi_awuser_id(axi_awuser_id),.axi_aruser_id(axi_aruser_id),
        .axi_awvalid(axi_awvalid),.axi_arvalid(axi_arvalid),
        .axi_awready(axi_awready),.axi_arready(axi_arready),
        .axi_wdata(axi_wdata),.axi_wstrb(axi_wstrb),.axi_wready(axi_wready),
        .axi_wusero_id(axi_wusero_id),.axi_wusero_last(axi_wusero_last),
        .axi_rdata(axi_rdata),.axi_rvalid(axi_rvalid),.axi_rid(axi_rid),.axi_rlast(axi_rlast));
endmodule
