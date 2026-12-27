// Digital timing/Verilator fixture only. No board bitstream for this top.
// 54 MHz core, independent 94.5 MHz YUYV inputs, 125 MHz GMII TX.
// Grid is synthetic: right source x+1. Test addresses cannot reach a real
// camera session. Real deployments require measured grid, calibrated Q6
// parameters, actual camera timing, PHY and external pin constraints.
module hd_timing_v20(
    input wire clk,pclk_a,pclk_b,tx,reset,enable,link,tx_pause,
    input wire vs_a,href_a,vs_b,href_b,input wire [7:0] a,b,
    input wire lut_v,lut_sop,lut_eop,input wire [7:0] lut_byte,
    output wire lut_ack,installed,grid_error,
    output wire tx_en,output wire [7:0] octet,
    input wire [3:0] select,output reg [31:0] probe,
    output wire returned,rejected,output wire [1:0] overflow,
    output wire ingress,emitted
);
    (* ASYNC_REG="TRUE" *) reg [2:0] rr,tr;
    always @(posedge clk or posedge reset)
        if(reset)rr<=3'b111;else rr<={rr[1:0],1'b0};
    always @(posedge tx or posedge reset)
        if(reset)tr<=3'b111;else tr<={tr[1:0],1'b0};
    wire rst=rr[2],trst=tr[2];

    wire s_valid,s_ready,s_sof,s_eol,s_cancel,s_end,s_swap,pair_event;
    wire [7:0] s_raw_l,s_raw_r;
    wire [31:0] s_frame_id,s_session_id,refused,broken,issued,unpaired;
    wire [63:0] s_timestamp,now_27;
    wire signed [31:0] s_dt_cyc;
    wire [15:0] s_line_l,s_line_r;
    wire [7:0] input_faults;
    wire m_commit,m_abort;
    hd_ingress_v20 #(.FMT(2),.AW(3),.SWAP(0)) ingress_pair(
        .clk(clk),.rst(rst),.enable(enable && installed && !grid_error),
        .session_id(32'hda123456),.pclk_a(pclk_a),.pclk_b(pclk_b),
        .vs_a(vs_a),.vs_b(vs_b),.href_a(href_a),.href_b(href_b),.a(a),.b(b),
        .s_ready(s_ready),.core_abort(m_abort),.s_valid(s_valid),.s_sof(s_sof),
        .s_eol(s_eol),.s_end(s_end),.s_cancel(s_cancel),
        .s_raw_l(s_raw_l),.s_raw_r(s_raw_r),.s_frame_id(s_frame_id),
        .s_timestamp(s_timestamp),.s_dt_cyc(s_dt_cyc),.s_swap(s_swap),
        .s_line_l(s_line_l),.s_line_r(s_line_r),.s_session_id(s_session_id),
        .now_27(now_27),.pair_event(pair_event),.overflow(overflow),
        .refused(refused),.broken(broken),.issued(issued),.faults(input_faults),.unpaired(unpaired)
    );
    assign ingress=s_valid && s_ready;
    wire m_valid,m_sof,m_eol,m_ready,m_swap,m_refined;
    wire [7:0] m_raw_l,m_raw_r,m_rect_l,m_rect_r,m_conf;
    wire [15:0] m_q6,m_line_l,m_line_r;
    wire [31:0] m_frame_id,m_session_id,m_cfg_epoch,m_calib_id,m_commit_ticks;
    wire signed [31:0] m_dt_cyc;
    wire [63:0] m_timestamp;
    wire [31:0] accepted,aborted,core_done,core_drops;
    wire [7:0] depth_faults;
    wire [19:0] raw_peak;
    wire [15:0] rect_peak;
    wire [3:0] join_errors;
    wire [9:0] alert;
    wire loc_valid,loc_ok,loc_bad,obs;
    wire [11:0] x0,x1,y0,y1;
    wire signed [31:0] xmm,ymm,zmm;
    hd_depth_path_v20 #(
        .GRID_CRC(32'h16742aa7),.GRID_ID(32'h7f200020),.GRID_EPOCH(16'd1)
    ) depth(
        .clk(clk),.rst(rst),.lut_v(lut_v),.lut_byte(lut_byte),.lut_sop(lut_sop),
        .lut_eop(lut_eop),.lut_ack(lut_ack),.installed(installed),.grid_error(grid_error),
        .s_valid(s_valid),.s_sof(s_sof),.s_eol(s_eol),.s_end(s_end),.s_cancel(s_cancel),
        .s_ready(s_ready),.s_raw_l(s_raw_l),.s_raw_r(s_raw_r),.s_frame_id(s_frame_id),
        .s_timestamp(s_timestamp),.s_session_id(s_session_id),.s_dt_cyc(s_dt_cyc),
        .s_line_l(s_line_l),.s_line_r(s_line_r),.s_swap(s_swap),.now_27(now_27),
        .plane_enable(1'b1),.plane_a(24'sd0),.plane_b(24'sd0),.plane_c(32'sd33554432),
        .plane_margin(16'd64),.m_ready(m_ready),.m_valid(m_valid),.m_sof(m_sof),.m_eol(m_eol),
        .m_raw_l(m_raw_l),.m_raw_r(m_raw_r),.m_rect_l(m_rect_l),.m_rect_r(m_rect_r),
        .m_conf(m_conf),.m_q6(m_q6),.m_refined(m_refined),
        .m_frame_id(m_frame_id),.m_timestamp(m_timestamp),.m_calib_id(m_calib_id),
        .m_cfg_epoch(m_cfg_epoch),.m_session_id(m_session_id),.m_dt_cyc(m_dt_cyc),
        .m_line_l(m_line_l),.m_line_r(m_line_r),.m_swap(m_swap),
        .m_commit_ticks(m_commit_ticks),.m_commit(m_commit),.m_abort(m_abort),
        .commits(accepted),.aborts(aborted),.core_done(core_done),.core_drops(core_drops),
        .faults(depth_faults),.join_errors(join_errors),.raw_peak(raw_peak),.rect_peak(rect_peak),
        .obs_valid(obs),.obs_sector_alert(alert),
        .loc_valid(loc_valid),.loc_result_valid(loc_ok),.loc_frame_error(loc_bad),
        .loc_x0(x0),.loc_x1(x1),.loc_y0(y0),.loc_y1(y1),
        .loc_x_mm(xmm),.loc_y_mm(ymm),.loc_z_mm(zmm)
    );
    wire [31:0] sent,lost,overruns;
    wire [4:0] peak;
    wire failed,complete;
    osh4_stream_v20 #(
        .AW(4),.SRC_MAC(48'h020000000001),.DST_MAC(48'h020000000002),
        .SRC_IP(32'hc0000201),.DST_IP(32'hc0000202),.PORT(16'd52010)
    ) stream(
        .clk(clk),.rst(rst),.m_valid(m_valid),.m_ready(m_ready),.m_sof(m_sof),
        .m_eol(m_eol),.m_still(1'b0),.m_raw_l(m_raw_l),.m_raw_r(m_raw_r),
        .m_rect_l(m_rect_l),.m_rect_r(m_rect_r),.m_q6(m_q6),.m_conf(m_conf),
        .m_refined(m_refined),.m_frame_id(m_frame_id),.m_timestamp(m_timestamp),
        .m_calib_id(m_calib_id),.m_cfg_epoch(m_cfg_epoch),.m_session_id(m_session_id),
        .m_dt_cyc(m_dt_cyc),.m_line_l(m_line_l),.m_line_r(m_line_r),.m_swap(m_swap),
        .m_commit(m_commit),.m_abort(m_abort),.m_commit_ticks(m_commit_ticks),
        .complete(complete),.failed(failed),.commits(sent),.rejects(lost),.overruns(overruns),
        .tx(tx),.trst(trst),.link(link),.tx_pause(tx_pause),.tx_en(tx_en),
        .octet(octet),.peak_slots(peak)
    );

    assign emitted=m_valid;
    assign returned=m_commit && complete && !failed;
    assign rejected=m_abort || (m_commit && (failed || !complete));
    // A synchronous probe keeps the measured raw path and localization
    // branches observable at the boundary. No MM result is exported to PC.
    always @(posedge clk)begin
        case(select)
            0: probe<={m_rect_r,m_rect_l,m_raw_r,m_raw_l};
            1: probe<={input_faults,depth_faults,join_errors,peak,failed,complete,
                       loc_valid,loc_ok,loc_bad,obs,pair_event};
            2: probe<={raw_peak,alert,loc_valid,obs};
            3: probe<={rect_peak,refused[7:0],broken[7:0]};
            4: probe<=issued;
            5: probe<=sent;
            6: probe<={lost[15:0],overruns[15:0]};
            7: probe<={accepted[15:0],aborted[15:0]};
            8: probe<={core_done[15:0],core_drops[15:0]};
            9: probe<={x0,x1,unpaired[7:0]};
            10: probe<={y0,y1,m_conf};
            11: probe<=xmm;
            12: probe<=ymm;
            13: probe<=zmm;
            14: probe<=m_commit_ticks;
            default: probe<={6'b0,m_eol,m_sof,m_conf,m_q6};
        endcase
    end
endmodule
