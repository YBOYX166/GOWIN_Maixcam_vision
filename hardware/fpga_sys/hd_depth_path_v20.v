// 1280x720 dual-luma ingress and single-raster Q6 egress. Inputs use
// ready/valid, including SOF. s_end attests both sensor frame boundaries
// (or a complete DDR descriptor). A MAC stall cancels the entire frame.
// m_commit is the only positive terminal. Discard a missing terminal or
// m_abort even after 921600 pixels. VSYNC times use common 27 MHz ticks.
module hd_depth_path_v20 #(
    parameter integer CLK_HZ=54000000,
    parameter integer BUF_ROWS=64, LOOKAHEAD_Y=1, LOOKBACK_Y=0, RAW_AW=15,
    parameter integer FX_INT=1172, FY_INT=1172, CX_INT=640, CY_INT=360,
    parameter integer FB_MM_Q6=2250240,
    parameter [31:0] GRID_CRC=32'h5a0a959d, GRID_ID=32'h06000001,
    parameter [15:0] GRID_EPOCH=16'd1,
    parameter integer IDLE_LIMIT=108000, FRAME_LIMIT=2700000
) (
    input wire clk,rst,
    input wire lut_v,lut_sop,lut_eop,input wire [7:0] lut_byte,
    output wire lut_ack,installed,grid_error,
    input wire s_valid,s_sof,s_eol,s_end,s_cancel,output wire s_ready,
    input wire [7:0] s_raw_l,s_raw_r,input wire [31:0] s_frame_id,s_session_id,
    input wire [63:0] s_timestamp,now_27,
    input wire signed [31:0] s_dt_cyc,input wire [15:0] s_line_l,s_line_r,input wire s_swap,
    input wire plane_enable,input wire signed [23:0] plane_a,plane_b,
    input wire signed [31:0] plane_c,input wire [15:0] plane_margin,
    input wire m_ready,output wire m_valid,m_sof,m_eol,
    output wire [7:0] m_raw_l,m_raw_r,m_rect_l,m_rect_r,m_conf,
    output wire [15:0] m_q6,output wire m_refined,
    output reg [31:0] m_frame_id,m_session_id,output reg [63:0] m_timestamp,
    output reg signed [31:0] m_dt_cyc,output reg [15:0] m_line_l,m_line_r,
    output reg [31:0] m_commit_ticks,output reg m_swap,
    output wire [31:0] m_calib_id,m_cfg_epoch,
    output reg m_commit,m_abort,active,
    output wire loc_valid,loc_result_valid,loc_frame_error,obs_valid,
    output wire [9:0] obs_sector_alert,
    output wire [11:0] loc_x0,loc_y0,loc_x1,loc_y1,
    output wire signed [31:0] loc_x_mm,loc_y_mm,loc_z_mm,
    output wire [3:0] loc_obj_valid,
    output wire [31:0] core_done,core_drops,core_admits,output wire [3:0] join_errors,
    output wire [15:0] rect_peak,output reg [19:0] raw_peak,
    output reg [7:0] faults,output reg [31:0] commits,aborts
);
    localparam integer W=1280,H=720,N=W*H;
    // The built-in identity grid is diagnostic, never a metric label.
    localparam DIAGNOSTIC=(GRID_CRC==32'h5a0a959d || GRID_ID==32'h06000001);
    assign m_calib_id=DIAGNOSTIC ? 32'd0 : GRID_ID;
    assign m_cfg_epoch={16'd0,GRID_EPOCH};
    wire frame_ready,pix_ready,rv,rfirst,rlast;
    wire [31:0] core_fid,core_cal;
    wire [15:0] core_ep;
    wire [63:0] core_ts;
    reg [31:0] start_done,start_drops,age;
    reg [19:0] put,get;
    reg [10:0] ix,ox;
    reg ended;
    wire [19:0] used=put-get;
    wire frame_open=!rst && installed && !grid_error && !s_cancel;
    assign s_ready=frame_open && (active ? (!ended && put<N && pix_ready) :
                                  (frame_ready && (!s_valid || s_sof)));
    wire offer=s_valid && s_ready;
    wire bad_input=offer && (s_sof!=(!active) || s_eol!=(ix==W-1));
    wire fire=offer && !bad_input && !(s_end && !active);
    wire sent_all=(put==N) || (put==N-1 && fire);
    wire bad_end=s_end && (!sent_all || ended);
    wire identity=core_fid==m_frame_id && core_ep==GRID_EPOCH &&
                  core_cal==GRID_ID && core_ts==m_timestamp;
    wire invalid_output=rv && (!identity || (get>=N) ||
                    rfirst!=(get==0) || rlast!=(ox==W-1) ||
                    (m_q6>=16'd6144 && m_q6!=16'hffff) || m_conf[7]!=m_refined);
    // Occupancy counts accepted pixels, not cycles, so bubbles never move
    // coordinates. One word is prefetched. A short prefix fails closed.
    wire raw_error=(fire && used>=(1<<RAW_AW)) ||
                   (rv && (used==0 || (used==1 && fire)));
    (* syn_ramstyle="block_ram" *) reg [15:0] memory[0:(1<<RAW_AW)-1];
    reg [15:0] raw;
    wire [RAW_AW-1:0] ahead=get[RAW_AW-1:0]+(rv && active);
    always @(posedge clk) begin
        if(fire && used<(1<<RAW_AW))memory[put[RAW_AW-1:0]]<={s_raw_r,s_raw_l};
        if(active && used!=0 && !(used==1 && rv))raw<=memory[ahead];
    end
    assign {m_raw_r,m_raw_l}=raw;
    assign m_valid=rv && active;
    assign m_sof=rfirst && m_valid;
    assign m_eol=rlast && m_valid;
    wire completed=active && (core_done!=start_done);
    wire short_frame=completed && (get!=N || put!=N || !identity);
    wire [63:0] elapsed=now_27-m_timestamp;
    wire bad_time=completed && ((|elapsed[63:32]) || (elapsed==0));
    wire [7:0] err={age>=FRAME_LIMIT || bad_time,grid_error || !installed,
                   (core_drops!=start_drops) || (|join_errors),short_frame || invalid_output,
                   raw_error,bad_input || bad_end,s_cancel,m_valid && !m_ready};
    // On cancellation, stop ingress. The existing watchdog resets a
    // partial frame. Wait for frame_ready before a new SOF.
    always @(posedge clk)begin
        if(rst)begin
            m_commit<=0;m_abort<=0;active<=0;
            put<=0;get<=0;ix<=0;ox<=0;ended<=0;age<=0;
            m_frame_id<=0;m_session_id<=0;m_timestamp<=0;
            m_dt_cyc<=0;m_line_l<=0;m_line_r<=0;m_swap<=0;m_commit_ticks<=0;
            commits<=0;aborts<=0;faults<=0;raw_peak<=0;
            start_done<=0;start_drops<=0;
        end else begin
            m_commit<=0;m_abort<=0;
            if(active && used>raw_peak)raw_peak<=used;
            if(!active)begin
                if(offer)begin
                    m_frame_id<=s_frame_id;m_session_id<=s_session_id;m_timestamp<=s_timestamp;
                    m_dt_cyc<=s_dt_cyc;m_line_l<=s_line_l;m_line_r<=s_line_r;m_swap<=s_swap;
                    if(bad_input || s_end)begin
                        m_abort<=1;aborts<=aborts+1'b1;faults<=faults | 8'h04;
                    end else begin
                        active<=1;put<=1;ix<=1;
                        start_done<=core_done;start_drops<=core_drops;
                    end
                end
            end else if((|err) || (completed && (ended || s_end)))begin
                active<=0;put<=0;get<=0;ix<=0;ox<=0;ended<=0;age<=0;
                if(|err)begin
                    m_abort<=1;aborts<=aborts+1'b1;faults<=faults | err;
                end else begin
                    m_commit<=1;commits<=commits+1'b1;m_commit_ticks<=elapsed[31:0];
                end
            end else begin
                age<=age+1'b1;
                if(s_end)ended<=1;
                if(fire)begin put<=put+1'b1;ix<=s_eol ? 0 : ix+1'b1;end
                if(rv)begin get<=get+1'b1;ox<=rlast ? 0 : ox+1'b1;end
            end
        end
    end

    // Same matching path as the V10 octet selection. The profile generator
    // verifies the 23 source byte strings before elaboration.
    wire untrusted_loc;
    assign loc_result_valid=untrusted_loc && !DIAGNOSTIC && active && !loc_frame_error;
    stereo_vision_top #(
        .IMG_W(W),.IMG_H(H),.DMAX(96),.BUF_ROWS(BUF_ROWS),.CLK_HZ(CLK_HZ),
        .FX_INT(FX_INT),.FY_INT(FY_INT),.CX_INT(CX_INT),.CY_INT(CY_INT),
        .FB_MM_Q4(FB_MM_Q6),.FRAC(6),.STRICT_MASK(1),.STRICT_C63(1),
        .ENABLE_V5_CTRL(1),.USE_REMAP_SCHED(1),.LOOKAHEAD_Y(LOOKAHEAD_Y),
        .LOOKBACK_Y(LOOKBACK_Y),.GRID_VERIFY_V9(1),.GRID_ID_V9(GRID_ID),
        .GRID_EPOCH_V9(GRID_EPOCH),.GRID_CRC32_V9(GRID_CRC),.RJ_FIFO_AW(14),
        .USE_PLANE_GATE(1),.USE_PLANE_SUB(0),.USE_SWAP_BUF(1),
        .USE_V5_FB(0),.USE_V6_FB(1),.FB_MODE_II2(0),.USE_ZNCC(1),
        .WATCHDOG_CYCLES(IDLE_LIMIT),.FRAME_DEADLINE_CYC(FRAME_LIMIT)
    ) vision (
        .clk(clk),.rst_n(!rst),.cfg_bypass_remap(1'b0),
        .cam1_vsync(1'b0),.cam1_href(1'b0),.cam2_vsync(1'b0),.cam2_href(1'b0),
        .cam_in_valid(fire),.cam_in_sof(s_sof),.cam_in_eol(s_eol),
        .cam_left_raw(s_raw_l),.cam_right_raw(s_raw_r),
        .remap_scan_valid(1'b0),.remap_scan_sof(1'b0),.remap_scan_eol(1'b0),
        .cfg_warn_q4(16'd1280),.cfg_danger_q4(16'd2560),.cfg_min_hits(16'd64),
        .cfg_ccl_d_min(16'd192),.cfg_ccl_d_max(16'd6144),.cfg_ccl_min_area(16'd128),
        .cfg_ccl_iir_en(1'b0),.cfg_ipg_cycles(16'd16),
        .in_frame_id(s_frame_id),.in_cfg_epoch(GRID_EPOCH),.in_calib_id(GRID_ID),
        .in_timestamp(s_timestamp),.in_plane_en(plane_enable),.in_plane_a_q16(plane_a),
        .in_plane_b_q16(plane_b),.in_plane_c_q16(plane_c),
        .in_plane_margin_q4(plane_margin),.in_out_ready(1'b1),
        .hdmi_in_de(1'b0),.hdmi_in_x(12'd0),.hdmi_in_y(12'd0),
        .hdmi_in_left(8'd0),.hdmi_in_right(8'd0),.hdmi_in_disp_q4(16'hffff),
        .udp_rx_valid(lut_v),.udp_rx_sop(lut_sop),.udp_rx_eop(lut_eop),.udp_rx_byte(lut_byte),
        .udp_tx_req(1'b0),.udp_tx_msg_type(8'd0),.udp_tx_frame_id(8'd0),
        .udp_tx_row_id(16'd0),.udp_tx_plen(16'd0),.udp_tx_pay_byte(8'd0),
        .udp_lut_ack_req(lut_ack),.grid_installed_v9(installed),.grid_fault_v9(grid_error),
        .frame_ready(frame_ready),.pix_ready(pix_ready),
        .out_frame_id(core_fid),.out_calib_id(core_cal),.out_cfg_epoch(core_ep),
        .out_timestamp(core_ts),.stat_admit_cnt(core_admits),.stat_done_cnt(core_done),
        .stat_drop_cnt(core_drops),.rj_stat_peak(rect_peak),.rj_err_flags(join_errors),
        .loc_valid(loc_valid),.loc_result_valid(untrusted_loc),.loc_frame_error(loc_frame_error),
        .loc_obj_valid(loc_obj_valid),.loc_x0(loc_x0),.loc_y0(loc_y0),.loc_x1(loc_x1),
        .loc_y1(loc_y1),.loc_x_mm(loc_x_mm),.loc_y_mm(loc_y_mm),.loc_z_mm(loc_z_mm),
        .obs_valid(obs_valid),.obs_sector_alert(obs_sector_alert),
        .out_ref_valid(rv),.out_ref_sof(rfirst),.out_ref_eol(rlast),
        .out_ref_luma(m_rect_l),.out_ref_right_luma(m_rect_r),
        .out_ref_disp_q6(m_q6),.out_ref_conf(m_conf),.out_ref_refined(m_refined)
    );
endmodule
