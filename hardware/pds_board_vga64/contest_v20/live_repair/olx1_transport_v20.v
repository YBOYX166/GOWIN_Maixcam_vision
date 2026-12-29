// Optional bench datapath. clk receives LIVE pixels and full OHX1 application
// packets. tx runs GMII. Start with joint reset and release per domain.
// negotiated, cancel and the link-loss monitor belong to tx. The external
// controller provides capability approval and deadline cancellation.
// Errors hold through the session. Joint reset before restarting or switching.
module olx1_transport_v20 #(
    parameter [47:0] SRC_MAC=0,DST_MAC=0,
    parameter [31:0] SRC_IP=0,DST_IP=0,
    parameter [15:0] PORT=16'd52010,
    parameter ALLOW_OLX1=1'b0,
    parameter integer AW=4
)(
    input wire clk,rst,tx,trst,link,negotiated,cancel,
    input wire m_valid,m_sof,m_eol,m_commit,m_abort,
    output wire m_ready,input_enabled,
    input wire [55:0] m_pixel,
    input wire [31:0] m_frame_id,m_calib_id,m_cfg_epoch,m_session_id,m_commit_ticks,
    input wire [63:0] m_timestamp,
    input wire signed [31:0] m_dt_cyc,
    input wire [15:0] m_line_l,m_line_r,
    input wire m_swap,
    input wire h_valid,h_sop,h_eop,h_abort,
    input wire [7:0] h_byte,
    output wire h_ready,
    output wire tx_en,output wire [7:0] octet,
    output wire fault,
    output wire [31:0] live_packets,still_packets,parity_packets,cut_packets,frames,
    output wire [31:0] live_commits,live_rejects,live_discards,
    output wire [AW:0] live_peak,
    output wire parity_pending,parity_complete
);
    wire live_pause,still_pause,live_en,still_en;
    wire [7:0] live_octet,still_octet;
    wire rx_bad,tx_bad,failed,rejected;
    reg local_fault;
    (* ASYNC_REG="TRUE" *) reg [1:0] fail_tx;
    (* ASYNC_REG="TRUE" *) reg [1:0] carrier;
    reg was_link;
    always @(posedge clk)begin
        if(rst)local_fault<=0;
        else if(m_abort || h_abort || rx_bad || failed || live_rejects!=0)local_fault<=1;
    end
    always @(posedge tx)begin
        if(trst)begin fail_tx<=0;carrier<=0;was_link<=0;end
        else begin
            fail_tx<={fail_tx[0],local_fault};
            carrier<={carrier[0],link};
            was_link<=carrier[1];
        end
    end
    wire stop_now;
    wire live_armed,q_ready,s_ready;
    reg session_started,repair_enabled,admit_tx;
    (* ASYNC_REG="TRUE" *) reg [1:0] permit;
    // Freeze a single agreement for both producers and the mux. If the
    // negotiated mode changes, cancel this session before forwarding more.
    wire requested=ALLOW_OLX1 && negotiated;
    wire changed=session_started && requested!=repair_enabled;
    wire enabled=permit[1] && !rst && !local_fault && !rx_bad && !failed;
    assign m_ready=enabled && q_ready;
    assign h_ready=enabled && s_ready;
    assign input_enabled=enabled;
    always @(posedge clk)begin
        if(rst)permit<=0;
        else permit<={permit[0],admit_tx};
    end
    always @(posedge tx)begin
        if(trst)begin session_started<=0;repair_enabled<=0;admit_tx<=0;end
        else begin
            if(!session_started && live_armed && !fault && !stop_now)begin
                session_started<=1;
                repair_enabled<=requested;
            end
            admit_tx<=session_started && live_armed && !fault && !stop_now;
        end
    end
    assign stop_now=cancel || changed || tx_bad || rejected || fail_tx[1] ||
                    (was_link && !carrier[1]) || live_discards!=0;
    olx1_live_queue_v20 #(.AW(AW),.SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),
        .SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(PORT)) live(
        .clk(clk),.rst(rst),.m_valid(enabled && m_valid),.m_sof(m_sof),.m_eol(m_eol),
        .m_still(1'b0),.m_ready(q_ready),.live_armed(live_armed),.m_raw_l(m_pixel[7:0]),.m_raw_r(m_pixel[15:8]),
        .m_rect_l(m_pixel[23:16]),.m_rect_r(m_pixel[31:24]),.m_q6(m_pixel[47:32]),
        .m_conf(m_pixel[55:48]),.m_refined(m_pixel[55]),.m_frame_id(m_frame_id),
        .m_calib_id(m_calib_id),.m_cfg_epoch(m_cfg_epoch),.m_session_id(m_session_id),
        .m_timestamp(m_timestamp),.m_dt_cyc(m_dt_cyc),.m_line_l(m_line_l),.m_line_r(m_line_r),
        .m_swap(m_swap),.m_commit(enabled && m_commit),.m_abort(m_abort),.m_commit_ticks(m_commit_ticks),
        .active(),.complete(),.failed(failed),.commits(live_commits),.rejects(live_rejects),
        .overruns(),.tx(tx),.trst(trst),.link(link),.tx_pause(live_pause),
        .tx_en(live_en),.octet(live_octet),.tx_packets(),.tx_discards(live_discards),
        .peak_slots(live_peak),.repair_enabled(repair_enabled),.tx_abort(stop_now || fault),
        .parity_active(),.parity_rejected(rejected),
        .parity_pending(parity_pending),.parity_complete(parity_complete));
    ohx1_tx_v20 #(.SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),.SRC_IP(SRC_IP),
        .DST_IP(DST_IP),.PORT(PORT)) history(
        .clk(clk),.rst(rst),.abort(h_abort),.valid(enabled && h_valid),.sop(h_sop),
        .eop(h_eop),.value(h_byte),.ready(s_ready),.rx_fault(rx_bad),
        .tx(tx),.trst(trst),.link(link),.tx_pause(still_pause),.tx_en(still_en),
        .octet(still_octet),.tx_fault(tx_bad),.packets());
    olx1_mux_v20 #(.PORT(PORT)) mux(
        .tx(tx),.trst(trst),.abort(stop_now),.repair_enabled(repair_enabled),
        .live_en(live_en),.still_en(still_en),.live_octet(live_octet),
        .still_octet(still_octet),.live_pause(live_pause),.still_pause(still_pause),
        .tx_en(tx_en),.octet(octet),.fault(fault),.live_packets(live_packets),
        .still_packets(still_packets),.parity_packets(parity_packets),
        .cut_packets(cut_packets),.frames(frames),.frame_stills(),.credit());
endmodule
