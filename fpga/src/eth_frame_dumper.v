// =====================================================================
// eth_frame_dumper —— DDR3 空闲时抓取双目原始视频 + 校正/深度图经千兆网口发往电脑
//   - 100MHz ddr_clk 域：仅在 !stereo_busy 时借用 bg_rd_* 读口，按行读 25 拍 (800B)
//     写入 1 块双时钟 BSRAM (line_buf[0:1023])，2-FF 翻转握手交由 125MHz eth_udp_tx 发送
//   - 每帧按顺序发送（原始采集视频优先，确保上电出图即可在电脑端实时接收与录制）：
//       stream 3: Raw A  (0     / 12000, 读 disp_bank_a，零撕裂)
//       stream 4: Raw B  (24000 / 36000, 读 disp_bank_b，零撕裂)
//     若 proc_ready == 1，继续发送 FPGA 内部处理结果用于对比：
//       stream 0: Rect A (48000 / 60000)
//       stream 1: Rect B (72000 / 84000)
//       stream 2: Depth  (96000 / 108000)
//   - 全移位解包 (beat_cap[7:0])，无 256:8 大 MUX，100MHz / 125MHz 零违例
// =====================================================================
`timescale 1ns / 1ps
module eth_frame_dumper #(
    parameter [9:0]  IMG_H       = 10'd480,
    parameter [9:0]  LINE_BEATS  = 10'd25,
    parameter [28:0] FRAME_BEATS = 29'd12000,
    parameter [28:0] RAW_A_BASE  = 29'd0,
    parameter [28:0] RAW_B_BASE  = 29'd24000,
    parameter [28:0] RECT_A_BASE = 29'd48000,
    parameter [28:0] RECT_B_BASE = 29'd72000,
    parameter [28:0] DEPTH_BASE  = 29'd96000,
    parameter [25:0] REFRESH_MAX = 26'd50_000_000  // ~0.5s 兜底刷新间隔
)(
    // 100MHz DDR 时钟域
    input  wire         ddr_clk,
    input  wire         ddr_rst_n,
    input  wire         frame_ready_a,
    input  wire         frame_ready_b,
    input  wire         disp_bank_a,
    input  wire         disp_bank_b,
    input  wire         proc_ready,
    input  wire         proc_bank,
    input  wire         cal_locked,
    input  wire         host_cal_en,
    input  wire         host_swap_lr,
    input  wire         host_cal_seq_bit,
    input  wire         stereo_busy,

    output reg          rd_req,
    output reg  [28:0]  rd_addr,
    input  wire [255:0] rd_data,
    input  wire         rd_valid,
    input  wire         rd_ack,
    output wire         active,

    // 125MHz 以太网时钟域（直连 eth_udp_tx）
    input  wire         eth_clk,
    input  wire         eth_rst_n,
    output reg          img_req,
    output reg  [15:0]  img_frame_id,
    output reg  [7:0]   img_stream_id,
    output reg  [7:0]   img_flags,
    output reg  [15:0]  img_row_y,
    input  wire [9:0]   img_rd_addr,
    output reg  [7:0]   img_rd_data,
    input  wire         img_done
);
    // 1 块 1024x8 伪双口跨时钟域 BSRAM（ddr_clk 写，eth_clk 读）
    (* syn_ramstyle = "block_ram" *) reg [7:0] line_buf [0:1023];

    reg        wr_en;
    reg [9:0]  wr_addr;
    reg [7:0]  wr_data;

    always @(posedge ddr_clk) begin
        if (wr_en) line_buf[wr_addr] <= wr_data;
    end

    always @(posedge eth_clk) begin
        img_rd_data <= line_buf[img_rd_addr];
    end

    // ---------------- 跨时钟域 2-FF 翻转握手 ----------------
    reg        req_tog_ddr;
    reg [15:0] meta_fid_ddr, meta_rowy_ddr;
    reg [7:0]  meta_sid_ddr, meta_flg_ddr;

    reg        ack_tog_eth;
    reg [1:0]  ack_sync_ddr;
    always @(posedge ddr_clk or negedge ddr_rst_n) begin
        if (!ddr_rst_n) ack_sync_ddr <= 2'b00;
        else            ack_sync_ddr <= {ack_sync_ddr[0], ack_tog_eth};
    end
    wire ack_synced_ddr = ack_sync_ddr[1];

    reg [1:0]  req_sync_eth;
    always @(posedge eth_clk or negedge eth_rst_n) begin
        if (!eth_rst_n) begin
            req_sync_eth  <= 2'b00;
            ack_tog_eth   <= 1'b0;
            img_req       <= 1'b0;
            img_frame_id  <= 16'd0;
            img_stream_id <= 8'd0;
            img_flags     <= 8'd0;
            img_row_y     <= 16'd0;
        end else begin
            req_sync_eth <= {req_sync_eth[0], req_tog_ddr};
            if (!img_req) begin
                if (req_sync_eth[1] != ack_tog_eth) begin
                    img_frame_id  <= meta_fid_ddr;
                    img_stream_id <= meta_sid_ddr;
                    img_flags     <= meta_flg_ddr;
                    img_row_y     <= meta_rowy_ddr;
                    img_req       <= 1'b1;
                end
            end else if (img_done) begin
                img_req     <= 1'b0;
                ack_tog_eth <= req_sync_eth[1];
            end
        end
    end

    // ---------------- 100MHz DDR3 行抓取状态机 ----------------
    localparam [2:0] D_IDLE    = 3'd0,
                     D_WAIT_BG = 3'd1,
                     D_RD_REQ  = 3'd2,
                     D_RD_WAIT = 3'd3,
                     D_UNPACK  = 3'd4,
                     D_SEND    = 3'd5;

    reg [2:0]   st;
    reg         last_bank_a, last_bank_b, last_proc_bank;
    reg         snap_bank_a, snap_bank_b, snap_proc_bank;
    reg         snap_proc_rdy, snap_locked;
    reg         have_sent;
    reg [25:0]  refresh_cnt;
    reg [15:0]  frame_id;
    reg [2:0]   stream_idx;      // 0:RawA(sid=3), 1:RawB(sid=4), 2:RectA(sid=0), 3:RectB(sid=1), 4:Depth(sid=2)
    reg [9:0]   row_y;
    reg [4:0]   beat;
    reg [4:0]   bidx;
    reg [255:0] beat_cap;
    reg [28:0]  row_base_beat;

    wire [7:0] cur_sid = (stream_idx == 3'd0) ? 8'd3 :
                         (stream_idx == 3'd1) ? 8'd4 :
                         (stream_idx == 3'd2) ? 8'd0 :
                         (stream_idx == 3'd3) ? 8'd1 : 8'd2;

    wire [28:0] cur_beat = row_base_beat + {24'd0, beat};
    wire        any_cam  = frame_ready_a | frame_ready_b;
    wire        new_trig = (!have_sent)
                         || (disp_bank_a != last_bank_a)
                         || (disp_bank_b != last_bank_b)
                         || (proc_ready && (proc_bank != last_proc_bank))
                         || (refresh_cnt >= REFRESH_MAX);

    assign active = (st == D_RD_REQ) || (st == D_RD_WAIT);

    always @(posedge ddr_clk or negedge ddr_rst_n) begin
        if (!ddr_rst_n) begin
            st             <= D_IDLE;
            rd_req         <= 1'b0;
            rd_addr        <= 29'd0;
            wr_en          <= 1'b0;
            wr_addr        <= 10'd0;
            wr_data        <= 8'd0;
            req_tog_ddr    <= 1'b0;
            meta_fid_ddr   <= 16'd0;
            meta_sid_ddr   <= 8'd0;
            meta_flg_ddr   <= 8'd0;
            meta_rowy_ddr  <= 16'd0;
            last_bank_a    <= 1'b0;
            last_bank_b    <= 1'b0;
            last_proc_bank <= 1'b0;
            snap_bank_a    <= 1'b0;
            snap_bank_b    <= 1'b0;
            snap_proc_bank <= 1'b0;
            snap_proc_rdy  <= 1'b0;
            snap_locked    <= 1'b0;
            have_sent      <= 1'b0;
            refresh_cnt    <= 26'd0;
            frame_id       <= 16'd0;
            stream_idx     <= 3'd0;
            row_y          <= 10'd0;
            beat           <= 5'd0;
            bidx           <= 5'd0;
            beat_cap       <= 256'd0;
            row_base_beat  <= 29'd0;
        end else begin
            wr_en <= 1'b0;
            case (st)
                D_IDLE: begin
                    rd_req <= 1'b0;
                    if (any_cam && !stereo_busy && new_trig) begin
                        snap_bank_a    <= disp_bank_a;
                        snap_bank_b    <= disp_bank_b;
                        snap_proc_bank <= proc_bank;
                        snap_proc_rdy  <= proc_ready;
                        snap_locked    <= cal_locked;
                        last_bank_a    <= disp_bank_a;
                        last_bank_b    <= disp_bank_b;
                        last_proc_bank <= proc_bank;
                        have_sent      <= 1'b1;
                        refresh_cnt    <= 26'd0;
                        frame_id       <= frame_id + 16'd1;
                        stream_idx     <= 3'd0;
                        row_y          <= 10'd0;
                        beat           <= 5'd0;
                        row_base_beat  <= RAW_A_BASE + (disp_bank_a ? FRAME_BEATS : 29'd0);
                        st             <= D_WAIT_BG;
                    end else if (any_cam && refresh_cnt < REFRESH_MAX) begin
                        refresh_cnt <= refresh_cnt + 26'd1;
                    end
                end

                D_WAIT_BG: begin
                    if (!stereo_busy) begin
                        st <= D_RD_REQ;
                    end
                end

                D_RD_REQ: begin
                    if (stereo_busy && !rd_req) begin
                        st <= D_WAIT_BG;
                    end else begin
                        rd_req  <= 1'b1;
                        rd_addr <= {cur_beat[25:0], 3'b000};
                        if (rd_ack) begin
                            rd_req <= 1'b0;
                            st     <= D_RD_WAIT;
                        end
                    end
                end

                D_RD_WAIT: begin
                    if (rd_valid) begin
                        beat_cap <= rd_data;
                        bidx     <= 5'd0;
                        st       <= D_UNPACK;
                    end
                end

                D_UNPACK: begin
                    wr_en    <= 1'b1;
                    wr_addr  <= {beat, bidx};             // beat*32 + bidx = 0..799
                    wr_data  <= beat_cap[7:0];
                    beat_cap <= {8'd0, beat_cap[255:8]};
                    if (bidx == 5'd31) begin
                        if (beat == LINE_BEATS[4:0] - 5'd1) begin
                            meta_fid_ddr  <= frame_id;
                            meta_sid_ddr  <= cur_sid;
                            meta_flg_ddr  <= {host_cal_seq_bit, host_swap_lr, host_cal_en, snap_proc_rdy, snap_bank_b, snap_bank_a, snap_locked, snap_proc_bank};
                            meta_rowy_ddr <= {6'd0, row_y};
                            req_tog_ddr   <= ~req_tog_ddr;
                            st            <= D_SEND;
                        end else begin
                            beat <= beat + 5'd1;
                            st   <= D_WAIT_BG;
                        end
                    end else begin
                        bidx <= bidx + 5'd1;
                    end
                end

                D_SEND: begin
                    if (ack_synced_ddr == req_tog_ddr) begin
                        beat <= 5'd0;
                        if (row_y == IMG_H - 10'd1) begin
                            row_y <= 10'd0;
                            if (stream_idx == 3'd0) begin
                                stream_idx    <= 3'd1;
                                row_base_beat <= RAW_B_BASE + (snap_bank_b ? FRAME_BEATS : 29'd0);
                                st            <= D_WAIT_BG;
                            end else if (stream_idx == 3'd1) begin
                                if (snap_proc_rdy) begin
                                    stream_idx    <= 3'd2;
                                    row_base_beat <= RECT_A_BASE + (snap_proc_bank ? FRAME_BEATS : 29'd0);
                                    st            <= D_WAIT_BG;
                                end else begin
                                    st <= D_IDLE;
                                end
                            end else if (stream_idx == 3'd2) begin
                                stream_idx    <= 3'd3;
                                row_base_beat <= RECT_B_BASE + (snap_proc_bank ? FRAME_BEATS : 29'd0);
                                st            <= D_WAIT_BG;
                            end else if (stream_idx == 3'd3) begin
                                stream_idx    <= 3'd4;
                                row_base_beat <= DEPTH_BASE + (snap_proc_bank ? FRAME_BEATS : 29'd0);
                                st            <= D_WAIT_BG;
                            end else begin
                                st <= D_IDLE;
                            end
                        end else begin
                            row_y         <= row_y + 10'd1;
                            row_base_beat <= row_base_beat + {19'd0, LINE_BEATS};
                            st            <= D_WAIT_BG;
                        end
                    end
                end

                default: st <= D_IDLE;
            endcase
        end
    end
endmodule
