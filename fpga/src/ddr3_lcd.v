// =====================================================================
// ddr3_lcd —— 800x480 RGB LCD 时序与多模式拼屏显示
//   ALIENTEK 4.3" (800x480): H_TOTAL=1056, V_TOTAL=525, DE: 216..1015 / 27..506
//   disp_mode (由 KEY0 循环切换):
//     2'd0 : 左 400 = 原始 A (0/12000)，    右 400 = 原始 B (24000/36000)
//     2'd1 : 左 400 = 校正 A (48000/60000)，右 400 = 校正 B (72000/84000)
//     2'd2 : 左 400 = 校正 A (48000/60000)，右 400 = 深度伪热力图 (96000/108000)
//   (若 proc_valid == 0，模式 1/2 自动安全回退显示原始 A/B)
//   输出 lcd_rd_busy 供仲裁器门控后台引擎，确保行填充不被打断。
// =====================================================================
`timescale 1ns / 1ps
module ddr3_lcd #(
    parameter TEST_FRAMES = 120, // 每幅约 2 秒，0 跳过强制首轮
    parameter H_ACTIVE = 800,
    parameter H_FP     = 40,
    parameter H_SYNC   = 128,
    parameter H_BP     = 88,
    parameter H_TOTAL  = 1056,
    parameter V_ACTIVE = 480,
    parameter V_FP     = 2,
    parameter V_SYNC   = 2,
    parameter V_BP     = 25,
    parameter V_TOTAL  = 525,
    parameter H_POL    = 0,
    parameter V_POL    = 0
) (
    input  wire         lcd_pclk,
    input  wire         lcd_rst_n,
    input  wire         ddr_clk,
    input  wire         ddr_rst_n,
    input  wire         frame_valid_a,
    input  wire         frame_valid_b,
    input  wire         disp_bank_a,
    input  wire         disp_bank_b,
    input  wire [1:0]   disp_mode,
    input  wire [1:0]   cmap_sel,
    input  wire         proc_valid,
    input  wire         proc_bank,
    input  wire         cal_locked,
    input  wire signed [7:0] cal_dy_px,
    input  wire [7:0]   invalid_pct,
    input  wire         init_calib,
    input  wire         ddr_clk_en,
    output reg          rd_req,
    output reg  [28:0]  rd_addr,
    input  wire [255:0] rd_data,
    input  wire         rd_valid,
    input  wire         rd_ack,
    output wire         lcd_rd_busy,
    output wire [23:0]  lcd_rgb,
    output wire         lcd_de,
    output wire         lcd_hs,
    output wire         lcd_vs,
    output wire         lcd_clk,
    output wire         frame_start
);
    localparam [28:0] FRAME_BEATS = 29'd12000;
    localparam [28:0] BASE_A      = 29'd0;
    localparam [28:0] BASE_B      = 29'd24000;
    localparam [28:0] RECT_A_BASE = 29'd48000;
    localparam [28:0] RECT_B_BASE = 29'd72000;
    localparam [28:0] DEPTH_BASE  = 29'd96000;
    localparam [9:0]  LINE_BEATS  = 10'd25;   // 400 px / 16 px per beat
    localparam [10:0] H_DATA_BEGIN = H_SYNC + H_BP;            // 216
    localparam [10:0] V_DATA_BEGIN = V_SYNC + V_BP;            // 27
    localparam [10:0] H_DATA_END   = H_SYNC + H_BP + H_ACTIVE; // 1016
    localparam [10:0] V_DATA_END   = V_SYNC + V_BP + V_ACTIVE; // 507

    reg [10:0] hcnt;
    reg [10:0] vcnt;
    always @(posedge lcd_pclk or negedge lcd_rst_n) begin
        if (!lcd_rst_n) begin hcnt <= 11'd0; vcnt <= 11'd0; end
        else if (hcnt == H_TOTAL - 1) begin
            hcnt <= 11'd0;
            vcnt <= (vcnt == V_TOTAL - 1) ? 11'd0 : vcnt + 1'b1;
        end else hcnt <= hcnt + 1'b1;
    end

    wire de = (hcnt >= H_DATA_BEGIN) && (hcnt < H_DATA_END) &&
              (vcnt >= V_DATA_BEGIN) && (vcnt < V_DATA_END);
    wire hs = (hcnt < H_SYNC);
    wire vs = (vcnt < V_SYNC);
    assign frame_start = (hcnt == H_TOTAL - 1) && (vcnt == V_TOTAL - 1);
    wire line_start = (hcnt == 11'd0) && (vcnt >= V_DATA_BEGIN) && (vcnt < V_DATA_END);

    wire [9:0]  src_h = hcnt - H_DATA_BEGIN;   // 0..799
    wire [10:0] src_v = vcnt - V_DATA_BEGIN;   // 0..479

    reg         lb_wr_en;
    reg  [9:0]  lb_wr_addr;
    reg  [15:0] lb_wr_data;
    wire        lb_sel;
    wire [9:0]  lb_rd_addr;
    wire [15:0] lb_rd_data;
    wire [15:0] lb_rd_data0, lb_rd_data1;
    wire        lb_rd_sel;
    assign lb_rd_addr = de ? src_h[9:0] : 10'd0;
    assign lb_rd_sel  = src_v[0];
    dpram_async #(.DATA_W(16), .ADDR_W(10), .DEPTH(1024)) u_lb0 (
        .wr_clk(ddr_clk), .wr_en(lb_wr_en && !lb_sel),
        .wr_addr(lb_wr_addr), .wr_data(lb_wr_data),
        .rd_clk(lcd_pclk), .rd_addr(lb_rd_addr), .rd_data(lb_rd_data0)
    );
    dpram_async #(.DATA_W(16), .ADDR_W(10), .DEPTH(1024)) u_lb1 (
        .wr_clk(ddr_clk), .wr_en(lb_wr_en && lb_sel),
        .wr_addr(lb_wr_addr), .wr_data(lb_wr_data),
        .rd_clk(lcd_pclk), .rd_addr(lb_rd_addr), .rd_data(lb_rd_data1)
    );
    assign lb_rd_data = lb_rd_sel ? lb_rd_data1 : lb_rd_data0;

    reg fs_tog, ls_tog;
    always @(posedge lcd_pclk or negedge lcd_rst_n) begin
        if (!lcd_rst_n) begin fs_tog <= 1'b0; ls_tog <= 1'b0; end
        else begin
            if (frame_start) fs_tog <= ~fs_tog;
            if (line_start)  ls_tog <= ~ls_tog;
        end
    end

    reg [2:0] fs_sync, ls_sync;
    reg       disp_a_s, disp_b_s, valid_a_s, valid_b_s;
    reg       proc_v_s, proc_b_s;
    reg [1:0] mode_s0, mode_s1;
    reg [1:0] da_sync, db_sync, va_sync, vb_sync, pv_sync, pb_sync;
    always @(posedge ddr_clk or negedge ddr_rst_n) begin
        if (!ddr_rst_n) begin
            fs_sync <= 3'b0; ls_sync <= 3'b0;
            da_sync <= 2'b0; db_sync <= 2'b0; va_sync <= 2'b0; vb_sync <= 2'b0;
            pv_sync <= 2'b0; pb_sync <= 2'b0;
            mode_s0 <= 2'd0; mode_s1 <= 2'd0;
            disp_a_s <= 1'b0; disp_b_s <= 1'b0; valid_a_s <= 1'b0; valid_b_s <= 1'b0;
            proc_v_s <= 1'b0; proc_b_s <= 1'b0;
        end else begin
            fs_sync <= {fs_sync[1:0], fs_tog};
            ls_sync <= {ls_sync[1:0], ls_tog};
            da_sync <= {da_sync[0], disp_bank_a};
            db_sync <= {db_sync[0], disp_bank_b};
            va_sync <= {va_sync[0], frame_valid_a};
            vb_sync <= {vb_sync[0], frame_valid_b};
            pv_sync <= {pv_sync[0], proc_valid};
            pb_sync <= {pb_sync[0], proc_bank};
            mode_s0 <= disp_mode;
            mode_s1 <= mode_s0;
            disp_a_s <= da_sync[1]; disp_b_s <= db_sync[1];
            valid_a_s <= va_sync[1]; valid_b_s <= vb_sync[1];
            proc_v_s <= pv_sync[1]; proc_b_s <= pb_sync[1];
        end
    end
    wire fs_edge = fs_sync[2] ^ fs_sync[1];
    wire ls_edge = ls_sync[2] ^ ls_sync[1];

    localparam S_IDLE=3'd0, S_RD=3'd1, S_WR=3'd2, S_WAIT=3'd3, S_CHECK=3'd4, S_FILL=3'd5;
    reg [2:0]  st;
    reg [9:0]  cur_line;
    reg [9:0]  next_line;
    reg [4:0]  beat;
    reg        half;          // 0 = left 400, 1 = right 400
    reg        wr_phase;
    reg [3:0]  wpix;
    reg [255:0] wr_data_cap;
    reg        rd_pending;
    reg [8:0]  fill_cnt;
    wire [9:0]  src_line = cur_line;

    // 仅当 proc_v_s 为 1 时才进入模式 1/2，否则回退原始双目图
    wire use_proc = proc_v_s && (mode_s1 != 2'd0);
    wire [28:0] base_left  = use_proc ? (RECT_A_BASE + (proc_b_s ? FRAME_BEATS : 29'd0))
                                      : (BASE_A      + (disp_a_s ? FRAME_BEATS : 29'd0));
    wire [28:0] base_right = use_proc ? (((mode_s1 == 2'd2) ? DEPTH_BASE : RECT_B_BASE)
                                         + (proc_b_s ? FRAME_BEATS : 29'd0))
                                      : (BASE_B      + (disp_b_s ? FRAME_BEATS : 29'd0));
    wire [28:0] base_cam   = half ? base_right : base_left;
    wire        half_valid = use_proc ? 1'b1 : (half ? valid_b_s : valid_a_s);

    // beat index -> 32-bit word address: BL8 burst = 8 words per 256-bit beat.
    wire [28:0] srcline_mul = (LINE_BEATS == 10'd25)
                              ? ({15'd0, src_line, 4'd0} + {16'd0, src_line, 3'd0} + {19'd0, src_line})
                              : ({19'd0, src_line} * {19'd0, LINE_BEATS});
    wire [28:0] this_beat = base_cam + srcline_mul + {19'd0, beat};
    wire [28:0] this_addr = {this_beat[25:0], 3'b000};
    wire [9:0]  lb_base = half ? 10'd400 : 10'd0;

    // 只要不在 S_IDLE，就告知仲裁器禁止放行后台视觉引擎访问 DDR
    assign lcd_rd_busy = (st != S_IDLE) || fs_edge || ls_edge;

    always @(posedge ddr_clk or negedge ddr_rst_n) begin
        if (!ddr_rst_n) begin
            st <= S_IDLE; rd_req <= 1'b0; rd_addr <= 29'd0; rd_pending <= 1'b0;
            cur_line <= 10'd0; next_line <= 10'd1; beat <= 5'd0; half <= 1'b0;
            wr_phase <= 1'b0; wpix <= 4'd0; wr_data_cap <= 256'd0;
            lb_wr_en <= 1'b0; lb_wr_addr <= 10'd0; lb_wr_data <= 16'd0; fill_cnt <= 9'd0;
        end else begin
            lb_wr_en <= 1'b0;
            if (!ddr_clk_en) begin
                st <= S_IDLE; rd_req <= 1'b0; rd_pending <= 1'b0; wr_phase <= 1'b0;
            end else begin
                case (st)
                    S_IDLE: begin
                        rd_req <= 1'b0; wr_phase <= 1'b0; beat <= 5'd0; half <= 1'b0;
                        if (fs_edge && (valid_a_s | valid_b_s | proc_v_s)) begin
                            cur_line <= 10'd0; next_line <= 10'd1; st <= S_CHECK;
                        end else if (ls_edge && (valid_a_s | valid_b_s | proc_v_s) && (next_line < V_ACTIVE)) begin
                            cur_line <= next_line; next_line <= next_line + 1'b1; st <= S_CHECK;
                        end
                    end
                    S_CHECK: begin
                        rd_req <= 1'b0; wr_phase <= 1'b0; beat <= 5'd0;
                        if (half_valid) st <= S_RD;
                        else begin fill_cnt <= 9'd0; st <= S_FILL; end
                    end
                    S_FILL: begin
                        lb_wr_en <= 1'b1; lb_wr_addr <= lb_base + {1'b0, fill_cnt}; lb_wr_data <= 16'd0;
                        if (fill_cnt == 9'd399) begin
                            if (half == 1'b0) begin half <= 1'b1; st <= S_CHECK; end
                            else st <= S_WAIT;
                        end else fill_cnt <= fill_cnt + 1'b1;
                    end
                    S_RD: begin
                        rd_addr <= this_addr; rd_req <= 1'b1;
                        if (rd_ack) begin rd_req <= 1'b0; rd_pending <= 1'b1; st <= S_WR; end
                    end
                    S_WR: begin
                        if (!wr_phase) begin
                            if (rd_valid) begin
                                rd_pending <= 1'b0; wr_data_cap <= rd_data; wr_phase <= 1'b1; wpix <= 4'd0;
                            end
                        end else begin
                            lb_wr_en   <= 1'b1;
                            lb_wr_addr <= lb_base + {beat[4:0], 4'b0} + {6'd0, wpix};
                            lb_wr_data <= wr_data_cap[{wpix, 4'b0} +: 16];
                            if (wpix == 4'd15) begin
                                wr_phase <= 1'b0;
                                if (beat == LINE_BEATS - 1) begin
                                    if (half == 1'b0) begin half <= 1'b1; st <= S_CHECK; end
                                    else st <= S_WAIT;
                                end else begin beat <= beat + 1'b1; st <= S_RD; end
                            end else wpix <= wpix + 1'b1;
                        end
                    end
                    S_WAIT: st <= S_IDLE;
                    default: st <= S_IDLE;
                endcase
            end
        end
    end
    assign lb_sel = cur_line[0];

    reg de_r, hs_r, vs_r;
    always @(posedge lcd_pclk or negedge lcd_rst_n) begin
        if (!lcd_rst_n) begin de_r <= 1'b0; hs_r <= 1'b1; vs_r <= 1'b1; end
        else begin
            de_r <= de;
            hs_r <= (H_POL ? hs : ~hs);
            vs_r <= (V_POL ? vs : ~vs);
        end
    end
    wire [4:0] r5 = lb_rd_data[15:11];
    wire [5:0] g6 = lb_rd_data[10:5];
    wire [4:0] b5 = lb_rd_data[4:0];
    wire [23:0] rgb888 = {{r5, r5[4:2]}, {g6, g6[5:4]}, {b5, b5[4:2]}};

    reg [15:0] dwell;
    reg [2:0] page;
    reg tested, video;
    always @(posedge lcd_pclk or negedge lcd_rst_n) begin
        if (!lcd_rst_n) begin
            dwell <= 0;
            page <= 0;
            tested <= 0;
            video <= 0;
        end else if (frame_start) begin
            if ((frame_valid_a | frame_valid_b) && (tested || TEST_FRAMES == 0 ||
                (page == 6 && dwell == TEST_FRAMES-1))) begin
                video <= 1;
                tested <= 1;
            end else begin
                video <= 0;
                if (TEST_FRAMES == 0 || dwell == TEST_FRAMES-1) begin
                    dwell <= 0;
                    if (page == 6) begin
                        page <= 0;
                        tested <= 1;
                    end else page <= page + 1'b1;
                end else dwell <= dwell + 1'b1;
            end
        end
    end

    wire [2:0] col = src_h < 100 ? 0 : src_h < 200 ? 1 :
                     src_h < 300 ? 2 : src_h < 400 ? 3 :
                     src_h < 500 ? 4 : src_h < 600 ? 5 : src_h < 700 ? 6 : 7;
    wire [7:0] gray = {col,col,col[2:1]};
    wire [7:0] bit_level = 8'h80 >> col;
    reg [23:0] test_rgb;
    always @(posedge lcd_pclk) begin
        case (page)
            0: test_rgb <= 24'hff0000;
            1: test_rgb <= 24'h00ff00;
            2: test_rgb <= 24'h0000ff;
            3: test_rgb <= 24'hffffff;
            4: test_rgb <= 24'h000000;
            5: test_rgb <= {3{gray}};
            default: test_rgb <= src_v < 160 ? {bit_level,16'd0} :
                                 src_v < 320 ? {8'd0,bit_level,8'd0} :
                                               {16'd0,bit_level};
        endcase
    end
    // 模式 1（校正 A+B 并排）叠加 4 条 1px 细绿水平极线参考线，直观验证左右对应点同行
    reg epipolar_line_r;
    always @(posedge lcd_pclk or negedge lcd_rst_n) begin
        if (!lcd_rst_n) epipolar_line_r <= 1'b0;
        else epipolar_line_r <= (disp_mode == 2'd1) && proc_valid &&
                                (src_v == 11'd96 || src_v == 11'd192 || src_v == 11'd288 || src_v == 11'd384);
    end
    wire [23:0] video_rgb = epipolar_line_r ? 24'h00ff00 : rgb888;
    wire        osd_en;
    wire [23:0] osd_rgb;
    lcd_osd u_osd (
        .lcd_pclk    (lcd_pclk),
        .lcd_rst_n   (lcd_rst_n),
        .src_h       (src_h),
        .src_v       (src_v),
        .disp_mode   (disp_mode),
        .cmap_sel    (cmap_sel),
        .proc_valid  (proc_valid),
        .cal_locked  (cal_locked),
        .cal_dy_px   (cal_dy_px),
        .invalid_pct (invalid_pct),
        .osd_en      (osd_en),
        .osd_rgb     (osd_rgb)
    );
    assign lcd_rgb = de_r ? (osd_en ? osd_rgb : (video ? video_rgb : test_rgb)) : 24'h000000;
    assign lcd_de  = de_r;
    assign lcd_hs  = hs_r;
    assign lcd_vs  = vs_r;
    assign lcd_clk = ~lcd_pclk;
endmodule
