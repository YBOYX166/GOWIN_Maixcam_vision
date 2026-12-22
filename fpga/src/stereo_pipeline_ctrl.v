// =====================================================================
// stereo_pipeline_ctrl —— 全 FPGA 端双目视觉管线总控
//
// 处理流程（每次两路新帧到达时触发）：
//   1) S_RECT_A : 左目校正 Raw A -> Rect A (48000 / 60000)
//   2) S_RECT_B : 右目校正 Raw B -> Rect B (72000 / 84000)，实时叠加自动校准偏移与滚转
//   3) S_CAL    : 自动基线/极线校准（开机未锁定时 / KEY1 重校准 / 每 32 帧巡检）
//   4) S_DEPTH  : 近距离 10-50cm 2D 3x5 Census 立体匹配 + 伪热力图 -> Depth (96000 / 108000)
//   5) S_DONE   : 翻转双 bank（proc_bank / proc_ready），供 LCD 无撕裂切换
//
// 默认单应矩阵为单位阵，避免旧支架静态外参引入错误扭曲；
// 实际竖直错位 (±32 px) 与滚转角 (±5.6°) 由 auto_epipolar_cal 实时对齐。
// =====================================================================
`timescale 1ns / 1ps

module stereo_pipeline_ctrl #(
    parameter [9:0]  IMG_W        = 10'd400,
    parameter [9:0]  IMG_H        = 10'd480,
    parameter [9:0]  LINE_BEATS   = 10'd25,
    parameter        USE_CORE_V2  = 1,
    parameter [28:0] FRAME_BEATS  = 29'd12000,
    parameter [28:0] RAW_A_BASE   = 29'd0,
    parameter [28:0] RAW_B_BASE   = 29'd24000,
    parameter [28:0] RECT_A_BASE  = 29'd48000,
    parameter [28:0] RECT_B_BASE  = 29'd72000,
    parameter [28:0] DEPTH_BASE   = 29'd96000,
    // 默认单位单应矩阵（由 auto_epipolar_cal 根据实拍画面实时收敛 dy 与 droll）
    parameter signed [27:0] LA00 = 28'sd4096,  LA01 = 28'sd0,    LA02 = 28'sd0,
    parameter signed [27:0] LA10 = 28'sd0,     LA11 = 28'sd4096, LA12 = 28'sd0,
    parameter signed [27:0] LA20 = 28'sd0,     LA21 = 28'sd0,    LA22 = 28'sd4096,
    parameter signed [27:0] RB00 = 28'sd4096,  RB01 = 28'sd0,    RB02 = 28'sd0,
    parameter signed [27:0] RB10 = 28'sd0,     RB11 = 28'sd4096, RB12 = 28'sd0,
    parameter signed [27:0] RB20 = 28'sd0,     RB21 = 28'sd0,    RB22 = 28'sd4096
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               frame_ready_a,
    input  wire               ready_bank_a,
    input  wire               frame_ready_b,
    input  wire               ready_bank_b,
    input  wire               recal_req,       // 手动触发重新自动校准（单拍脉冲）
    input  wire [1:0]         cmap_sel,        // 伪彩色方案 0:Turbo 1:Jet 2:Hot 3:Gray
    // 上位机串口完整双 3x3 单应矩阵注入（host_cal_en=1 时跳过片上 S_CAL，直接生效）
    input  wire               host_cal_en,
    input  wire               host_swap_lr,
    input  wire signed [27:0] host_la00, host_la01, host_la02,
    input  wire signed [27:0] host_la10, host_la11, host_la12,
    input  wire signed [27:0] host_la20, host_la21, host_la22,
    input  wire signed [27:0] host_rb00, host_rb01, host_rb02,
    input  wire signed [27:0] host_rb10, host_rb11, host_rb12,
    input  wire signed [27:0] host_rb20, host_rb21, host_rb22,

    // 共享后台 DDR3 读口
    output wire               rd_req,
    output wire [28:0]        rd_addr,
    input  wire [255:0]       rd_data,
    input  wire               rd_valid,
    input  wire               rd_ack,

    // 共享后台 DDR3 写口
    output wire               wr_req,
    output wire [28:0]        wr_addr,
    output wire [255:0]       wr_data,
    input  wire               wr_ack,

    // 输出状态（ddr_clk 域）
    output reg                busy,
    output reg                proc_ready,      // 至少完成一帧校正+深度
    output reg                proc_bank,       // 最近完成的处理结果所在 bank
    output wire               cal_locked,      // 自动极线校准已锁定
    output wire signed [19:0] cal_dy_q12,
    output wire signed [15:0] cal_droll_q12,
    output wire signed [4:0]  cal_dy_left,
    output wire signed [4:0]  cal_dy_right,
    output wire [7:0]         invalid_pct,     // 深度图无效点比例 0..100 (%)
    output wire [7:0]         dbg_state        // 调试：{st[2:0], busy, have_seen_pair, recal_latched, frame_cnt[1:0]}
);
    localparam [2:0] S_IDLE   = 3'd0,
                     S_RECT_A = 3'd1,
                     S_RECT_B = 3'd2,
                     S_CAL    = 3'd3,
                     S_DEPTH  = 3'd4;

    reg [2:0] st;
    reg       start_ra, start_rb, start_cal, start_dep;
    reg       src_bank_a, src_bank_b;
    reg       last_bank_a, last_bank_b;
    reg       have_seen_pair;
    reg       dst_bank;
    reg [4:0] frame_cnt;       // 每 32 帧做一次低频漂移巡检
    reg       recal_latched;

    wire [28:0] src_a = RAW_A_BASE  + (src_bank_a ? FRAME_BEATS : 29'd0);
    wire [28:0] src_b = RAW_B_BASE  + (src_bank_b ? FRAME_BEATS : 29'd0);
    wire [28:0] dst_a = RECT_A_BASE + (dst_bank   ? FRAME_BEATS : 29'd0);
    wire [28:0] dst_b = RECT_B_BASE + (dst_bank   ? FRAME_BEATS : 29'd0);
    wire [28:0] dst_d = DEPTH_BASE  + (dst_bank   ? FRAME_BEATS : 29'd0);

    // ---- 子模块信号 ----
    wire        ra_rd_req, rb_rd_req, cal_rd_req, dep_rd_req;
    wire [28:0] ra_rd_addr, rb_rd_addr, cal_rd_addr, dep_rd_addr;
    wire        ra_wr_req, rb_wr_req, dep_wr_req;
    wire [28:0] ra_wr_addr, rb_wr_addr, dep_wr_addr;
    wire [255:0] ra_wr_data, rb_wr_data, dep_wr_data;
    wire        ra_done, rb_done, cal_done, dep_done;

    // 读口多路复用
    assign rd_req  = (st == S_RECT_A) ? ra_rd_req  :
                     (st == S_RECT_B) ? rb_rd_req  :
                     (st == S_CAL)    ? cal_rd_req :
                     (st == S_DEPTH)  ? dep_rd_req : 1'b0;
    assign rd_addr = (st == S_RECT_A) ? ra_rd_addr  :
                     (st == S_RECT_B) ? rb_rd_addr  :
                     (st == S_CAL)    ? cal_rd_addr : dep_rd_addr;

    // 写口多路复用
    assign wr_req  = (st == S_RECT_A) ? ra_wr_req  :
                     (st == S_RECT_B) ? rb_wr_req  :
                     (st == S_DEPTH)  ? dep_wr_req : 1'b0;
    assign wr_addr = (st == S_RECT_A) ? ra_wr_addr :
                     (st == S_RECT_B) ? rb_wr_addr : dep_wr_addr;
    assign wr_data = (st == S_RECT_A) ? ra_wr_data :
                     (st == S_RECT_B) ? rb_wr_data : dep_wr_data;

    wire signed [19:0] auto_dy_q12;
    wire signed [15:0] auto_droll_q12;
    wire               auto_cal_locked;
    assign cal_dy_q12    = host_cal_en ? 20'sd0 : auto_dy_q12;
    assign cal_droll_q12 = host_cal_en ? 16'sd0 : auto_droll_q12;
    assign cal_locked    = host_cal_en ? 1'b1   : auto_cal_locked;

    // ---- A 路校正引擎（host_cal_en=1 时使用上位机完整 3x3 逆单应矩阵） ----
    rectify_eng #(
        .IMG_W(IMG_W), .IMG_H(IMG_H), .LINE_BEATS(LINE_BEATS)
    ) u_rect_a (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start_ra),
        .src_base  (src_a),
        .dst_base  (dst_a),
        .h00       (host_cal_en ? host_la00 : LA00),
        .h01       (host_cal_en ? host_la01 : LA01),
        .h02       (host_cal_en ? host_la02 : LA02),
        .h10       (host_cal_en ? host_la10 : LA10),
        .h11       (host_cal_en ? host_la11 : LA11),
        .h12       (host_cal_en ? host_la12 : LA12),
        .h20       (host_cal_en ? host_la20 : LA20),
        .h21       (host_cal_en ? host_la21 : LA21),
        .h22       (host_cal_en ? host_la22 : LA22),
        .dy_q12    (20'sd0),
        .droll_q12 (16'sd0),
        .busy      (),
        .done      (ra_done),
        .rd_req    (ra_rd_req),
        .rd_addr   (ra_rd_addr),
        .rd_data   (rd_data),
        .rd_valid  (rd_valid && (st == S_RECT_A)),
        .rd_ack    (rd_ack   && (st == S_RECT_A)),
        .wr_req    (ra_wr_req),
        .wr_addr   (ra_wr_addr),
        .wr_data   (ra_wr_data),
        .wr_ack    (wr_ack   && (st == S_RECT_A))
    );

    // ---- B 路校正引擎（host_cal_en=1 时用上位机完整 3x3 矩阵，否则用片上自动校准） ----
    rectify_eng #(
        .IMG_W(IMG_W), .IMG_H(IMG_H), .LINE_BEATS(LINE_BEATS)
    ) u_rect_b (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (start_rb),
        .src_base  (src_b),
        .dst_base  (dst_b),
        .h00       (host_cal_en ? host_rb00 : RB00),
        .h01       (host_cal_en ? host_rb01 : RB01),
        .h02       (host_cal_en ? host_rb02 : RB02),
        .h10       (host_cal_en ? host_rb10 : RB10),
        .h11       (host_cal_en ? host_rb11 : RB11),
        .h12       (host_cal_en ? host_rb12 : RB12),
        .h20       (host_cal_en ? host_rb20 : RB20),
        .h21       (host_cal_en ? host_rb21 : RB21),
        .h22       (host_cal_en ? host_rb22 : RB22),
        .dy_q12    (cal_dy_q12),
        .droll_q12 (cal_droll_q12),
        .busy      (),
        .done      (rb_done),
        .rd_req    (rb_rd_req),
        .rd_addr   (rb_rd_addr),
        .rd_data   (rd_data),
        .rd_valid  (rd_valid && (st == S_RECT_B)),
        .rd_ack    (rd_ack   && (st == S_RECT_B)),
        .wr_req    (rb_wr_req),
        .wr_addr   (rb_wr_addr),
        .wr_data   (rb_wr_data),
        .wr_ack    (wr_ack   && (st == S_RECT_B))
    );

    // ---- 自动基线/极线校准引擎（host_cal_en=1 时旁路，完全由上位机标定接管） ----
    auto_epipolar_cal #(
        .IMG_W(IMG_W), .IMG_H(IMG_H), .LINE_BEATS(LINE_BEATS)
    ) u_cal (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (start_cal),
        .recal_req     (recal_req),
        .rect_a_base   (dst_a),
        .rect_b_base   (dst_b),
        .rd_req        (cal_rd_req),
        .rd_addr       (cal_rd_addr),
        .rd_data       (rd_data),
        .rd_valid      (rd_valid && (st == S_CAL)),
        .rd_ack        (rd_ack   && (st == S_CAL)),
        .busy          (),
        .done          (cal_done),
        .cal_dy_q12    (auto_dy_q12),
        .cal_droll_q12 (auto_droll_q12),
        .last_dy_left  (cal_dy_left),
        .last_dy_right (cal_dy_right),
        .cal_locked    (auto_cal_locked)
    );

    // ---- 立体匹配 + 伪热力图引擎（USE_CORE_V2=1 启用 v2.2 5-path+LRC，0 回退旧核 v1） ----
    // 注：
    //   - stereo_depth_eng (v1) 原生按 x_B = x_A + d（B=左目, A=右目, swap_lr=1）搜索；
    //   - stereo_core_v2   (v2) 原生按左目坐标 x_R = x_L - d（rect_a=左目, rect_b=右目）搜索。
    wire depth_swap = host_cal_en && (!host_swap_lr);
    generate
        if (USE_CORE_V2) begin : gen_core_v2
            stereo_core_v2 #(
                .IMG_W(IMG_W), .IMG_H(IMG_H), .LINE_BEATS(LINE_BEATS)
            ) u_depth (
                .clk         (clk),
                .rst_n       (rst_n),
                .start       (start_dep),
                .rect_a_base (depth_swap ? dst_a : dst_b), // 左目 Rect L
                .rect_b_base (depth_swap ? dst_b : dst_a), // 右目 Rect R
                .depth_base  (dst_d),
                .cmap_sel    (cmap_sel),
                .busy        (),
                .done        (dep_done),
                .invalid_pct (invalid_pct),
                .rd_req      (dep_rd_req),
                .rd_addr     (dep_rd_addr),
                .rd_data     (rd_data),
                .rd_valid    (rd_valid && (st == S_DEPTH)),
                .rd_ack      (rd_ack   && (st == S_DEPTH)),
                .wr_req      (dep_wr_req),
                .wr_addr     (dep_wr_addr),
                .wr_data     (dep_wr_data),
                .wr_ack      (wr_ack   && (st == S_DEPTH))
            );
        end else begin : gen_core_v1
            stereo_depth_eng #(
                .IMG_W(IMG_W), .IMG_H(IMG_H), .LINE_BEATS(LINE_BEATS)
            ) u_depth (
                .clk         (clk),
                .rst_n       (rst_n),
                .start       (start_dep),
                .rect_a_base (depth_swap ? dst_b : dst_a),
                .rect_b_base (depth_swap ? dst_a : dst_b),
                .depth_base  (dst_d),
                .cmap_sel    (cmap_sel),
                .busy        (),
                .done        (dep_done),
                .invalid_pct (invalid_pct),
                .rd_req      (dep_rd_req),
                .rd_addr     (dep_rd_addr),
                .rd_data     (rd_data),
                .rd_valid    (rd_valid && (st == S_DEPTH)),
                .rd_ack      (rd_ack   && (st == S_DEPTH)),
                .wr_req      (dep_wr_req),
                .wr_addr     (dep_wr_addr),
                .wr_data     (dep_wr_data),
                .wr_ack      (wr_ack   && (st == S_DEPTH))
            );
        end
    endgenerate

    wire new_pair = frame_ready_a && frame_ready_b &&
                    (!have_seen_pair || (ready_bank_a != last_bank_a) || (ready_bank_b != last_bank_b));
    wire need_cal = (!host_cal_en) && ((!auto_cal_locked) || recal_latched || (frame_cnt == 5'd0));

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE;
            start_ra <= 1'b0; start_rb <= 1'b0; start_cal <= 1'b0; start_dep <= 1'b0;
            src_bank_a <= 1'b0; src_bank_b <= 1'b0;
            last_bank_a <= 1'b0; last_bank_b <= 1'b0;
            have_seen_pair <= 1'b0;
            dst_bank <= 1'b0;
            frame_cnt <= 5'd0;
            recal_latched <= 1'b0;
            busy <= 1'b0;
            proc_ready <= 1'b0;
            proc_bank <= 1'b0;
        end else begin
            start_ra  <= 1'b0;
            start_rb  <= 1'b0;
            start_cal <= 1'b0;
            start_dep <= 1'b0;

            if (recal_req)
                recal_latched <= 1'b1;

            case (st)
                S_IDLE: begin
                    busy <= 1'b0;
                    if (new_pair) begin
                        src_bank_a     <= ready_bank_a;
                        src_bank_b     <= ready_bank_b;
                        last_bank_a    <= ready_bank_a;
                        last_bank_b    <= ready_bank_b;
                        have_seen_pair <= 1'b1;
                        start_ra       <= 1'b1;
                        busy           <= 1'b1;
                        st             <= S_RECT_A;
                    end
                end

                S_RECT_A: begin
                    if (ra_done) begin
                        start_rb <= 1'b1;
                        st       <= S_RECT_B;
                    end
                end

                S_RECT_B: begin
                    if (rb_done) begin
                        if (need_cal) begin
                            recal_latched <= 1'b0;
                            start_cal     <= 1'b1;
                            st            <= S_CAL;
                        end else begin
                            start_dep     <= 1'b1;
                            st            <= S_DEPTH;
                        end
                    end
                end

                S_CAL: begin
                    if (cal_done) begin
                        start_dep <= 1'b1;
                        st        <= S_DEPTH;
                    end
                end

                S_DEPTH: begin
                    if (dep_done) begin
                        proc_bank  <= dst_bank;
                        proc_ready <= 1'b1;
                        dst_bank   <= ~dst_bank;
                        frame_cnt  <= frame_cnt + 1'b1;
                        busy       <= 1'b0;
                        st         <= S_IDLE;
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end

    assign dbg_state = {st[2:0], busy, have_seen_pair, recal_latched, frame_cnt[1:0]};
endmodule
