// =====================================================================
// stereo_core_v2 —— v2.2 冻结版双目立体匹配核（纯整数定点，零 DSP 乘法器）
//   严格对齐 tools/fpga_depth_golden.py (commit 9a08a0d) 的 bit-exact 算法：
//     1) 2x 水平盒式均值降采样 (400 -> 200 列)，左目坐标系 x_R = x_L - d
//     2) 5x5 对称 16-bit Census 汉明距盒式聚合 (0..90)
//        + 3x3 水平梯度 |I(x+1)-I(x-1)| 绝对差 (0..36) -> 免疫双目自动曝光/白平衡差
//     3) 5 路径流式 SGM (L->R, T->B, TL->BR, TR->BL + 行内 R->L) + 边缘自适应 P2
//        - 平坦区强平滑 P2_FLAT=88，亮度边缘弱罚 P2_EDGE=20（1 比较器 + 1 选择器）
//     4) 比值唯一性校验 (sec - best > max(5, best >> UNIQ_SHIFT))
//        + 同遍免费维护右目最小代价表 (min_cost_r[x_R], best_d_r[x_R])
//        + 行尾 200 拍真 LRC 左右一致性校验 (|d_L - d_R| <= LRC_TOL)
//     5) 非补洞 3x3 掩膜中值 + 5/9 同值门控（中心为 0 永远输出纯黑 0，忠于原始黑边）
//     6) 32-bin 帧间自适应 P3..P97 拉伸 + Turbo RGB565 输出
//
//   设计约束（Gowin GW5AT-138 / BX72, ddr_clk_x1 = 100 MHz）：
//     - 单时钟域 (clk)，零新增时钟，零 IDDR，零 DSP 乘法器
//     - 与 stereo_depth_eng 接口完全兼容，可直接接入 stereo_pipeline_ctrl
// =====================================================================
`timescale 1ns / 1ps

module stereo_core_v2 #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [6:0] MAX_DISP_H = 7'd111,   // 半分辨最大视差索引 0..111 (112 档)
    parameter [7:0] SGM_P1     = 8'd10,
    parameter [7:0] SGM_P2_FLAT= 8'd88,
    parameter [7:0] SGM_P2_EDGE= 8'd20,
    parameter [7:0] EDGE_THR   = 8'd8,
    parameter [2:0] UNIQ_SHIFT = 3'd4,     // best >> 4 (6.25% 比值唯一性)
    parameter [3:0] LRC_TOL    = 4'd2,
    parameter [3:0] MIN_AGREE  = 4'd5,
    parameter [6:0] AGREE_DIFF = 7'd3
)(
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [28:0]  rect_a_base,       // 左目 Rect L 基址 (RGB565)
    input  wire [28:0]  rect_b_base,       // 右目 Rect R 基址 (RGB565)
    input  wire [28:0]  depth_base,        // 输出深度伪彩基址 (RGB565)
    input  wire [1:0]   cmap_sel,

    output reg          busy,
    output reg          done,
    output reg  [7:0]   invalid_pct,

    output reg          rd_req,
    output reg  [28:0]  rd_addr,
    input  wire [255:0] rd_data,
    input  wire         rd_valid,
    input  wire         rd_ack,

    output reg          wr_req,
    output reg  [28:0]  wr_addr,
    output reg  [255:0] wr_data,
    input  wire         wr_ack
);
    localparam integer W_H      = IMG_W >> 1;      // 200
    localparam integer D_CNT    = MAX_DISP_H + 1;  // 112
    localparam integer ROW_SIZE = W_H * D_CNT;     // 22400

    // ---------------- 1) 5 行旋转亮度 BSRAM (256x8) ----------------
    (* syn_ramstyle = "block_ram" *) reg [7:0] yl0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yl1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yl2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yl3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yl4 [0:255];

    (* syn_ramstyle = "block_ram" *) reg [7:0] yr0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yr1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yr2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yr3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yr4 [0:255];

    // ---------------- 2) 5 行旋转 16-bit Census (256x16) ----------------
    (* syn_ramstyle = "block_ram" *) reg [15:0] cl0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cl1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cl2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cl3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cl4 [0:255];

    (* syn_ramstyle = "block_ram" *) reg [15:0] cr0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cr1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cr2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cr3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cr4 [0:255];

    // ---------------- 3) 3 行旋转 6-bit 有符号水平梯度 x-Sobel ----------------
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxl0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxl1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxl2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxr0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxr1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxr2 [0:255];

    // ---------------- 4) 行内代价与 SGM 路径缓存 (BSRAM) ----------------
    (* syn_ramstyle = "block_ram" *) reg [6:0]  cost_row [0:ROW_SIZE-1]; // AD-Census (0..127)
    (* syn_ramstyle = "block_ram" *) reg [9:0]  s4_row   [0:ROW_SIZE-1]; // 前向 4 路径和 (0..1020)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  lv_buf   [0:ROW_SIZE-1]; // 上->下 (T->B)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldl_buf  [0:ROW_SIZE-1]; // 左上->右下 (TL->BR)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldr_buf  [0:ROW_SIZE-1]; // 右上->左下 (TR->BL)

    reg [7:0] lh_vec  [0:D_CNT-1]; // 左->右当前行向量
    reg [7:0] lhr_vec [0:D_CNT-1]; // 右->左当前行向量
    reg [7:0] lv_prev_vec  [0:D_CNT-1];
    reg [7:0] ldl_prev_vec [0:D_CNT-1];
    reg [7:0] ldr_prev_vec [0:D_CNT-1];

    reg [7:0] min_v_row  [0:W_H-1];
    reg [7:0] min_dl_row [0:W_H-1];
    reg [7:0] min_dr_row [0:W_H-1];
    reg [7:0] prev_yl_row [0:W_H-1];

    // ---------------- 5) LRC 行表与 3 行非补洞中值缓存 ----------------
    reg [6:0]  d_l_row    [0:W_H-1];
    reg [10:0] min_cost_r [0:W_H-1];
    reg [6:0]  best_d_r   [0:W_H-1];

    (* syn_ramstyle = "block_ram" *) reg [6:0] dl0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0] dl1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0] dl2 [0:255];
    reg [6:0] out_row [0:W_H-1];

    // ---------------- 6) 32-bin 帧间自适应 P3..P97 拉伸 ----------------
    reg [15:0] hist_bin [0:31];
    reg [15:0] hist_tot;
    reg [6:0]  str_lo, str_hi;

    // ---------------- 纯组合辅助函数 ----------------
    function [4:0] popcnt16;
        input [15:0] v;
        integer k;
        reg [4:0] s;
        begin
            s = 5'd0;
            for (k = 0; k < 16; k = k + 1)
                s = s + {4'd0, v[k]};
            popcnt16 = s;
        end
    endfunction

    function [7:0] rgb565_luma;
        input [15:0] p;
        reg [7:0] r8, g8, b8;
        reg [9:0] sum;
        begin
            r8  = {p[15:11], p[15:13]};
            g8  = {p[10:5],  p[10:9]};
            b8  = {p[4:0],   p[4:2]};
            sum = {2'd0, r8} + {1'd0, g8, 1'd0} + {2'd0, b8};
            rgb565_luma = sum[9:2];
        end
    endfunction

    function signed [5:0] clip_gx;
        input signed [9:0] dv;
        begin
            if (dv > 10'sd31)       clip_gx = 6'sd31;
            else if (dv < -10'sd31) clip_gx = -6'sd31;
            else                    clip_gx = dv[5:0];
        end
    endfunction

    function [5:0] abs6_diff;
        input signed [5:0] a;
        input signed [5:0] b;
        reg signed [6:0] df;
        begin
            df = $signed({a[5], a}) - $signed({b[5], b});
            abs6_diff = df[6] ? (~df[5:0] + 6'd1) : df[5:0];
        end
    endfunction

    function [7:0] abs8_diff;
        input [7:0] a;
        input [7:0] b;
        begin
            abs8_diff = (a >= b) ? (a - b) : (b - a);
        end
    endfunction

    function [7:0] sgm_update;
        input [7:0] ci;
        input [7:0] p_same;
        input [7:0] p_m1;
        input [7:0] p_p1;
        input [7:0] p_min;
        input [7:0] p2_eff;
        reg [8:0] c0, c1, c2, c3, m_ab, m_cd, m_best;
        reg [9:0] raw_l;
        begin
            c0 = {1'b0, p_same};
            c1 = {1'b0, p_m1} + {1'b0, SGM_P1};
            c2 = {1'b0, p_p1} + {1'b0, SGM_P1};
            c3 = {1'b0, p_min} + {1'b0, p2_eff};
            m_ab   = (c0 < c1) ? c0 : c1;
            m_cd   = (c2 < c3) ? c2 : c3;
            m_best = (m_ab < m_cd) ? m_ab : m_cd;
            raw_l  = {2'b0, ci} + {1'b0, m_best} - {2'b0, p_min};
            sgm_update = (raw_l > 10'd255) ? 8'd255 : raw_l[7:0];
        end
    endfunction

    // 4 套伪彩色 Turbo/Jet/Gray LUT（d==0 强制纯黑 0x0000）
    function [15:0] disp_to_rgb565;
        input [6:0] val;
        input [6:0] lo;
        input [6:0] hi;
        input [1:0] sel;
        reg [7:0] span;
        reg [7:0] num;
        reg [7:0] t;
        reg [4:0] r5, b5;
        reg [5:0] g6;
        begin
            if (val == 7'd0) begin
                disp_to_rgb565 = 16'h0000;
            end else begin
                span = (hi > lo) ? {1'b0, (hi - lo)} : 8'd1;
                if (val <= lo)      t = 8'd0;
                else if (val >= hi) t = 8'd255;
                else begin
                    num = {1'b0, (val - lo)};
                    // 整数分段近似归一化 (0..255)
                    t = (num * 8'd255) / span;
                end
                if (sel == 2'd3) begin
                    r5 = t[7:3]; g6 = t[7:2]; b5 = t[7:3];
                end else begin
                    // Turbo-like 近似：蓝(0) -> 青(64) -> 绿(128) -> 黄(192) -> 红(255)
                    case (t[7:6])
                        2'b00: begin
                            r5 = 5'd0;
                            g6 = t[5:0];
                            b5 = 5'd31;
                        end
                        2'b01: begin
                            r5 = 5'd0;
                            g6 = 6'd63;
                            b5 = 5'd31 - t[5:1];
                        end
                        2'b10: begin
                            r5 = t[5:1];
                            g6 = 6'd63;
                            b5 = 5'd0;
                        end
                        default: begin
                            r5 = 5'd31;
                            g6 = 6'd63 - t[5:0];
                            b5 = 5'd0;
                        end
                    endcase
                end
                disp_to_rgb565 = {r5, g6, b5};
            end
        end
    endfunction

    // 5 行旋转读取 helpers
    function [7:0] rd_yl;
        input [2:0] slot;
        input [7:0] x;
        begin
            case (slot)
                3'd0: rd_yl = yl0[x];
                3'd1: rd_yl = yl1[x];
                3'd2: rd_yl = yl2[x];
                3'd3: rd_yl = yl3[x];
                default: rd_yl = yl4[x];
            endcase
        end
    endfunction

    function [7:0] rd_yr;
        input [2:0] slot;
        input [7:0] x;
        begin
            case (slot)
                3'd0: rd_yr = yr0[x];
                3'd1: rd_yr = yr1[x];
                3'd2: rd_yr = yr2[x];
                3'd3: rd_yr = yr3[x];
                default: rd_yr = yr4[x];
            endcase
        end
    endfunction

    function [15:0] rd_cl;
        input [2:0] slot;
        input [7:0] x;
        begin
            case (slot)
                3'd0: rd_cl = cl0[x];
                3'd1: rd_cl = cl1[x];
                3'd2: rd_cl = cl2[x];
                3'd3: rd_cl = cl3[x];
                default: rd_cl = cl4[x];
            endcase
        end
    endfunction

    function [15:0] rd_cr;
        input [2:0] slot;
        input [7:0] x;
        begin
            case (slot)
                3'd0: rd_cr = cr0[x];
                3'd1: rd_cr = cr1[x];
                3'd2: rd_cr = cr2[x];
                3'd3: rd_cr = cr3[x];
                default: rd_cr = cr4[x];
            endcase
        end
    endfunction

    function signed [5:0] rd_gxl;
        input [1:0] slot;
        input [7:0] x;
        begin
            case (slot)
                2'd0: rd_gxl = gxl0[x];
                2'd1: rd_gxl = gxl1[x];
                default: rd_gxl = gxl2[x];
            endcase
        end
    endfunction

    function signed [5:0] rd_gxr;
        input [1:0] slot;
        input [7:0] x;
        begin
            case (slot)
                2'd0: rd_gxr = gxr0[x];
                2'd1: rd_gxr = gxr1[x];
                default: rd_gxr = gxr2[x];
            endcase
        end
    endfunction

    function [6:0] rd_dl;
        input [1:0] slot;
        input [7:0] x;
        begin
            case (slot)
                2'd0: rd_dl = dl0[x];
                2'd1: rd_dl = dl1[x];
                default: rd_dl = dl2[x];
            endcase
        end
    endfunction

    // 5 行环形槽位映射
    function [2:0] wrap5;
        input integer v;
        begin
            if (v >= 5)      wrap5 = v - 5;
            else if (v < 0)  wrap5 = v + 5;
            else             wrap5 = v[2:0];
        end
    endfunction

    function [1:0] wrap3;
        input integer v;
        begin
            if (v >= 3)      wrap3 = v - 3;
            else if (v < 0)  wrap3 = v + 3;
            else             wrap3 = v[1:0];
        end
    endfunction

    // ---------------- 主控状态机 ----------------
    localparam [4:0]
        S_IDLE       = 5'd0,
        S_RD_A_REQ   = 5'd1,
        S_RD_A_WAIT  = 5'd2,
        S_RD_B_REQ   = 5'd3,
        S_RD_B_WAIT  = 5'd4,
        S_PREP_FEAT  = 5'd5,
        S_COST_BUILD = 5'd6,
        S_SGM_FWD    = 5'd7,
        S_SGM_BWD    = 5'd8,
        S_LRC_CHK    = 5'd9,
        S_MED_FILTER = 5'd10,
        S_WR_REQ     = 5'd11,
        S_WR_ACK     = 5'd12,
        S_HIST_FIN   = 5'd13,
        S_DONE       = 5'd14;

    reg [4:0]  st;
    reg [9:0]  cur_y;
    reg [9:0]  out_y;
    reg [4:0]  beat_idx;
    reg [7:0]  x_idx;
    reg [6:0]  d_idx;
    reg [14:0] row_base_addr;
    reg [19:0] invalid_cnt;

    // 临时工作变量
    reg [7:0]  yl_tmp [0:W_H-1];
    reg [7:0]  yr_tmp [0:W_H-1];
    reg [15:0] cl_cen_row [0:W_H-1];
    reg [15:0] cr_cen_row [0:W_H-1];

    // SGM 单像素临时寄存器
    reg [7:0]  min_h_cur, min_hr_cur;
    reg [7:0]  next_min_v, next_min_dl, next_min_dr;
    reg [10:0] best_c_l, sec_c_l;
    reg [6:0]  best_d_l;

    // 直方图收尾变量
    reg [5:0]  hbin_i;
    reg [15:0] h_acc;
    reg [15:0] thr_lo_cnt, thr_hi_cnt;
    reg [6:0]  next_lo, next_hi;

    integer i, k, yy, dx, dy, xr_i;
    integer s_cen, s_gx, ad_c, cen_c;
    reg [2:0] sl0, sl1, sl2, sl3, sl4, s_c;
    reg [1:0] g0, g1, g2;
    reg [15:0] cword;
    reg [7:0]  yc_l, yc_r, yn_l, yn_r;
    reg [7:0]  p2_h, p2_v, p2_dl, p2_dr, p2_hr;
    reg [7:0]  ci_v, lh_n, lv_n, ldl_n, ldr_n, lhr_n;
    reg [10:0] scost_v, uniq_thr;
    reg [6:0]  med_c, med_n;
    reg [6:0]  mvals [0:8];
    reg [6:0]  mtmp;
    reg [3:0]  mcnt;
    reg [4:0]  w_beat;
    reg [255:0] wpack;
    reg [15:0]  pix_out;

    // 5 行环形槽索引 helper (基于 cur_y)
    wire [2:0] ymod5 = cur_y % 5;
    wire [1:0] ymod3 = cur_y % 3;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st          <= S_IDLE;
            busy        <= 1'b0;
            done        <= 1'b0;
            rd_req      <= 1'b0;
            rd_addr     <= 29'd0;
            wr_req      <= 1'b0;
            wr_addr     <= 29'd0;
            wr_data     <= 256'd0;
            cur_y       <= 10'd0;
            out_y       <= 10'd0;
            beat_idx    <= 5'd0;
            x_idx       <= 8'd0;
            d_idx       <= 7'd0;
            invalid_cnt <= 20'd0;
            invalid_pct <= 8'd0;
            str_lo      <= 7'd1;
            str_hi      <= 7'd64;
            hist_tot    <= 16'd0;
            for (i = 0; i < 32; i = i + 1) hist_bin[i] <= 16'd0;
        end else begin
            done <= 1'b0;
            case (st)
                S_IDLE: begin
                    busy   <= 1'b0;
                    rd_req <= 1'b0;
                    wr_req <= 1'b0;
                    if (start) begin
                        busy        <= 1'b1;
                        cur_y       <= 10'd0;
                        out_y       <= 10'd0;
                        beat_idx    <= 5'd0;
                        invalid_cnt <= 20'd0;
                        hist_tot    <= 16'd0;
                        for (i = 0; i < 32; i = i + 1) hist_bin[i] <= 16'd0;
                        // 清零行缓冲与 SGM 状态
                        for (i = 0; i < W_H; i = i + 1) begin
                            min_v_row[i]   <= 8'd0;
                            min_dl_row[i]  <= 8'd0;
                            min_dr_row[i]  <= 8'd0;
                            prev_yl_row[i] <= 8'd0;
                            d_l_row[i]     <= 7'd0;
                            out_row[i]     <= 7'd0;
                        end
                        st <= S_RD_A_REQ;
                    end
                end

                // ---- 读取左目 1 行 (25 beat x 16px = 400px -> 200 降采样) ----
                S_RD_A_REQ: begin
                    rd_req  <= 1'b1;
                    rd_addr <= rect_a_base + {10'd0, cur_y * LINE_BEATS + beat_idx, 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_A_WAIT;
                    end
                end

                S_RD_A_WAIT: begin
                    if (rd_valid) begin
                        for (i = 0; i < 8; i = i + 1) begin
                            yc_l = rgb565_luma(rd_data[i*32 +: 16]);
                            yn_l = rgb565_luma(rd_data[i*32+16 +: 16]);
                            yl_tmp[{beat_idx, i[2:0]}] <= ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                        end
                        if (beat_idx == LINE_BEATS - 1) begin
                            beat_idx <= 5'd0;
                            st       <= S_RD_B_REQ;
                        end else begin
                            beat_idx <= beat_idx + 5'd1;
                            st       <= S_RD_A_REQ;
                        end
                    end
                end

                // ---- 读取右目 1 行 (25 beat x 16px = 400px -> 200 降采样) ----
                S_RD_B_REQ: begin
                    rd_req  <= 1'b1;
                    rd_addr <= rect_b_base + {10'd0, cur_y * LINE_BEATS + beat_idx, 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_B_WAIT;
                    end
                end

                S_RD_B_WAIT: begin
                    if (rd_valid) begin
                        for (i = 0; i < 8; i = i + 1) begin
                            yc_r = rgb565_luma(rd_data[i*32 +: 16]);
                            yn_r = rgb565_luma(rd_data[i*32+16 +: 16]);
                            yr_tmp[{beat_idx, i[2:0]}] <= ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                        end
                        if (beat_idx == LINE_BEATS - 1) begin
                            beat_idx <= 5'd0;
                            st       <= S_PREP_FEAT;
                        end else begin
                            beat_idx <= beat_idx + 5'd1;
                            st       <= S_RD_B_REQ;
                        end
                    end
                end

                // ---- 写入旋转行缓存 + 计算 5x5 16-bit Census 与 6-bit 有符号水平梯度 ----
                S_PREP_FEAT: begin
                    // 写入当前亮度行到旋转槽
                    for (i = 0; i < W_H; i = i + 1) begin
                        case (ymod5)
                            3'd0: begin yl0[i] <= yl_tmp[i]; yr0[i] <= yr_tmp[i]; end
                            3'd1: begin yl1[i] <= yl_tmp[i]; yr1[i] <= yr_tmp[i]; end
                            3'd2: begin yl2[i] <= yl_tmp[i]; yr2[i] <= yr_tmp[i]; end
                            3'd3: begin yl3[i] <= yl_tmp[i]; yr3[i] <= yr_tmp[i]; end
                            default: begin yl4[i] <= yl_tmp[i]; yr4[i] <= yr_tmp[i]; end
                        endcase
                    end

                    // 计算水平梯度 gx (当行只需左右像素)
                    for (i = 0; i < W_H; i = i + 1) begin
                        if (i == 0 || i == W_H - 1) begin
                            case (ymod3)
                                2'd0: begin gxl0[i] <= 6'sd0; gxr0[i] <= 6'sd0; end
                                2'd1: begin gxl1[i] <= 6'sd0; gxr1[i] <= 6'sd0; end
                                default: begin gxl2[i] <= 6'sd0; gxr2[i] <= 6'sd0; end
                            endcase
                        end else begin
                            case (ymod3)
                                2'd0: begin
                                    gxl0[i] <= clip_gx($signed({2'b0, yl_tmp[i+1]}) - $signed({2'b0, yl_tmp[i-1]}));
                                    gxr0[i] <= clip_gx($signed({2'b0, yr_tmp[i+1]}) - $signed({2'b0, yr_tmp[i-1]}));
                                end
                                2'd1: begin
                                    gxl1[i] <= clip_gx($signed({2'b0, yl_tmp[i+1]}) - $signed({2'b0, yl_tmp[i-1]}));
                                    gxr1[i] <= clip_gx($signed({2'b0, yr_tmp[i+1]}) - $signed({2'b0, yr_tmp[i-1]}));
                                end
                                default: begin
                                    gxl2[i] <= clip_gx($signed({2'b0, yl_tmp[i+1]}) - $signed({2'b0, yl_tmp[i-1]}));
                                    gxr2[i] <= clip_gx($signed({2'b0, yr_tmp[i+1]}) - $signed({2'b0, yr_tmp[i-1]}));
                                end
                            endcase
                        end
                    end

                    // 对称 16-bit 5x5 Census（与 fpga_depth_golden.py census_5x5_16 完全同序）
                    // 对 cur_y >= 2 计算上一行中心 (cur_y - 2)
                    sl0 = wrap5(ymod5 - 4);
                    sl1 = wrap5(ymod5 - 3);
                    sl2 = wrap5(ymod5 - 2);
                    sl3 = wrap5(ymod5 - 1);
                    sl4 = ymod5;
                    for (i = 0; i < W_H; i = i + 1) begin
                        // 左目 16-bit Census (相对当前中心行 cur_y - 2)
                        cword = 16'd0;
                        if (i >= 2 && i < W_H - 2 && cur_y >= 4) begin
                            yc_l = rd_yl(sl2, i[7:0]);
                            cword[0]  = (rd_yl(sl0, i-2) < yc_l);
                            cword[1]  = (rd_yl(sl0, i)   < yc_l);
                            cword[2]  = (rd_yl(sl0, i+2) < yc_l);
                            cword[3]  = (rd_yl(sl1, i-1) < yc_l);
                            cword[4]  = (rd_yl(sl1, i)   < yc_l);
                            cword[5]  = (rd_yl(sl1, i+1) < yc_l);
                            cword[6]  = (rd_yl(sl2, i-2) < yc_l);
                            cword[7]  = (rd_yl(sl2, i-1) < yc_l);
                            cword[8]  = (rd_yl(sl2, i+1) < yc_l);
                            cword[9]  = (rd_yl(sl2, i+2) < yc_l);
                            cword[10] = (rd_yl(sl3, i-1) < yc_l);
                            cword[11] = (rd_yl(sl3, i)   < yc_l);
                            cword[12] = (rd_yl(sl3, i+1) < yc_l);
                            cword[13] = (rd_yl(sl4, i-2) < yc_l);
                            cword[14] = (rd_yl(sl4, i)   < yc_l);
                            cword[15] = (rd_yl(sl4, i+2) < yc_l);
                        end
                        case (sl2)
                            3'd0: cl0[i] <= cword;
                            3'd1: cl1[i] <= cword;
                            3'd2: cl2[i] <= cword;
                            3'd3: cl3[i] <= cword;
                            default: cl4[i] <= cword;
                        endcase

                        cword = 16'd0;
                        if (i >= 2 && i < W_H - 2 && cur_y >= 4) begin
                            yc_r = rd_yr(sl2, i[7:0]);
                            cword[0]  = (rd_yr(sl0, i-2) < yc_r);
                            cword[1]  = (rd_yr(sl0, i)   < yc_r);
                            cword[2]  = (rd_yr(sl0, i+2) < yc_r);
                            cword[3]  = (rd_yr(sl1, i-1) < yc_r);
                            cword[4]  = (rd_yr(sl1, i)   < yc_r);
                            cword[5]  = (rd_yr(sl1, i+1) < yc_r);
                            cword[6]  = (rd_yr(sl2, i-2) < yc_r);
                            cword[7]  = (rd_yr(sl2, i-1) < yc_r);
                            cword[8]  = (rd_yr(sl2, i+1) < yc_r);
                            cword[9]  = (rd_yr(sl2, i+2) < yc_r);
                            cword[10] = (rd_yr(sl3, i-1) < yc_r);
                            cword[11] = (rd_yr(sl3, i)   < yc_r);
                            cword[12] = (rd_yr(sl3, i+1) < yc_r);
                            cword[13] = (rd_yr(sl4, i-2) < yc_r);
                            cword[14] = (rd_yr(sl4, i)   < yc_r);
                            cword[15] = (rd_yr(sl4, i+2) < yc_r);
                        end
                        case (sl2)
                            3'd0: cr0[i] <= cword;
                            3'd1: cr1[i] <= cword;
                            3'd2: cr2[i] <= cword;
                            3'd3: cr3[i] <= cword;
                            default: cr4[i] <= cword;
                        endcase
                    end

                    x_idx <= 8'd0;
                    d_idx <= 7'd0;
                    st    <= S_COST_BUILD;
                end

                // ---- 1 像素/拍 构建 5x5 Census + 3x3 x-Sobel 梯度代价行 ----
                S_COST_BUILD: begin
                    row_base_addr = x_idx * D_CNT;
                    sl0 = 3'd0; sl1 = 3'd1; sl2 = 3'd2; sl3 = 3'd3; sl4 = 3'd4;
                    g0  = 2'd0; g1  = 2'd1; g2  = 2'd2;
                    for (k = 0; k < D_CNT; k = k + 1) begin
                        if (k > x_idx) begin
                            cost_row[row_base_addr + k] <= 7'd127;
                        end else begin
                            s_cen = 0;
                            for (dy = -2; dy <= 2; dy = dy + 1) begin
                                s_c = wrap5(ymod5 + dy);
                                for (dx = -2; dx <= 2; dx = dx + 1) begin
                                    if ((x_idx + dx >= 0) && (x_idx + dx < W_H) &&
                                        (x_idx - k + dx >= 0) && (x_idx - k + dx < W_H)) begin
                                        s_cen = s_cen + popcnt16(
                                            rd_cl(s_c, x_idx + dx) ^ rd_cr(s_c, x_idx - k + dx)
                                        );
                                    end
                                end
                            end
                            cen_c = (s_cen >> 2);
                            if (cen_c > 90) cen_c = 90;

                            s_gx = 0;
                            for (dy = -1; dy <= 1; dy = dy + 1) begin
                                g0 = wrap3(ymod3 + dy);
                                for (dx = -1; dx <= 1; dx = dx + 1) begin
                                    if ((x_idx + dx >= 0) && (x_idx + dx < W_H) &&
                                        (x_idx - k + dx >= 0) && (x_idx - k + dx < W_H)) begin
                                        s_gx = s_gx + abs6_diff(
                                            rd_gxl(g0, x_idx + dx), rd_gxr(g0, x_idx - k + dx)
                                        );
                                    end
                                end
                            end
                            ad_c = (s_gx >> 2);
                            if (ad_c > 36) ad_c = 36;

                            if (cen_c + ad_c > 127)
                                cost_row[row_base_addr + k] <= 7'd127;
                            else
                                cost_row[row_base_addr + k] <= cen_c[6:0] + ad_c[6:0];
                        end
                    end

                    if (x_idx == W_H - 1) begin
                        x_idx     <= 8'd0;
                        min_h_cur <= 8'd0;
                        st        <= S_SGM_FWD;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 前向 4 路径 SGM (L->R, T->B, TL->BR, TR->BL) + 边缘自适应 P2 ----
                S_SGM_FWD: begin
                    row_base_addr = x_idx * D_CNT;
                    // 边缘自适应 P2（零 DSP）
                    p2_h  = (x_idx > 0 && abs8_diff(yl_tmp[x_idx], yl_tmp[x_idx - 1]) >= EDGE_THR)
                            ? SGM_P2_EDGE : SGM_P2_FLAT;
                    p2_v  = (cur_y > 0 && abs8_diff(yl_tmp[x_idx], prev_yl_row[x_idx]) >= EDGE_THR)
                            ? SGM_P2_EDGE : SGM_P2_FLAT;
                    p2_dl = (cur_y > 0 && x_idx > 0 && abs8_diff(yl_tmp[x_idx], prev_yl_row[x_idx - 1]) >= EDGE_THR)
                            ? SGM_P2_EDGE : SGM_P2_FLAT;
                    p2_dr = (cur_y > 0 && x_idx < W_H - 1 && abs8_diff(yl_tmp[x_idx], prev_yl_row[x_idx + 1]) >= EDGE_THR)
                            ? SGM_P2_EDGE : SGM_P2_FLAT;

                    // 预读上一行状态向量
                    if (cur_y > 0) begin
                        for (k = 0; k < D_CNT; k = k + 1) begin
                            lv_prev_vec[k]  = lv_buf[row_base_addr + k];
                            ldl_prev_vec[k] = (x_idx > 0) ? ldl_buf[(x_idx - 1) * D_CNT + k] : 8'd0;
                            ldr_prev_vec[k] = (x_idx < W_H - 1) ? ldr_buf[(x_idx + 1) * D_CNT + k] : 8'd0;
                        end
                    end

                    next_min_v  = 8'd255;
                    next_min_dl = 8'd255;
                    next_min_dr = 8'd255;
                    min_h_cur   = 8'd255;

                    for (k = 0; k < D_CNT; k = k + 1) begin
                        ci_v = {1'b0, cost_row[row_base_addr + k]};
                        if (x_idx == 0)
                            lh_n = ci_v;
                        else
                            lh_n = sgm_update(
                                ci_v, lh_vec[k],
                                (k > 0) ? lh_vec[k-1] : 8'd255,
                                (k < D_CNT - 1) ? lh_vec[k+1] : 8'd255,
                                min_h_cur, p2_h
                            );

                        if (cur_y == 0) begin
                            lv_n  = ci_v;
                            ldl_n = ci_v;
                            ldr_n = ci_v;
                        end else begin
                            lv_n = sgm_update(
                                ci_v, lv_prev_vec[k],
                                (k > 0) ? lv_prev_vec[k-1] : 8'd255,
                                (k < D_CNT - 1) ? lv_prev_vec[k+1] : 8'd255,
                                min_v_row[x_idx], p2_v
                            );
                            if (x_idx > 0)
                                ldl_n = sgm_update(
                                    ci_v, ldl_prev_vec[k],
                                    (k > 0) ? ldl_prev_vec[k-1] : 8'd255,
                                    (k < D_CNT - 1) ? ldl_prev_vec[k+1] : 8'd255,
                                    min_dl_row[x_idx - 1], p2_dl
                                );
                            else
                                ldl_n = ci_v;
                            if (x_idx < W_H - 1)
                                ldr_n = sgm_update(
                                    ci_v, ldr_prev_vec[k],
                                    (k > 0) ? ldr_prev_vec[k-1] : 8'd255,
                                    (k < D_CNT - 1) ? ldr_prev_vec[k+1] : 8'd255,
                                    min_dr_row[x_idx + 1], p2_dr
                                );
                            else
                                ldr_n = ci_v;
                        end

                        lh_vec[k]                 <= lh_n;
                        lv_buf[row_base_addr + k] <= lv_n;
                        ldl_buf[row_base_addr + k]<= ldl_n;
                        ldr_buf[row_base_addr + k]<= ldr_n;
                        s4_row[row_base_addr + k] <= {2'b0, lh_n} + {2'b0, lv_n} + {2'b0, ldl_n} + {2'b0, ldr_n};

                        if (lh_n < min_h_cur)   min_h_cur   = lh_n;
                        if (lv_n < next_min_v)  next_min_v  = lv_n;
                        if (ldl_n < next_min_dl) next_min_dl = ldl_n;
                        if (ldr_n < next_min_dr) next_min_dr = ldr_n;
                    end

                    min_v_row[x_idx]  <= next_min_v;
                    min_dl_row[x_idx] <= next_min_dl;
                    min_dr_row[x_idx] <= next_min_dr;

                    if (x_idx == W_H - 1) begin
                        x_idx      <= W_H - 1;
                        min_hr_cur <= 8'd0;
                        // 初始化右目最佳代价表
                        for (i = 0; i < W_H; i = i + 1) begin
                            min_cost_r[i] <= 11'd2047;
                            best_d_r[i]   <= 7'd0;
                            d_l_row[i]    <= 7'd0;
                        end
                        st <= S_SGM_BWD;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 第 5 路径 (R->L) + WTA + 比值唯一性 + 单遍更新右目表 ----
                S_SGM_BWD: begin
                    row_base_addr = x_idx * D_CNT;
                    p2_hr = (x_idx < W_H - 1 && abs8_diff(yl_tmp[x_idx], yl_tmp[x_idx + 1]) >= EDGE_THR)
                            ? SGM_P2_EDGE : SGM_P2_FLAT;
                    min_hr_cur = 8'd255;

                    best_c_l = 11'd2047;
                    best_d_l = 7'd0;
                    for (k = 0; k < D_CNT; k = k + 1) begin
                        ci_v = {1'b0, cost_row[row_base_addr + k]};
                        if (x_idx == W_H - 1)
                            lhr_n = ci_v;
                        else
                            lhr_n = sgm_update(
                                ci_v, lhr_vec[k],
                                (k > 0) ? lhr_vec[k-1] : 8'd255,
                                (k < D_CNT - 1) ? lhr_vec[k+1] : 8'd255,
                                min_hr_cur, p2_hr
                            );
                        lhr_vec[k] <= lhr_n;
                        if (lhr_n < min_hr_cur) min_hr_cur = lhr_n;

                        scost_v = {1'b0, s4_row[row_base_addr + k]} + {3'b0, lhr_n};
                        if (k <= x_idx) begin
                            if (scost_v < best_c_l) begin
                                best_c_l = scost_v;
                                best_d_l = k[6:0];
                            end
                            // 单遍免费更新右目最佳视差 (x_R = x_L - k)
                            xr_i = x_idx - k;
                            if (scost_v < min_cost_r[xr_i]) begin
                                min_cost_r[xr_i] <= scost_v;
                                best_d_r[xr_i]   <= k[6:0];
                            end
                        end
                    end

                    // 次优代价 (|k - best_d_l| > 1)
                    sec_c_l = 11'd2047;
                    for (k = 0; k < D_CNT; k = k + 1) begin
                        if (k <= x_idx && (k > best_d_l + 1 || best_d_l > k + 1)) begin
                            scost_v = {1'b0, s4_row[row_base_addr + k]} + {3'b0, lhr_vec[k]};
                            if (scost_v < sec_c_l) sec_c_l = scost_v;
                        end
                    end

                    uniq_thr = (best_c_l >> UNIQ_SHIFT);
                    if (uniq_thr < 11'd5) uniq_thr = 11'd5;
                    if (sec_c_l > best_c_l + uniq_thr)
                        d_l_row[x_idx] <= (best_d_l == 7'd0) ? 7'd1 : best_d_l;
                    else
                        d_l_row[x_idx] <= 7'd0;

                    if (x_idx == 8'd0) begin
                        x_idx <= 8'd0;
                        st    <= S_LRC_CHK;
                    end else begin
                        x_idx <= x_idx - 8'd1;
                    end
                end

                // ---- 行尾 200 拍真 LRC 左右一致性校验（零补洞） ----
                S_LRC_CHK: begin
                    prev_yl_row[x_idx] <= yl_tmp[x_idx];
                    if (d_l_row[x_idx] != 7'd0 && x_idx >= d_l_row[x_idx]) begin
                        xr_i = x_idx - d_l_row[x_idx];
                        if ((d_l_row[x_idx] >= best_d_r[xr_i] ?
                             d_l_row[x_idx] - best_d_r[xr_i] :
                             best_d_r[xr_i] - d_l_row[x_idx]) <= LRC_TOL)
                            med_c = d_l_row[x_idx];
                        else
                            med_c = 7'd0;
                    end else begin
                        med_c = 7'd0;
                    end

                    case (ymod3)
                        2'd0: dl0[x_idx] <= med_c;
                        2'd1: dl1[x_idx] <= med_c;
                        default: dl2[x_idx] <= med_c;
                    endcase

                    if (x_idx == W_H - 1) begin
                        x_idx <= 8'd0;
                        st    <= S_MED_FILTER;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 非补洞 3x3 掩膜中值 + 5/9 同值门控 ----
                S_MED_FILTER: begin
                    g0 = wrap3(ymod3 - 2);
                    g1 = wrap3(ymod3 - 1);
                    g2 = ymod3;
                    for (i = 0; i < W_H; i = i + 1) begin
                        med_c = rd_dl(g1, i[7:0]);
                        if (med_c == 7'd0 || cur_y < 2 || i == 0 || i == W_H - 1) begin
                            out_row[i] <= 7'd0;
                            invalid_cnt <= invalid_cnt + 20'd1;
                        end else begin
                            mcnt = 4'd0;
                            for (dy = 0; dy < 3; dy = dy + 1) begin
                                for (dx = -1; dx <= 1; dx = dx + 1) begin
                                    case (dy)
                                        0: med_n = rd_dl(g0, i + dx);
                                        1: med_n = rd_dl(g1, i + dx);
                                        default: med_n = rd_dl(g2, i + dx);
                                    endcase
                                    if (med_n != 7'd0 &&
                                        ((med_n >= med_c ? med_n - med_c : med_c - med_n) <= AGREE_DIFF)) begin
                                        mvals[mcnt] = med_n;
                                        mcnt = mcnt + 4'd1;
                                    end
                                end
                            end
                            if (mcnt >= MIN_AGREE) begin
                                // 轻量冒泡排序取中值 (最多 9 个元素)
                                for (k = 0; k < mcnt; k = k + 1) begin
                                    for (dx = k + 1; dx < mcnt; dx = dx + 1) begin
                                        if (mvals[dx] < mvals[k]) begin
                                            mtmp      = mvals[k];
                                            mvals[k]  = mvals[dx];
                                            mvals[dx] = mtmp;
                                        end
                                    end
                                end
                                out_row[i] <= mvals[mcnt >> 1];
                                hist_bin[mvals[mcnt >> 1][6:2]] <= hist_bin[mvals[mcnt >> 1][6:2]] + 16'd1;
                                hist_tot <= hist_tot + 16'd1;
                            end else begin
                                out_row[i]  <= 7'd0;
                                invalid_cnt <= invalid_cnt + 20'd1;
                            end
                        end
                    end

                    w_beat <= 5'd0;
                    out_y  <= (cur_y >= 1) ? (cur_y - 10'd1) : 10'd0;
                    st     <= S_WR_REQ;
                end

                // ---- 写回 DDR3 (200 -> 400 RGB565 伪彩色，25 beats/row) ----
                S_WR_REQ: begin
                    wpack = 256'd0;
                    for (i = 0; i < 8; i = i + 1) begin
                        pix_out = disp_to_rgb565(out_row[{w_beat, i[2:0]}], str_lo, str_hi, cmap_sel);
                        wpack[i*32 +: 16]    = pix_out;
                        wpack[i*32+16 +: 16] = pix_out;
                    end
                    wr_req  <= 1'b1;
                    wr_addr <= depth_base + {10'd0, out_y * LINE_BEATS + w_beat, 3'b000};
                    wr_data <= wpack;
                    if (wr_ack) begin
                        wr_req <= 1'b0;
                        st     <= S_WR_ACK;
                    end
                end

                S_WR_ACK: begin
                    if (w_beat == LINE_BEATS - 1) begin
                        w_beat <= 5'd0;
                        if (cur_y == IMG_H - 1) begin
                            hbin_i     <= 6'd0;
                            h_acc      <= 16'd0;
                            thr_lo_cnt <= hist_tot >> 5;                 // ~3.1%
                            thr_hi_cnt <= hist_tot - (hist_tot >> 5);    // ~96.9%
                            next_lo    <= 7'd1;
                            next_hi    <= 7'd64;
                            st         <= S_HIST_FIN;
                        end else begin
                            cur_y    <= cur_y + 10'd1;
                            beat_idx <= 5'd0;
                            st       <= S_RD_A_REQ;
                        end
                    end else begin
                        w_beat <= w_beat + 5'd1;
                        st     <= S_WR_REQ;
                    end
                end

                // ---- 帧尾 32 拍更新 P3..P97 自适应拉伸范围 & 无效点百分比 ----
                S_HIST_FIN: begin
                    if (hbin_i < 6'd32) begin
                        if (h_acc < thr_lo_cnt && h_acc + hist_bin[hbin_i[4:0]] >= thr_lo_cnt)
                            next_lo <= {hbin_i[4:0], 2'b00};
                        if (h_acc < thr_hi_cnt && h_acc + hist_bin[hbin_i[4:0]] >= thr_hi_cnt)
                            next_hi <= {hbin_i[4:0], 2'b11};
                        h_acc  <= h_acc + hist_bin[hbin_i[4:0]];
                        hbin_i <= hbin_i + 6'd1;
                    end else begin
                        str_lo <= (next_lo == 7'd0) ? 7'd1 : next_lo;
                        str_hi <= (next_hi > next_lo + 7'd4) ? next_hi : (next_lo + 7'd8);
                        // 百分比 = invalid_cnt * 100 / (IMG_H * W_H)
                        invalid_pct <= (invalid_cnt * 20'd100) / (IMG_H * W_H);
                        st          <= S_DONE;
                    end
                end

                S_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    st   <= S_IDLE;
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
