// =====================================================================
// stereo_depth_eng —— 4 路径 SGM (0°/45°/90°/135°) + 5x5 Census (16-bit) +
//                     5x5 2D 盒式代价聚合 + 3x3 2D 中值滤波 + 近景 (10-50cm) 热力图
//   参考成熟开源 FPGA SGM 架构（EscapeTHU/SGBM_FPGA + Oneiben 4-Path SGM），
//   适配 Gowin GW5AT-138 全 BSRAM 流水线（79 块 BSRAM / 340，100MHz 零违例）：
//     1) 2x 水平盒式均值降采样 (400->200 列)，视差 d_half = 0..111 (全分辨 0..222 px，覆盖 10-50cm)
//     2) 5 行旋转亮度 BSRAM (la0..4, lb0..4) -> 5x5 对称 16-bit Census 变换
//     3) 5 行旋转 Census BSRAM (ca0..4, cb0..4) + 1 块 28-bit 列滑窗 BSRAM (col_hist)
//        实现 5x5 2D 盒式代价聚合（400-bit 汉明距 -> 缩放至 0..100）
//     4) 真 4 路径 SGM 代价聚合（单遍光栅扫描，零额外帧延迟）：
//          - 路径 H  (左->右 0°):   2 块 128x8 乒乓 BSRAM (lh_a, lh_b)
//          - 路径 V  (上->下 90°):  1 块 32Kx8 行缓冲 BSRAM (lv_buf) + min_v_row
//          - 路径 DL (左上->右下 45°): 1 块 32Kx8 行缓冲 BSRAM (ldl_buf) + 2 块 128x8 延迟乒乓 + min_dl_row
//          - 路径 DR (右上->左下 135°): 1 块 32Kx8 行缓冲 BSRAM (ldr_buf) + min_dr_row
//        总聚合代价 S(x,y,d) = L_H + L_V + L_DL + L_DR，WTA + 唯一性校验 (|d-d*|>1)
//     5) 3 行旋转视差 BSRAM (dl0..2) 实现 3x3 2D 中值滤波 + 1px 填洞 + 4 种伪彩色映射
//   物理双目基线 T_x > 0（B 在 A 左侧），同一点满足 x_B = x_A + d
// =====================================================================
`timescale 1ns / 1ps

module stereo_depth_eng #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [6:0] MAX_DISP_H = 7'd111,   // 半分辨最大视差 = 111 -> 全分辨 222 px
    parameter [8:0] BOX_MAX    = 9'd48,    // 144-bit 3x3 盒式聚合汉明距上限 (39%，边缘更锐利、颗粒度减半)
    parameter [9:0] UNIQ_MIN   = 10'd18,   // 4 路径总代价次优-最优唯一性裕度 (抑制平坦区条纹)
    parameter [7:0] SGM_P1     = 8'd10,     // 斜面视差 ±1 平滑惩罚 (0..72 尺度)
    parameter [7:0] SGM_P2     = 8'd42     // 深度跳变边缘惩罚 (0..72 尺度，保证 L_r <= 100 < 255)
)(
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [28:0]  rect_a_base,
    input  wire [28:0]  rect_b_base,
    input  wire [28:0]  depth_base,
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
    localparam [8:0] IMG_W_H = IMG_W[9:1];  // 200 (2x 水平降采样宽度)

    // ---------------- 1) 5 行旋转亮度 BSRAM (10 块) ----------------
    (* syn_ramstyle = "block_ram" *) reg [7:0] la0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la4 [0:255];

    (* syn_ramstyle = "block_ram" *) reg [7:0] lb0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb4 [0:255];

    // ---------------- 2) 5 行旋转 16-bit Census BSRAM (10 块) ----------------
    (* syn_ramstyle = "block_ram" *) reg [15:0] ca0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] ca1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] ca2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] ca3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] ca4 [0:255];

    (* syn_ramstyle = "block_ram" *) reg [15:0] cb0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cb1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cb2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cb3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cb4 [0:255];

    // ---------------- 3) 5 列盒式滑窗 + 4 路径 SGM + 3 行 2D 中值 BSRAM ----------------
    (* syn_ramstyle = "block_ram" *) reg [27:0] col_hist   [0:127];    // 1 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [7:0]  lh_a       [0:127];    // 1 BSRAM (H 乒乓 0)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  lh_b       [0:127];    // 1 BSRAM (H 乒乓 1)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldl_h0     [0:127];    // 1 BSRAM (DL 1像素延迟乒乓 0)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldl_h1     [0:127];    // 1 BSRAM (DL 1像素延迟乒乓 1)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  lv_buf     [0:32767];  // 16 BSRAM ({x[7:0], d[6:0]})
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldl_buf    [0:32767];  // 16 BSRAM ({x[7:0], d[6:0]})
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldr_buf    [0:32767];  // 16 BSRAM ({x[7:0], d[6:0]})
    (* syn_ramstyle = "block_ram" *) reg [7:0]  min_v_row  [0:255];    // 1 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [7:0]  min_dl_row [0:255];    // 1 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [7:0]  min_dr_row [0:255];    // 1 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl0        [0:255];    // 1 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl1        [0:255];    // 1 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl2        [0:255];    // 1 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl0        [0:255];    // 1 BSRAM (引导亮度行缓冲 0)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl1        [0:255];    // 1 BSRAM (引导亮度行缓冲 1)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl2        [0:255];    // 1 BSRAM (引导亮度行缓冲 2)

    // BSRAM 端口寄存器（严格单写口 + 单同步读口）
    reg [7:0]  line_rd_addr, line_wr_addr;
    reg [7:0]  line_wr_data;
    reg [4:0]  line_we_a, line_we_b;
    reg [7:0]  la0_q, la1_q, la2_q, la3_q, la4_q;
    reg [7:0]  lb0_q, lb1_q, lb2_q, lb3_q, lb4_q;

    reg [7:0]  ca_rd_addr, cb_rd_addr, cen_wr_addr;
    reg [4:0]  cen_we;
    reg [15:0] cen_wr_a, cen_wr_b;
    reg [15:0] ca0_q, ca1_q, ca2_q, ca3_q, ca4_q;
    reg [15:0] cb0_q, cb1_q, cb2_q, cb3_q, cb4_q;

    reg [6:0]  col_raddr, col_waddr;
    reg        col_we;
    reg [27:0] col_wdata, col_q;

    // 4 路径 SGM BSRAM 端口
    reg [6:0]  lh_raddr, lh_waddr;
    reg        lh_we_a, lh_we_b;
    reg [7:0]  lh_wdata, lh_a_q, lh_b_q;

    reg [6:0]  ldlh_raddr, ldlh_waddr;
    reg        ldlh_we_0, ldlh_we_1;
    reg [7:0]  ldlh_wdata, ldlh_0_q, ldlh_1_q;

    reg [14:0] lv_raddr, lv_waddr;
    reg        lv_we;
    reg [7:0]  lv_wdata, lv_q;

    reg [14:0] ldl_raddr, ldl_waddr;
    reg        ldl_we;
    reg [7:0]  ldl_wdata, ldl_q;

    reg [14:0] ldr_raddr, ldr_waddr;
    reg        ldr_we;
    reg [7:0]  ldr_wdata, ldr_q;

    reg [7:0]  minv_raddr, minv_waddr, minv_wdata, minv_q;
    reg        minv_we;
    reg [7:0]  mindl_raddr, mindl_waddr, mindl_wdata, mindl_q;
    reg        mindl_we;
    reg [7:0]  mindr_raddr, mindr_waddr, mindr_wdata, mindr_q;
    reg        mindr_we;

    reg [7:0]  dl_rd_addr, dl_wr_addr;
    reg [2:0]  dl_we;
    reg [6:0]  dl_wr_data;
    reg [6:0]  dl0_q, dl1_q, dl2_q;
    reg [7:0]  yl_wr_data;
    reg [7:0]  yl0_q, yl1_q, yl2_q;

    always @(posedge clk) begin
        if (line_we_a[0]) la0[line_wr_addr] <= line_wr_data;
        if (line_we_a[1]) la1[line_wr_addr] <= line_wr_data;
        if (line_we_a[2]) la2[line_wr_addr] <= line_wr_data;
        if (line_we_a[3]) la3[line_wr_addr] <= line_wr_data;
        if (line_we_a[4]) la4[line_wr_addr] <= line_wr_data;

        if (line_we_b[0]) lb0[line_wr_addr] <= line_wr_data;
        if (line_we_b[1]) lb1[line_wr_addr] <= line_wr_data;
        if (line_we_b[2]) lb2[line_wr_addr] <= line_wr_data;
        if (line_we_b[3]) lb3[line_wr_addr] <= line_wr_data;
        if (line_we_b[4]) lb4[line_wr_addr] <= line_wr_data;

        la0_q <= la0[line_rd_addr]; la1_q <= la1[line_rd_addr]; la2_q <= la2[line_rd_addr];
        la3_q <= la3[line_rd_addr]; la4_q <= la4[line_rd_addr];
        lb0_q <= lb0[line_rd_addr]; lb1_q <= lb1[line_rd_addr]; lb2_q <= lb2[line_rd_addr];
        lb3_q <= lb3[line_rd_addr]; lb4_q <= lb4[line_rd_addr];

        if (cen_we[0]) begin ca0[cen_wr_addr] <= cen_wr_a; cb0[cen_wr_addr] <= cen_wr_b; end
        if (cen_we[1]) begin ca1[cen_wr_addr] <= cen_wr_a; cb1[cen_wr_addr] <= cen_wr_b; end
        if (cen_we[2]) begin ca2[cen_wr_addr] <= cen_wr_a; cb2[cen_wr_addr] <= cen_wr_b; end
        if (cen_we[3]) begin ca3[cen_wr_addr] <= cen_wr_a; cb3[cen_wr_addr] <= cen_wr_b; end
        if (cen_we[4]) begin ca4[cen_wr_addr] <= cen_wr_a; cb4[cen_wr_addr] <= cen_wr_b; end

        ca0_q <= ca0[ca_rd_addr]; ca1_q <= ca1[ca_rd_addr]; ca2_q <= ca2[ca_rd_addr];
        ca3_q <= ca3[ca_rd_addr]; ca4_q <= ca4[ca_rd_addr];
        cb0_q <= cb0[cb_rd_addr]; cb1_q <= cb1[cb_rd_addr]; cb2_q <= cb2[cb_rd_addr];
        cb3_q <= cb3[cb_rd_addr]; cb4_q <= cb4[cb_rd_addr];

        if (col_we) col_hist[col_waddr] <= col_wdata;
        col_q <= col_hist[col_raddr];

        if (lh_we_a) lh_a[lh_waddr] <= lh_wdata;
        if (lh_we_b) lh_b[lh_waddr] <= lh_wdata;
        lh_a_q <= lh_a[lh_raddr];
        lh_b_q <= lh_b[lh_raddr];

        if (ldlh_we_0) ldl_h0[ldlh_waddr] <= ldlh_wdata;
        if (ldlh_we_1) ldl_h1[ldlh_waddr] <= ldlh_wdata;
        ldlh_0_q <= ldl_h0[ldlh_raddr];
        ldlh_1_q <= ldl_h1[ldlh_raddr];

        if (lv_we)  lv_buf[lv_waddr]   <= lv_wdata;
        if (ldl_we) ldl_buf[ldl_waddr] <= ldl_wdata;
        if (ldr_we) ldr_buf[ldr_waddr] <= ldr_wdata;
        lv_q  <= lv_buf[lv_raddr];
        ldl_q <= ldl_buf[ldl_raddr];
        ldr_q <= ldr_buf[ldr_raddr];

        if (minv_we)  min_v_row[minv_waddr]   <= minv_wdata;
        if (mindl_we) min_dl_row[mindl_waddr] <= mindl_wdata;
        if (mindr_we) min_dr_row[mindr_waddr] <= mindr_wdata;
        minv_q  <= min_v_row[minv_raddr];
        mindl_q <= min_dl_row[mindl_raddr];
        mindr_q <= min_dr_row[mindr_raddr];

        if (dl_we[0]) begin dl0[dl_wr_addr] <= dl_wr_data; yl0[dl_wr_addr] <= yl_wr_data; end
        if (dl_we[1]) begin dl1[dl_wr_addr] <= dl_wr_data; yl1[dl_wr_addr] <= yl_wr_data; end
        if (dl_we[2]) begin dl2[dl_wr_addr] <= dl_wr_data; yl2[dl_wr_addr] <= yl_wr_data; end
        dl0_q <= dl0[dl_rd_addr];
        dl1_q <= dl1[dl_rd_addr];
        dl2_q <= dl2[dl_rd_addr];
        yl0_q <= yl0[dl_rd_addr];
        yl1_q <= yl1[dl_rd_addr];
        yl2_q <= yl2[dl_rd_addr];
    end

    // ---------------- 状态机 ----------------
    localparam [4:0] S_IDLE        = 5'd0,
                     S_RD_REQ      = 5'd1,
                     S_RD_WAIT     = 5'd2,
                     S_UNPACK      = 5'd3,
                     S_CEN_PRIME   = 5'd4,
                     S_CEN_RUN     = 5'd5,
                     S_M_INIT0     = 5'd6,
                     S_M_INIT1     = 5'd7,
                     S_M_INIT2     = 5'd8,
                     S_M_SCAN      = 5'd9,
                     S_M_END1      = 5'd10,
                     S_M_END2      = 5'd11,
                     S_M_END3      = 5'd12,
                     S_M_END4      = 5'd13,
                     S_M_END5      = 5'd14,
                     S_M_END6      = 5'd25,
                     S_M_FIN       = 5'd15,
                     S_WR_PRIME    = 5'd16,
                     S_WR_MED      = 5'd17,
                     S_WR_MED2     = 5'd18,
                     S_WR_JB1      = 5'd19,
                     S_WR_JB2      = 5'd20,
                     S_WR_DIV      = 5'd21,
                     S_WR_RGB      = 5'd22,
                     S_WR_RGB2     = 5'd26,
                     S_WR_DDR      = 5'd23,
                     S_HIST_SCAN   = 5'd24;

    reg [4:0]   st;
    reg [9:0]   y_out, y_load;
    reg [2:0]   load_slot, init_rows, cen_wr_slot;
    reg [2:0]   ls0, ls1, ls2, ls3, ls4;
    reg [1:0]   dl_wr_slot;
    reg         load_side;
    reg [4:0]   beat;
    reg [3:0]   upix;
    reg [255:0] beat_cap;
    reg [7:0]   lum_even;

    // 5x5 亮度移位窗
    reg [7:0] a0_0, a0_1, a0_2, a0_3;
    reg [7:0] a1_0, a1_1, a1_2, a1_3;
    reg [7:0] a2_0, a2_1, a2_2, a2_3;
    reg [7:0] a3_0, a3_1, a3_2, a3_3;
    reg [7:0] a4_0, a4_1, a4_2, a4_3;

    reg [7:0] b0_0, b0_1, b0_2, b0_3;
    reg [7:0] b1_0, b1_1, b1_2, b1_3;
    reg [7:0] b2_0, b2_1, b2_2, b2_3;
    reg [7:0] b3_0, b3_1, b3_2, b3_3;
    reg [7:0] b4_0, b4_1, b4_2, b4_3;

    reg [8:0] cx;
    reg [2:0] prime_cnt;

    // 匹配主控与 5 行左目 Census 锁存
    reg [15:0] ca0_r, ca1_r, ca2_r, ca3_r, ca4_r;
    reg [8:0]  mx;
    reg [6:0]  d_scan;
    reg        sgm_bank;      // 0: 读 lh_a/ldl_h0 写 lh_b/ldl_h1; 1: 反之

    // 4 路径前一像素 min 值与当前像素正在累加的新 min 值
    reg [7:0]  min_h_prev,  min_v_prev,  min_dl_prev,  min_dr_prev;
    reg [7:0]  min_h_curr,  min_v_curr,  min_dl_curr,  min_dr_curr;
    reg [7:0]  min_dl_hold;   // 保存 x-1 像素的 min_dl_curr，在像素 x 结束时写回 min_dl_row[x-1]
    reg        start_h, start_v, start_dl, start_dr;

    // 4 路径 3-tap 视差移位寄存器 {dm1, d0}，dp1 直接取当拍 BSRAM 输出 *_q
    reg [7:0]  lh_dm1,  lh_d0;
    reg [7:0]  lv_dm1,  lv_d0;
    reg [7:0]  ldl_dm1, ldl_d0;
    reg [7:0]  ldr_dm1, ldr_d0;

    // 流水线 Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 寄存器
    reg        s1_v, s2_v, s2b_v, s3_v, s4_v;
    reg [6:0]  s1_d, s2_d, s2b_d, s3_d, s4_d;
    reg        s1_oob, s2_oob, s2b_oob, s3_oob, s4_oob;

    // Stage 1: 5 行 16-bit 汉明距 + 列历史 + 4 路径三邻域锁存
    reg [4:0]  s1_h0, s1_h1, s1_h2, s1_h3, s1_h4;
    reg [27:0] s1_hist;
    reg [7:0]  s1_lh_m1,  s1_lh_0,  s1_lh_p1;
    reg [7:0]  s1_lv_m1,  s1_lv_0,  s1_lv_p1;
    reg [7:0]  s1_ldl_m1, s1_ldl_0, s1_ldl_p1;
    reg [7:0]  s1_ldr_m1, s1_ldr_0, s1_ldr_p1;

    // Stage 2: 5x5 盒式代价 + 4 路径 SGM 第一级 min
    reg [8:0]  s2_box;
    reg [6:0]  s2_c;
    reg [8:0]  s2_hm1,  s2_hm2;
    reg [8:0]  s2_vm1,  s2_vm2;
    reg [8:0]  s2_dlm1, s2_dlm2;
    reg [8:0]  s2_drm1, s2_drm2;
    reg [7:0]  s2_ldlh_prev;

    // Stage 2A: 锁存 4 路径第二级 min (切断 min -> sub -> add 11 级组合链)
    reg        s2a_v, s2a_oob;
    reg [6:0]  s2a_d, s2a_c;
    reg [8:0]  s2a_box;
    reg [8:0]  s2a_m_h, s2a_m_v, s2a_m_dl, s2a_m_dr;
    reg [7:0]  s2a_ldlh_prev;

    // Stage 2B: 锁存 4 路径新 L_r，彻底切断 min/sub/add 到 BSRAM 与 4 路求和的组合链
    reg [7:0]  s2b_lh, s2b_lv, s2b_ldl, s2b_ldr;
    reg [7:0]  cmap_v_r;
    reg        cmap_zero_r;
    reg [8:0]  s2b_box;
    reg [7:0]  s2b_ldlh_prev;

    // Stage 3: 4 路径新 L_r 写回 + 总代价 S(x,y,d)
    reg [9:0]  s3_scost;
    reg [8:0]  s3_box;

    // Stage 4: WTA + 唯一性检查
    reg [9:0]  best_cost, second_cost;
    reg [8:0]  best_box;
    reg [6:0]  best_d;

    // 3x3 2D 中值写回
    reg [8:0]  wx;
    reg [4:0]  wr_beat;
    reg [3:0]  wr_pix;
    reg [255:0] wr_pack;
    reg [6:0]  med_r0_0, med_r0_1, med_r1_0, med_r1_1, med_r2_0, med_r2_1;
    reg [6:0]  med_r0_m, med_r1_m, med_r2_m;
    reg [6:0]  med_prev_valid;
    // 3x3 引导亮度移位窗 & 联合双边滤波流水线寄存器
    reg [7:0]  yl_r0_0, yl_r0_1, yl_r1_0, yl_r1_1, yl_r2_0, yl_r2_1;
    reg [7:0]  la_cur_y;
    reg [3:0]  jb_w00, jb_w01, jb_w02, jb_w10, jb_w11, jb_w12, jb_w20, jb_w21, jb_w22;
    reg [6:0]  jb_d00, jb_d01, jb_d02, jb_d10, jb_d11, jb_d12, jb_d20, jb_d21, jb_d22;
    reg [6:0]  jb_med_r;
    reg [12:0] jb_num_r0, jb_num_r1, jb_num_r2;
    reg [5:0]  jb_den_r0, jb_den_r1, jb_den_r2;
    reg [14:0] jb_num;
    reg [7:0]  jb_den;
    reg [3:0]  jb_agree_cnt;
    // 8 周期无 DSP 恢复式除法器 (jb_num / jb_den)
    reg [14:0] div_rem;
    reg [7:0]  div_den;
    reg [6:0]  div_q;
    reg [3:0]  div_cnt;
    // 32-bin 细化直方图 (步长 8 全分辨 px) -> 帧间自适应 P3..P97 拉伸
    reg [16:0] hist [0:31];
    reg [16:0] valid_cnt_f, hist_cum, hist_lo_thr, hist_hi_thr;
    reg [4:0]  hist_idx, hist_lo_bin, hist_hi_bin;
    reg        hist_lo_got, hist_hi_got;
    reg        adapt_valid;
    reg [6:0]  adapt_lo;
    reg [10:0] adapt_scale_q6;
    integer    hi_i;
    reg [6:0]  d_out_r;

    // 统计
    localparam [11:0] INV_STEP = (IMG_W_H * IMG_H) / 100;
    reg [11:0] inv_sub_cnt;
    reg [7:0]  inv_pct_acc;

    // ---------------- 工具函数 ----------------
    function [7:0] rgb565_to_y;
        input [15:0] p;
        reg [7:0] r8, g8, b8;
        reg [9:0] s;
        begin
            r8 = {p[15:11], p[15:13]};
            g8 = {p[10:5],  p[10:9]};
            b8 = {p[4:0],   p[4:2]};
            s  = {2'b0, r8} + {1'b0, g8, 1'b0} + {2'b0, b8};
            rgb565_to_y = s[9:2];
        end
    endfunction

    function [2:0] inc_mod5;
        input [2:0] v;
        begin
            inc_mod5 = (v == 3'd4) ? 3'd0 : (v + 3'd1);
        end
    endfunction

    function [1:0] inc_mod3;
        input [1:0] v;
        begin
            inc_mod3 = (v == 2'd2) ? 2'd0 : (v + 2'd1);
        end
    endfunction

    function [7:0] pick5_8;
        input [2:0] sel;
        input [7:0] v0, v1, v2, v3, v4;
        begin
            case (sel)
                3'd0:    pick5_8 = v0;
                3'd1:    pick5_8 = v1;
                3'd2:    pick5_8 = v2;
                3'd3:    pick5_8 = v3;
                default: pick5_8 = v4;
            endcase
        end
    endfunction

    function [4:0] popcnt16;
        input [15:0] x;
        reg [2:0] s0, s1, s2, s3;
        begin
            s0 = x[0]  + x[1]  + x[2]  + x[3];
            s1 = x[4]  + x[5]  + x[6]  + x[7];
            s2 = x[8]  + x[9]  + x[10] + x[11];
            s3 = x[12] + x[13] + x[14] + x[15];
            popcnt16 = s0 + s1 + s2 + s3;
        end
    endfunction

    function [15:0] census5x5_16;
        input [7:0] c;
        input [7:0] n0, n1, n2, n3, n4, n5, n6, n7;
        input [7:0] n8, n9, n10, n11, n12, n13, n14, n15;
        begin
            census5x5_16 = {
                (n15 < c), (n14 < c), (n13 < c), (n12 < c),
                (n11 < c), (n10 < c), (n9  < c), (n8  < c),
                (n7  < c), (n6  < c), (n5  < c), (n4  < c),
                (n3  < c), (n2  < c), (n1  < c), (n0  < c)
            };
        end
    endfunction

    function [6:0] med3_7;
        input [6:0] a, b, c;
        begin
            if (a >= b) begin
                if (b >= c)      med3_7 = b;
                else if (a >= c) med3_7 = c;
                else             med3_7 = a;
            end else begin
                if (a >= c)      med3_7 = a;
                else if (b >= c) med3_7 = c;
                else             med3_7 = b;
            end
        end
    endfunction

    function [7:0] abs_diff8;
        input [7:0] a, b;
        begin
            abs_diff8 = (a >= b) ? (a - b) : (b - a);
        end
    endfunction

    function [3:0] luma_wt4;
        input [7:0] dy;
        input [6:0] d_val;
        begin
            if (d_val == 7'd0)      luma_wt4 = 4'd0;
            else if (dy < 8'd8)     luma_wt4 = 4'd15;
            else if (dy < 8'd16)    luma_wt4 = 4'd12;
            else if (dy < 8'd24)    luma_wt4 = 4'd8;
            else if (dy < 8'd36)    luma_wt4 = 4'd4;
            else if (dy < 8'd48)    luma_wt4 = 4'd2;
            else                    luma_wt4 = 4'd0;
        end
    endfunction

    function [10:0] scale_q6_lut;
        input [4:0] span_bins; // 1..31 (每个 bin = 4 半分辨 px = 8 全分辨 px)
        begin
            // (255 * 64) / (span_bins * 4) = 4080 / span_bins
            case (span_bins)
                5'd0, 5'd1, 5'd2, 5'd3: scale_q6_lut = 11'd1020; // >=16 半分辨 px 最小跨度
                5'd4:  scale_q6_lut = 11'd1020;
                5'd5:  scale_q6_lut = 11'd816;
                5'd6:  scale_q6_lut = 11'd680;
                5'd7:  scale_q6_lut = 11'd583;
                5'd8:  scale_q6_lut = 11'd510;
                5'd9:  scale_q6_lut = 11'd453;
                5'd10: scale_q6_lut = 11'd408;
                5'd11: scale_q6_lut = 11'd371;
                5'd12: scale_q6_lut = 11'd340;
                5'd13: scale_q6_lut = 11'd314;
                5'd14: scale_q6_lut = 11'd291;
                5'd15: scale_q6_lut = 11'd272;
                5'd16: scale_q6_lut = 11'd255;
                5'd17: scale_q6_lut = 11'd240;
                5'd18: scale_q6_lut = 11'd227;
                5'd19: scale_q6_lut = 11'd215;
                5'd20: scale_q6_lut = 11'd204;
                5'd22: scale_q6_lut = 11'd185;
                5'd24: scale_q6_lut = 11'd170;
                5'd26: scale_q6_lut = 11'd157;
                5'd28: scale_q6_lut = 11'd146;
                default: scale_q6_lut = (span_bins < 5'd22) ? 11'd194 :
                                        (span_bins < 5'd24) ? 11'd177 :
                                        (span_bins < 5'd26) ? 11'd163 :
                                        (span_bins < 5'd28) ? 11'd151 : 11'd136;
            endcase
        end
    endfunction

    function agree4;
        input [6:0] a, ref_d;
        reg [6:0] diff;
        begin
            diff = (a >= ref_d) ? (a - ref_d) : (ref_d - a);
            agree4 = (a != 7'd0) && (ref_d != 7'd0) && (diff <= 7'd4);
        end
    endfunction

    function [8:0] min2_9;
        input [8:0] a, b;
        begin
            min2_9 = (a < b) ? a : b;
        end
    endfunction

    function [15:0] disp_to_rgb565;
        input [6:0]  d;
        input [1:0]  cm;
        input        a_valid;
        input [6:0]  a_lo;
        input [10:0] a_scale_q6;
        reg [7:0] v, r, g, b;
        reg [17:0] v_prod;
        begin
            if (d == 7'd0) begin
                disp_to_rgb565 = 16'h0000;
            end else begin
                // 自适应帧间 P3..P97 拉伸 (未就绪时回退 1..104 -> 0..255)
                if (a_valid) begin
                    if (d <= a_lo)
                        v = 8'd0;
                    else begin
                        v_prod = (d - a_lo) * a_scale_q6;
                        v = (v_prod[17:6] >= 12'd255) ? 8'd255 : v_prod[13:6];
                    end
                end else begin
                    v = (d >= 7'd104) ? 8'd255 : ({d, 1'b0} + {2'b00, d[6:1]});
                end
                case (cm)
                    2'd0: begin // Turbo
                        if (v < 8'd64) begin
                            r = 8'd24;
                            g = {v[5:0], 2'b00};
                            b = 8'd160 + {2'b00, v[5:0]};
                        end else if (v < 8'd128) begin
                            r = 8'd24 + {v[5:0], 1'b0};
                            g = 8'd255;
                            b = 8'd224 - {v[5:0], 1'b1};
                        end else if (v < 8'd192) begin
                            r = 8'd152 + {1'b0, v[5:0], 1'b0};
                            g = 8'd255 - {1'b0, v[5:0], 1'b0};
                            b = 8'd24;
                        end else begin
                            r = 8'd255;
                            g = 8'd127 - {1'b0, v[5:0], 1'b0};
                            b = 8'd16;
                        end
                    end
                    2'd1: begin // Jet
                        if (v < 8'd64) begin
                            r = 8'd0; g = {v[5:0], 2'b00}; b = 8'd255;
                        end else if (v < 8'd128) begin
                            r = 8'd0; g = 8'd255; b = 8'd255 - {v[5:0], 2'b00};
                        end else if (v < 8'd192) begin
                            r = {v[5:0], 2'b00}; g = 8'd255; b = 8'd0;
                        end else begin
                            r = 8'd255; g = 8'd255 - {v[5:0], 2'b00}; b = 8'd0;
                        end
                    end
                    2'd2: begin // Hot
                        if (v < 8'd85) begin
                            r = v + {v[6:0], 1'b0}; g = 8'd0; b = 8'd0;
                        end else if (v < 8'd170) begin
                            r = 8'd255; g = (v - 8'd85) * 3; b = 8'd0;
                        end else begin
                            r = 8'd255; g = 8'd255; b = (v - 8'd170) * 3;
                        end
                    end
                    default: begin // Gray
                        r = v; g = v; b = v;
                    end
                endcase
                disp_to_rgb565 = {r[7:3], g[7:2], b[7:3]};
            end
        end
    endfunction

    // 组合逻辑辅助
    wire [7:0] cur_a0 = pick5_8(ls0, la0_q, la1_q, la2_q, la3_q, la4_q);
    wire [7:0] cur_a1 = pick5_8(ls1, la0_q, la1_q, la2_q, la3_q, la4_q);
    wire [7:0] cur_a2 = pick5_8(ls2, la0_q, la1_q, la2_q, la3_q, la4_q);
    wire [7:0] cur_a3 = pick5_8(ls3, la0_q, la1_q, la2_q, la3_q, la4_q);
    wire [7:0] cur_a4 = pick5_8(ls4, la0_q, la1_q, la2_q, la3_q, la4_q);

    wire [7:0] cur_b0 = pick5_8(ls0, lb0_q, lb1_q, lb2_q, lb3_q, lb4_q);
    wire [7:0] cur_b1 = pick5_8(ls1, lb0_q, lb1_q, lb2_q, lb3_q, lb4_q);
    wire [7:0] cur_b2 = pick5_8(ls2, lb0_q, lb1_q, lb2_q, lb3_q, lb4_q);
    wire [7:0] cur_b3 = pick5_8(ls3, lb0_q, lb1_q, lb2_q, lb3_q, lb4_q);
    wire [7:0] cur_b4 = pick5_8(ls4, lb0_q, lb1_q, lb2_q, lb3_q, lb4_q);

    wire [7:0] lh_prev_q   = sgm_bank ? lh_b_q   : lh_a_q;
    wire [7:0] ldlh_prev_q = sgm_bank ? ldlh_1_q : ldlh_0_q;

    // 5x5 盒式代价组合
    // 3x3 精细盒式聚合（3 行 s1_h1..h3 × 3 列），将水平支持窗从 10px 缩至 6px，显著提升深度颗粒度
    wire [5:0] s1_h12     = {1'b0, s1_h1} + {1'b0, s1_h2};
    wire [6:0] s1_col_sum = {1'b0, s1_h12} + {2'b00, s1_h3};
    wire [6:0] h_c0       = (mx == 9'd0) ? s1_col_sum : s1_hist[6:0];
    wire [6:0] h_c1       = (mx == 9'd0) ? s1_col_sum : s1_hist[13:7];
    wire [6:0] h_c2       = (mx == 9'd0) ? s1_col_sum : s1_hist[20:14];
    wire [7:0] h_hist_01  = {1'b0, s1_hist[6:0]} + {1'b0, s1_hist[13:7]};
    wire [8:0] s1_box_sum = (mx == 9'd0)
                            ? ({1'b0, s1_col_sum, 1'b0} + {2'b00, s1_col_sum})
                            : ({2'b00, s1_col_sum} + {1'b0, h_hist_01});

    // Stage 2 -> Stage 3: 4 路径 SGM 递归更新
    wire [8:0] s2_m_h  = min2_9(s2_hm1,  s2_hm2);
    wire [8:0] s2_m_v  = min2_9(s2_vm1,  s2_vm2);
    wire [8:0] s2_m_dl = min2_9(s2_dlm1, s2_dlm2);
    wire [8:0] s2_m_dr = min2_9(s2_drm1, s2_drm2);

    wire [8:0] s2_pen_h  = (s2a_m_h  >= {1'b0, min_h_prev})  ? (s2a_m_h  - {1'b0, min_h_prev})  : 9'd0;
    wire [8:0] s2_pen_v  = (s2a_m_v  >= {1'b0, min_v_prev})  ? (s2a_m_v  - {1'b0, min_v_prev})  : 9'd0;
    wire [8:0] s2_pen_dl = (s2a_m_dl >= {1'b0, min_dl_prev}) ? (s2a_m_dl - {1'b0, min_dl_prev}) : 9'd0;
    wire [8:0] s2_pen_dr = (s2a_m_dr >= {1'b0, min_dr_prev}) ? (s2a_m_dr - {1'b0, min_dr_prev}) : 9'd0;

    wire [8:0] s2_lh_new_9  = start_h  ? {2'b00, s2a_c} : ({2'b00, s2a_c} + s2_pen_h);
    wire [8:0] s2_lv_new_9  = start_v  ? {2'b00, s2a_c} : ({2'b00, s2a_c} + s2_pen_v);
    wire [8:0] s2_ldl_new_9 = start_dl ? {2'b00, s2a_c} : ({2'b00, s2a_c} + s2_pen_dl);
    wire [8:0] s2_ldr_new_9 = start_dr ? {2'b00, s2a_c} : ({2'b00, s2a_c} + s2_pen_dr);

    wire [7:0] s2_lh_new  = s2_lh_new_9[8]  ? 8'd255 : s2_lh_new_9[7:0];
    wire [7:0] s2_lv_new  = s2_lv_new_9[8]  ? 8'd255 : s2_lv_new_9[7:0];
    wire [7:0] s2_ldl_new = s2_ldl_new_9[8] ? 8'd255 : s2_ldl_new_9[7:0];
    wire [7:0] s2_ldr_new = s2_ldr_new_9[8] ? 8'd255 : s2_ldr_new_9[7:0];

    wire [9:0] s2b_scost_sum = ({2'b00, s2b_lh} + {2'b00, s2b_lv}) +
                               ({2'b00, s2b_ldl} + {2'b00, s2b_ldr});

    // 3x3 2D 中值滤波组合
    wire [6:0] m_row0 = med3_7(med_r0_0, med_r0_1, dl0_q);
    wire [6:0] m_row1 = med3_7(med_r1_0, med_r1_1, dl1_q);
    wire [6:0] m_row2 = med3_7(med_r2_0, med_r2_1, dl2_q);
    wire [6:0] m_3x3  = med3_7(med_r0_m, med_r1_m, med_r2_m);
    wire [6:0] d_out_final = (m_3x3 != 7'd0) ? m_3x3 : med_prev_valid;

    // 16 像素解包辅助
    wire [15:0] upix_word = beat_cap[15:0];
    function [7:0] disp_to_v8;
        input [6:0]  d;
        input        a_valid;
        input [6:0]  a_lo;
        input [10:0] a_scale_q6;
        reg [17:0] v_prod;
        begin
            if (d == 7'd0)
                disp_to_v8 = 8'd0;
            else if (a_valid) begin
                if (d <= a_lo) disp_to_v8 = 8'd0;
                else begin
                    v_prod = (d - a_lo) * a_scale_q6;
                    disp_to_v8 = (v_prod[17:6] >= 12'd255) ? 8'd255 : v_prod[13:6];
                end
            end else begin
                disp_to_v8 = (d >= 7'd104) ? 8'd255 : ({d, 1'b0} + {2'b00, d[6:1]});
            end
        end
    endfunction

    function [15:0] v8_to_rgb565;
        input [7:0] v;
        input       is_zero;
        input [1:0] cm;
        reg [7:0] r, g, b;
        begin
            if (is_zero) begin
                v8_to_rgb565 = 16'h0000;
            end else begin
                case (cm)
                    2'd0: begin // Turbo
                        if (v < 8'd64) begin
                            r = 8'd24; g = {v[5:0], 2'b00}; b = 8'd160 + {2'b00, v[5:0]};
                        end else if (v < 8'd128) begin
                            r = 8'd24 + {v[5:0], 1'b0}; g = 8'd255; b = 8'd224 - {v[5:0], 1'b1};
                        end else if (v < 8'd192) begin
                            r = 8'd152 + {1'b0, v[5:0], 1'b0}; g = 8'd255 - {1'b0, v[5:0], 1'b0}; b = 8'd24;
                        end else begin
                            r = 8'd255; g = 8'd127 - {1'b0, v[5:0], 1'b0}; b = 8'd16;
                        end
                    end
                    2'd1: begin // Jet
                        if (v < 8'd64) begin r = 8'd0; g = {v[5:0], 2'b00}; b = 8'd255; end
                        else if (v < 8'd128) begin r = 8'd0; g = 8'd255; b = 8'd255 - {v[5:0], 2'b00}; end
                        else if (v < 8'd192) begin r = {v[5:0], 2'b00}; g = 8'd255; b = 8'd0; end
                        else begin r = 8'd255; g = 8'd255 - {v[5:0], 2'b00}; b = 8'd0; end
                    end
                    2'd2: begin // Hot
                        if (v < 8'd85) begin r = v + {v[6:0], 1'b0}; g = 8'd0; b = 8'd0; end
                        else if (v < 8'd170) begin r = 8'd255; g = (v - 8'd85) * 3; b = 8'd0; end
                        else begin r = 8'd255; g = 8'd255; b = (v - 8'd170) * 3; end
                    end
                    default: begin r = v; g = v; b = v; end
                endcase
                v8_to_rgb565 = {r[7:3], g[7:2], b[7:3]};
            end
        end
    endfunction

    wire [15:0] rgb_out_w = v8_to_rgb565(cmap_v_r, cmap_zero_r, cmap_sel);
    wire [7:0]  upix_y    = rgb565_to_y(upix_word);
    wire [8:0]  upix_avg  = {1'b0, lum_even} + {1'b0, upix_y};

    wire [28:0] yload_mul = (LINE_BEATS == 10'd25)
                            ? ({15'd0, y_load, 4'd0} + {16'd0, y_load, 3'd0} + {19'd0, y_load})
                            : ({19'd0, y_load} * {19'd0, LINE_BEATS});
    wire [28:0] yout_mul  = (LINE_BEATS == 10'd25)
                            ? ({15'd0, y_out, 4'd0} + {16'd0, y_out, 3'd0} + {19'd0, y_out})
                            : ({19'd0, y_out} * {19'd0, LINE_BEATS});
    wire [28:0] rd_beat_addr = (load_side ? rect_b_base : rect_a_base) + yload_mul + {24'd0, beat};
    wire [28:0] wr_beat_addr = depth_base + yout_mul + {24'd0, wr_beat};

    wire [8:0] mx_plus_d = mx + {2'b00, d_scan};
    wire [7:0] mx_m1     = mx[7:0] - 8'd1;
    wire [7:0] mx_p1     = mx[7:0] + 8'd1;

    // ---------------- 主时序逻辑 ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st          <= S_IDLE;
            busy        <= 1'b0;
            done        <= 1'b0;
            invalid_pct <= 8'd0;
            rd_req      <= 1'b0;
            rd_addr     <= 29'd0;
            wr_req      <= 1'b0;
            wr_addr     <= 29'd0;
            wr_data     <= 256'd0;
            line_we_a   <= 5'd0;
            line_we_b   <= 5'd0;
            cen_we      <= 5'd0;
            col_we      <= 1'b0;
            lh_we_a     <= 1'b0;
            lh_we_b     <= 1'b0;
            ldlh_we_0   <= 1'b0;
            ldlh_we_1   <= 1'b0;
            lv_we       <= 1'b0;
            ldl_we      <= 1'b0;
            ldr_we      <= 1'b0;
            minv_we     <= 1'b0;
            mindl_we    <= 1'b0;
            mindr_we    <= 1'b0;
            dl_we       <= 3'd0;
            y_out       <= 10'd0;
            y_load      <= 10'd0;
            load_slot   <= 3'd0;
            init_rows   <= 3'd0;
            cen_wr_slot <= 3'd0;
            dl_wr_slot  <= 2'd0;
            ls0 <= 3'd0; ls1 <= 3'd0; ls2 <= 3'd0; ls3 <= 3'd0; ls4 <= 3'd0;
            load_side   <= 1'b0;
            beat        <= 5'd0;
            upix        <= 4'd0;
            cx          <= 9'd0;
            mx          <= 9'd0;
            d_scan      <= 7'd0;
            sgm_bank    <= 1'b0;
            s1_v <= 1'b0; s2_v <= 1'b0; s2a_v <= 1'b0; s2b_v <= 1'b0; s3_v <= 1'b0; s4_v <= 1'b0;
            inv_sub_cnt <= 12'd0;
            inv_pct_acc <= 8'd0;
            min_h_prev  <= 8'd0; min_v_prev  <= 8'd0;
            min_dl_prev <= 8'd0; min_dr_prev <= 8'd0;
            min_h_curr  <= 8'd255; min_v_curr  <= 8'd255;
            min_dl_curr <= 8'd255; min_dr_curr <= 8'd255;
            min_dl_hold    <= 8'd0;
            adapt_valid    <= 1'b0;
            adapt_lo       <= 7'd0;
            adapt_scale_q6 <= 11'd160;
            valid_cnt_f    <= 17'd0;
            yl_wr_data     <= 8'd0;
            la_cur_y       <= 8'd0;
            for (hi_i = 0; hi_i < 32; hi_i = hi_i + 1) hist[hi_i] <= 17'd0;
        end else begin
            done      <= 1'b0;
            line_we_a <= 5'd0;
            line_we_b <= 5'd0;
            cen_we    <= 5'd0;
            col_we    <= 1'b0;
            lh_we_a   <= 1'b0;
            lh_we_b   <= 1'b0;
            ldlh_we_0 <= 1'b0;
            ldlh_we_1 <= 1'b0;
            lv_we     <= 1'b0;
            ldl_we    <= 1'b0;
            ldr_we    <= 1'b0;
            minv_we   <= 1'b0;
            mindl_we  <= 1'b0;
            mindr_we  <= 1'b0;
            dl_we     <= 3'd0;

            case (st)
                S_IDLE: begin
                    busy   <= 1'b0;
                    rd_req <= 1'b0;
                    wr_req <= 1'b0;
                    if (start) begin
                        busy        <= 1'b1;
                        y_out       <= 10'd0;
                        y_load      <= 10'd0;
                        load_slot   <= 3'd0;
                        init_rows   <= 3'd0;
                        cen_wr_slot <= 3'd0;
                        dl_wr_slot  <= 2'd0;
                        ls0 <= 3'd0; ls1 <= 3'd0; ls2 <= 3'd0; ls3 <= 3'd1; ls4 <= 3'd2;
                        load_side   <= 1'b0;
                        beat        <= 5'd0;
                        inv_sub_cnt <= 12'd0;
                        inv_pct_acc <= 8'd0;
                        valid_cnt_f <= 17'd0;
                        for (hi_i = 0; hi_i < 32; hi_i = hi_i + 1) hist[hi_i] <= 17'd0;
                        st          <= S_RD_REQ;
                    end
                end

                // ---- 1) 从 DDR 读取一行 A/B 图像并 2x 水平盒式均值降采样 ----
                S_RD_REQ: begin
                    rd_req  <= 1'b1;
                    rd_addr <= {rd_beat_addr[25:0], 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_WAIT;
                    end
                end

                S_RD_WAIT: begin
                    if (rd_valid) begin
                        beat_cap <= rd_data;
                        upix     <= 4'd0;
                        st       <= S_UNPACK;
                    end
                end

                S_UNPACK: begin
                    beat_cap <= {16'd0, beat_cap[255:16]};
                    if (!upix[0]) begin
                        lum_even <= upix_y;
                    end else begin
                        line_wr_addr <= {beat, upix[3:1]};
                        line_wr_data <= upix_avg[8:1];
                        if (!load_side)
                            line_we_a <= (5'b00001 << load_slot);
                        else
                            line_we_b <= (5'b00001 << load_slot);
                    end

                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS[4:0] - 5'd1) begin
                            beat <= 5'd0;
                            if (!load_side) begin
                                load_side <= 1'b1;
                                st        <= S_RD_REQ;
                            end else begin
                                load_side <= 1'b0;
                                if (init_rows < 3'd2) begin
                                    init_rows <= init_rows + 3'd1;
                                    load_slot <= inc_mod5(load_slot);
                                    y_load    <= y_load + 10'd1;
                                    st        <= S_RD_REQ;
                                end else begin
                                    line_rd_addr <= 8'd0;
                                    cx           <= 9'd0;
                                    prime_cnt    <= 3'd0;
                                    st           <= S_CEN_PRIME;
                                end
                            end
                        end else begin
                            beat <= beat + 5'd1;
                            st   <= S_RD_REQ;
                        end
                    end else begin
                        upix <= upix + 4'd1;
                    end
                end

                // ---- 2) 计算当前中心行的 5x5 (16-bit) Census ----
                S_CEN_PRIME: begin
                    if (prime_cnt == 3'd0) begin
                        line_rd_addr <= 8'd1;
                        prime_cnt    <= 3'd1;
                    end else if (prime_cnt == 3'd1) begin
                        a0_0 <= cur_a0; a0_1 <= cur_a0; a0_2 <= cur_a0; a0_3 <= cur_a0;
                        a1_0 <= cur_a1; a1_1 <= cur_a1; a1_2 <= cur_a1; a1_3 <= cur_a1;
                        a2_0 <= cur_a2; a2_1 <= cur_a2; a2_2 <= cur_a2; a2_3 <= cur_a2;
                        a3_0 <= cur_a3; a3_1 <= cur_a3; a3_2 <= cur_a3; a3_3 <= cur_a3;
                        a4_0 <= cur_a4; a4_1 <= cur_a4; a4_2 <= cur_a4; a4_3 <= cur_a4;

                        b0_0 <= cur_b0; b0_1 <= cur_b0; b0_2 <= cur_b0; b0_3 <= cur_b0;
                        b1_0 <= cur_b1; b1_1 <= cur_b1; b1_2 <= cur_b1; b1_3 <= cur_b1;
                        b2_0 <= cur_b2; b2_1 <= cur_b2; b2_2 <= cur_b2; b2_3 <= cur_b2;
                        b3_0 <= cur_b3; b3_1 <= cur_b3; b3_2 <= cur_b3; b3_3 <= cur_b3;
                        b4_0 <= cur_b4; b4_1 <= cur_b4; b4_2 <= cur_b4; b4_3 <= cur_b4;

                        line_rd_addr <= 8'd2;
                        prime_cnt    <= 3'd2;
                    end else begin
                        a0_0 <= a0_1; a0_1 <= a0_2; a0_2 <= a0_3; a0_3 <= cur_a0;
                        a1_0 <= a1_1; a1_1 <= a1_2; a1_2 <= a1_3; a1_3 <= cur_a1;
                        a2_0 <= a2_1; a2_1 <= a2_2; a2_2 <= a2_3; a2_3 <= cur_a2;
                        a3_0 <= a3_1; a3_1 <= a3_2; a3_2 <= a3_3; a3_3 <= cur_a3;
                        a4_0 <= a4_1; a4_1 <= a4_2; a4_2 <= a4_3; a4_3 <= cur_a4;

                        b0_0 <= b0_1; b0_1 <= b0_2; b0_2 <= b0_3; b0_3 <= cur_b0;
                        b1_0 <= b1_1; b1_1 <= b1_2; b1_2 <= b1_3; b1_3 <= cur_b1;
                        b2_0 <= b2_1; b2_1 <= b2_2; b2_2 <= b2_3; b2_3 <= cur_b2;
                        b3_0 <= b3_1; b3_1 <= b3_2; b3_2 <= b3_3; b3_3 <= cur_b3;
                        b4_0 <= b4_1; b4_1 <= b4_2; b4_2 <= b4_3; b4_3 <= cur_b4;

                        line_rd_addr <= 8'd3;
                        cx           <= 9'd0;
                        st           <= S_CEN_RUN;
                    end
                end

                S_CEN_RUN: begin
                    cen_wr_addr <= cx[7:0];
                    cen_wr_a    <= census5x5_16(a2_2,
                        a0_0, a0_2, cur_a0,
                        a1_1, a1_2, a1_3,
                        a2_0, a2_1, a2_3, cur_a2,
                        a3_1, a3_2, a3_3,
                        a4_0, a4_2, cur_a4);
                    cen_wr_b    <= census5x5_16(b2_2,
                        b0_0, b0_2, cur_b0,
                        b1_1, b1_2, b1_3,
                        b2_0, b2_1, b2_3, cur_b2,
                        b3_1, b3_2, b3_3,
                        b4_0, b4_2, cur_b4);
                    if (y_out == 10'd0)
                        cen_we <= 5'b11111;
                    else
                        cen_we <= (5'b00001 << cen_wr_slot);

                    a0_0 <= a0_1; a0_1 <= a0_2; a0_2 <= a0_3; a0_3 <= cur_a0;
                    a1_0 <= a1_1; a1_1 <= a1_2; a1_2 <= a1_3; a1_3 <= cur_a1;
                    a2_0 <= a2_1; a2_1 <= a2_2; a2_2 <= a2_3; a2_3 <= cur_a2;
                    a3_0 <= a3_1; a3_1 <= a3_2; a3_2 <= a3_3; a3_3 <= cur_a3;
                    a4_0 <= a4_1; a4_1 <= a4_2; a4_2 <= a4_3; a4_3 <= cur_a4;

                    b0_0 <= b0_1; b0_1 <= b0_2; b0_2 <= b0_3; b0_3 <= cur_b0;
                    b1_0 <= b1_1; b1_1 <= b1_2; b1_2 <= b1_3; b1_3 <= cur_b1;
                    b2_0 <= b2_1; b2_1 <= b2_2; b2_2 <= b2_3; b2_3 <= cur_b2;
                    b3_0 <= b3_1; b3_1 <= b3_2; b3_2 <= b3_3; b3_3 <= cur_b3;
                    b4_0 <= b4_1; b4_1 <= b4_2; b4_2 <= b4_3; b4_3 <= cur_b4;

                    if (cx + 9'd4 < IMG_W_H)
                        line_rd_addr <= cx[7:0] + 8'd4;
                    else
                        line_rd_addr <= IMG_W_H[7:0] - 8'd1;

                    if (cx == IMG_W_H - 9'd1) begin
                        mx         <= 9'd0;
                        sgm_bank   <= 1'b0;
                        min_h_prev <= 8'd0;
                        ca_rd_addr <= 8'd0;
                        st         <= S_M_INIT0;
                    end else begin
                        cx <= cx + 9'd1;
                    end
                end

                // ---- 3) 5x5 盒式代价聚合 + 4 路径 SGM (3 拍预取对齐 BSRAM 1 拍延迟) ----
                S_M_INIT0: begin
                    // 发起 d=0 的 4 路径 BSRAM 读 + 当前像素的 min 行缓冲读 + 左目 Census 读
                    ca_rd_addr  <= mx[7:0];
                    lh_raddr    <= 7'd0;
                    lv_raddr    <= {mx[7:0], 7'd0};
                    ldl_raddr   <= {mx_m1,   7'd0};
                    ldr_raddr   <= {mx_p1,   7'd0};
                    minv_raddr  <= mx[7:0];
                    mindl_raddr <= mx_m1;
                    mindr_raddr <= mx_p1;

                    start_h  <= (mx == 9'd0);
                    start_v  <= (y_out == 10'd0);
                    start_dl <= (y_out == 10'd0) || (mx == 9'd0);
                    start_dr <= (y_out == 10'd0) || (mx == IMG_W_H - 9'd1);

                    st <= S_M_INIT1;
                end

                S_M_INIT1: begin
                    // 此时 *_q 尚未更新（raddr=0 刚被锁存，将在本拍结束时输出到 *_q）
                    // 发起 d=1 的 4 路径 BSRAM 读 + d=0 的右目 Census/col_hist 读
                    lh_raddr   <= 7'd1;
                    lv_raddr   <= {mx[7:0], 7'd1};
                    ldl_raddr  <= {mx_m1,   7'd1};
                    ldr_raddr  <= {mx_p1,   7'd1};
                    cb_rd_addr <= mx[7:0];
                    col_raddr  <= 7'd0;
                    st         <= S_M_INIT2;
                end

                S_M_INIT2: begin
                    // 此时 *_q 正好为 d=0 的前序路径代价，min*_q 为前序行 min，ca*_q 为左目 Census
                    ca0_r <= ca0_q; ca1_r <= ca1_q; ca2_r <= ca2_q; ca3_r <= ca3_q; ca4_r <= ca4_q;

                    min_v_prev  <= minv_q;
                    min_dl_prev <= mindl_q;
                    min_dr_prev <= mindr_q;

                    lh_dm1  <= 8'd255; lh_d0  <= lh_prev_q;
                    lv_dm1  <= 8'd255; lv_d0  <= lv_q;
                    ldl_dm1 <= 8'd255; ldl_d0 <= ldl_q;
                    ldr_dm1 <= 8'd255; ldr_d0 <= ldr_q;

                    // 发起 d=2 的 4 路径 BSRAM 读 + d=1 的右目 Census/col_hist 读
                    lh_raddr   <= 7'd2;
                    lv_raddr   <= {mx[7:0], 7'd2};
                    ldl_raddr  <= {mx_m1,   7'd2};
                    ldr_raddr  <= {mx_p1,   7'd2};
                    cb_rd_addr <= (mx + 9'd1 < IMG_W_H) ? (mx[7:0] + 8'd1) : (IMG_W_H[7:0] - 8'd1);
                    col_raddr  <= 7'd1;

                    d_scan      <= 7'd0;
                    s1_v <= 1'b0; s2_v <= 1'b0; s2a_v <= 1'b0; s2b_v <= 1'b0; s3_v <= 1'b0; s4_v <= 1'b0;
                    best_cost   <= 10'd1023;
                    second_cost <= 10'd1023;
                    best_box    <= 9'd511;
                    best_d      <= 7'd0;
                    min_h_curr  <= 8'd255;
                    min_v_curr  <= 8'd255;
                    min_dl_curr <= 8'd255;
                    min_dr_curr <= 8'd255;
                    st          <= S_M_SCAN;
                end

                // ---- 5 级流水线主循环：每拍处理 1 个视差 d ----
                S_M_SCAN, S_M_END1, S_M_END2, S_M_END3, S_M_END4, S_M_END5, S_M_END6: begin
                    // === Stage 1: 计算 5 行汉明距 + 锁存 4 路径三邻域 ===
                    if (st == S_M_SCAN) begin
                        s1_v   <= 1'b1;
                        s1_d       <= d_scan;
                        ldlh_raddr <= d_scan;
                        s1_oob <= (mx_plus_d >= IMG_W_H);
                        s1_h0  <= popcnt16(ca0_r ^ cb0_q);
                        s1_h1  <= popcnt16(ca1_r ^ cb1_q);
                        s1_h2  <= popcnt16(ca2_r ^ cb2_q);
                        s1_h3  <= popcnt16(ca3_r ^ cb3_q);
                        s1_h4  <= popcnt16(ca4_r ^ cb4_q);
                        s1_hist <= col_q;

                        s1_lh_m1  <= lh_dm1;  s1_lh_0  <= lh_d0;  s1_lh_p1  <= (d_scan == MAX_DISP_H) ? 8'd255 : lh_prev_q;
                        s1_lv_m1  <= lv_dm1;  s1_lv_0  <= lv_d0;  s1_lv_p1  <= (d_scan == MAX_DISP_H) ? 8'd255 : lv_q;
                        s1_ldl_m1 <= ldl_dm1; s1_ldl_0 <= ldl_d0; s1_ldl_p1 <= (d_scan == MAX_DISP_H) ? 8'd255 : ldl_q;
                        s1_ldr_m1 <= ldr_dm1; s1_ldr_0 <= ldr_d0; s1_ldr_p1 <= (d_scan == MAX_DISP_H) ? 8'd255 : ldr_q;

                        // 移位寄存器前进
                        lh_dm1  <= lh_d0;  lh_d0  <= lh_prev_q;
                        lv_dm1  <= lv_d0;  lv_d0  <= lv_q;
                        ldl_dm1 <= ldl_d0; ldl_d0 <= ldl_q;
                        ldr_dm1 <= ldr_d0; ldr_d0 <= ldr_q;

                        // 提前发起后续 BSRAM 读地址
                        if (d_scan + 7'd3 <= MAX_DISP_H) begin
                            lh_raddr  <= d_scan + 7'd3;
                            lv_raddr  <= {mx[7:0], d_scan + 7'd3};
                            ldl_raddr <= {mx_m1,   d_scan + 7'd3};
                            ldr_raddr <= {mx_p1,   d_scan + 7'd3};
                        end
                        if (d_scan + 7'd2 <= MAX_DISP_H) begin
                            col_raddr  <= d_scan + 7'd2;
                            cb_rd_addr <= (mx + {2'b00, d_scan} + 9'd2 < IMG_W_H)
                                          ? (mx[7:0] + {1'b0, d_scan} + 8'd2)
                                          : (IMG_W_H[7:0] - 8'd1);
                        end
                    end else begin
                        s1_v <= 1'b0;
                    end

                    // === Stage 2: 5x5 盒式代价聚合 + 4 路径第一级 min ===
                    s2_v   <= s1_v;
                    s2_d   <= s1_d;
                    s2_oob <= s1_oob;
                    if (s1_v) begin
                        col_we    <= 1'b1;
                        col_waddr <= s1_d;
                        col_wdata <= {h_c2, h_c1, h_c0, s1_col_sum};

                        s2_box <= s1_oob ? 9'd144 : s1_box_sum;
                        s2_c   <= s1_oob ? 7'd72  : s1_box_sum[7:1];
                        s2_ldlh_prev <= ldlh_prev_q;

                        s2_hm1  <= min2_9({1'b0, s1_lh_0},              {1'b0, s1_lh_m1}  + {1'b0, SGM_P1});
                        s2_hm2  <= min2_9({1'b0, s1_lh_p1} + {1'b0, SGM_P1}, {1'b0, min_h_prev}  + {1'b0, SGM_P2});

                        s2_vm1  <= min2_9({1'b0, s1_lv_0},              {1'b0, s1_lv_m1}  + {1'b0, SGM_P1});
                        s2_vm2  <= min2_9({1'b0, s1_lv_p1} + {1'b0, SGM_P1}, {1'b0, min_v_prev}  + {1'b0, SGM_P2});

                        s2_dlm1 <= min2_9({1'b0, s1_ldl_0},             {1'b0, s1_ldl_m1} + {1'b0, SGM_P1});
                        s2_dlm2 <= min2_9({1'b0, s1_ldl_p1}+ {1'b0, SGM_P1}, {1'b0, min_dl_prev} + {1'b0, SGM_P2});

                        s2_drm1 <= min2_9({1'b0, s1_ldr_0},             {1'b0, s1_ldr_m1} + {1'b0, SGM_P1});
                        s2_drm2 <= min2_9({1'b0, s1_ldr_p1}+ {1'b0, SGM_P1}, {1'b0, min_dr_prev} + {1'b0, SGM_P2});
                    end

                    // === Stage 2A: 锁存 4 路径第二级 min ===
                    s2a_v   <= s2_v;
                    s2a_d   <= s2_d;
                    s2a_oob <= s2_oob;
                    if (s2_v) begin
                        s2a_m_h       <= s2_m_h;
                        s2a_m_v       <= s2_m_v;
                        s2a_m_dl      <= s2_m_dl;
                        s2a_m_dr      <= s2_m_dr;
                        s2a_c         <= s2_c;
                        s2a_box       <= s2_box;
                        s2a_ldlh_prev <= s2_ldlh_prev;
                    end

                    // === Stage 2B: 锁存 4 路径新 L_r (切断到 BSRAM 与求和树的组合链) ===
                    s2b_v   <= s2a_v;
                    s2b_d   <= s2a_d;
                    s2b_oob <= s2a_oob;
                    if (s2a_v) begin
                        s2b_lh        <= s2_lh_new;
                        s2b_lv        <= s2_lv_new;
                        s2b_ldl       <= s2_ldl_new;
                        s2b_ldr       <= s2_ldr_new;
                        s2b_box       <= s2a_box;
                        s2b_ldlh_prev <= s2a_ldlh_prev;
                    end

                    // === Stage 3: 4 路径 BSRAM 写回 + 总代价 S(x,y,d) (纯寄存器直连) ===
                    s3_v   <= s2b_v;
                    s3_d   <= s2b_d;
                    s3_oob <= s2b_oob;
                    if (s2b_v) begin
                        lh_waddr <= s2b_d;
                        lh_wdata <= s2b_lh;
                        if (sgm_bank) lh_we_a <= 1'b1;
                        else          lh_we_b <= 1'b1;

                        lv_we    <= 1'b1;
                        lv_waddr <= {mx[7:0], s2b_d};
                        lv_wdata <= s2b_lv;

                        ldr_we    <= 1'b1;
                        ldr_waddr <= {mx[7:0], s2b_d};
                        ldr_wdata <= s2b_ldr;

                        ldlh_waddr <= s2b_d;
                        ldlh_wdata <= s2b_ldl;
                        if (sgm_bank) ldlh_we_0 <= 1'b1;
                        else          ldlh_we_1 <= 1'b1;

                        if (mx != 9'd0) begin
                            ldl_we    <= 1'b1;
                            ldl_waddr <= {mx_m1, s2b_d};
                            ldl_wdata <= s2b_ldlh_prev;
                        end

                        if (s2b_lh  < min_h_curr)  min_h_curr  <= s2b_lh;
                        if (s2b_lv  < min_v_curr)  min_v_curr  <= s2b_lv;
                        if (s2b_ldl < min_dl_curr) min_dl_curr <= s2b_ldl;
                        if (s2b_ldr < min_dr_curr) min_dr_curr <= s2b_ldr;

                        s3_scost <= s2b_scost_sum;
                        s3_box   <= s2b_box;
                    end

                    // === Stage 4: WTA + 唯一性检查 (|d - best_d| > 1) ===
                    s4_v <= s3_v;
                    if (s3_v && !s3_oob) begin
                        if (s3_scost < best_cost) begin
                            if (best_cost != 10'd1023 && (s3_d > best_d + 7'd1))
                                second_cost <= best_cost;
                            best_cost <= s3_scost;
                            best_d    <= s3_d;
                            best_box  <= s3_box;
                        end else if ((s3_d > best_d + 7'd1) && (s3_scost < second_cost)) begin
                            second_cost <= s3_scost;
                        end
                    end

                    // 状态推进
                    if (st == S_M_SCAN) begin
                        if (d_scan == MAX_DISP_H)
                            st <= S_M_END1;
                        else
                            d_scan <= d_scan + 7'd1;
                    end else if (st == S_M_END1) st <= S_M_END2;
                    else if (st == S_M_END2)     st <= S_M_END3;
                    else if (st == S_M_END3)     st <= S_M_END4;
                    else if (st == S_M_END4)     st <= S_M_END5;
                    else if (st == S_M_END5)     st <= S_M_END6;
                    else                         st <= S_M_FIN;
                end

                // ---- 4) 当前像素匹配结果落盘 + 更新 min 行缓冲 ----
                S_M_FIN: begin
                    // 保存当前像素的 4 路径 min 值
                    min_h_prev <= min_h_curr;

                    minv_we    <= 1'b1;
                    minv_waddr <= mx[7:0];
                    minv_wdata <= min_v_curr;

                    mindr_we    <= 1'b1;
                    mindr_waddr <= mx[7:0];
                    mindr_wdata <= min_dr_curr;

                    // DL 的 min 延迟 1 像素写回 min_dl_row[x-1]
                    if (mx != 9'd0) begin
                        mindl_we    <= 1'b1;
                        mindl_waddr <= mx_m1;
                        mindl_wdata <= min_dl_hold;
                    end
                    min_dl_hold <= min_dl_curr;

                    // 唯一性 + 400-bit 原始盒式代价双重有效性门控 (同步写入引导亮度 yl*)
                    dl_wr_addr <= mx[7:0];
                    yl_wr_data <= pick5_8(ls2, la0_q, la1_q, la2_q, la3_q, la4_q);
                    if ((best_box <= BOX_MAX) &&
                        (second_cost >= best_cost + UNIQ_MIN)) begin
                        dl_wr_data <= (best_d == 7'd0) ? 7'd1 : best_d;
                    end else begin
                        dl_wr_data <= 7'd0;
                        if (inv_sub_cnt + 12'd1 >= INV_STEP) begin
                            inv_sub_cnt <= 12'd0;
                            if (inv_pct_acc < 8'd100) inv_pct_acc <= inv_pct_acc + 8'd1;
                        end else begin
                            inv_sub_cnt <= inv_sub_cnt + 12'd1;
                        end
                    end

                    if (y_out == 10'd0)
                        dl_we <= 3'b111;
                    else
                        dl_we <= (3'b001 << dl_wr_slot);

                    if (mx == IMG_W_H - 9'd1) begin
                        dl_rd_addr     <= 8'd0;
                        wx             <= 9'd0;
                        wr_beat        <= 5'd0;
                        wr_pix         <= 4'd0;
                        med_prev_valid <= 7'd0;
                        prime_cnt      <= 3'd0;
                        st             <= S_WR_PRIME;
                    end else begin
                        mx         <= mx + 9'd1;
                        sgm_bank   <= ~sgm_bank;
                        ca_rd_addr <= mx[7:0] + 8'd1;
                        st         <= S_M_INIT0;
                    end
                end

                // ---- 5) 3x3 2D 中值滤波 + 2x 水平复原 (200->400) + 伪彩色写回 DDR ----
                S_WR_PRIME: begin
                    if (prime_cnt == 3'd0) begin
                        dl_rd_addr <= 8'd1;
                        prime_cnt  <= 3'd1;
                    end else begin
                        med_r0_0 <= dl0_q; med_r0_1 <= dl0_q;
                        med_r1_0 <= dl1_q; med_r1_1 <= dl1_q;
                        med_r2_0 <= dl2_q; med_r2_1 <= dl2_q;
                        yl_r0_0  <= yl0_q; yl_r0_1  <= yl0_q;
                        yl_r1_0  <= yl1_q; yl_r1_1  <= yl1_q;
                        yl_r2_0  <= yl2_q; yl_r2_1  <= yl2_q;
                        dl_rd_addr <= 8'd2;
                        st         <= S_WR_MED;
                    end
                end

                S_WR_MED: begin
                    // Stage 1: 锁存 3x3 视差窗 + 3x3 引导亮度窗 + 计算 3 行中值
                    med_r0_m <= m_row0;
                    med_r1_m <= m_row1;
                    med_r2_m <= m_row2;

                    jb_d00 <= med_r0_0; jb_d01 <= med_r0_1; jb_d02 <= dl0_q;
                    jb_d10 <= med_r1_0; jb_d11 <= med_r1_1; jb_d12 <= dl1_q;
                    jb_d20 <= med_r2_0; jb_d21 <= med_r2_1; jb_d22 <= dl2_q;

                    // 以中心像素亮度 yl_r1_1 为引导计算 9 点联合双边权重 (无效点 d==0 权重=0)
                    jb_w00 <= luma_wt4(abs_diff8(yl_r0_0, yl_r1_1), med_r0_0);
                    jb_w01 <= luma_wt4(abs_diff8(yl_r0_1, yl_r1_1), med_r0_1);
                    jb_w02 <= luma_wt4(abs_diff8(yl0_q,   yl_r1_1), dl0_q);
                    jb_w10 <= luma_wt4(abs_diff8(yl_r1_0, yl_r1_1), med_r1_0);
                    jb_w11 <= (med_r1_1 == 7'd0) ? 4'd0 : 4'd15;
                    jb_w12 <= luma_wt4(abs_diff8(yl1_q,   yl_r1_1), dl1_q);
                    jb_w20 <= luma_wt4(abs_diff8(yl_r2_0, yl_r1_1), med_r2_0);
                    jb_w21 <= luma_wt4(abs_diff8(yl_r2_1, yl_r1_1), med_r2_1);
                    jb_w22 <= luma_wt4(abs_diff8(yl2_q,   yl_r1_1), dl2_q);

                    med_r0_0 <= med_r0_1; med_r0_1 <= dl0_q;
                    med_r1_0 <= med_r1_1; med_r1_1 <= dl1_q;
                    med_r2_0 <= med_r2_1; med_r2_1 <= dl2_q;
                    yl_r0_0  <= yl_r0_1;  yl_r0_1  <= yl0_q;
                    yl_r1_0  <= yl_r1_1;  yl_r1_1  <= yl1_q;
                    yl_r2_0  <= yl_r2_1;  yl_r2_1  <= yl2_q;

                    if (wx + 9'd3 < IMG_W_H)
                        dl_rd_addr <= wx[7:0] + 8'd3;
                    else
                        dl_rd_addr <= IMG_W_H[7:0] - 8'd1;

                    st <= S_WR_MED2;
                end

                S_WR_MED2: begin
                    // Stage 2: 3 行中值取列中值 + 分行累加加权视差 (极浅逻辑层级)
                    jb_med_r <= m_3x3;
                    if (m_3x3 != 7'd0)
                        med_prev_valid <= m_3x3;
                    jb_num_r0 <= (jb_w00 * jb_d00) + (jb_w01 * jb_d01) + (jb_w02 * jb_d02);
                    jb_num_r1 <= (jb_w10 * jb_d10) + (jb_w11 * jb_d11) + (jb_w12 * jb_d12);
                    jb_num_r2 <= (jb_w20 * jb_d20) + (jb_w21 * jb_d21) + (jb_w22 * jb_d22);
                    jb_den_r0 <= jb_w00 + jb_w01 + jb_w02;
                    jb_den_r1 <= jb_w10 + jb_w11 + jb_w12;
                    jb_den_r2 <= jb_w20 + jb_w21 + jb_w22;
                    st <= S_WR_JB1;
                end

                S_WR_JB1: begin
                    // Stage 3: 3 行部分和合并 + 3x3 邻域一致性计数 (多数派去孤立碎点)
                    jb_num <= jb_num_r0 + jb_num_r1 + jb_num_r2;
                    jb_den <= jb_den_r0 + jb_den_r1 + jb_den_r2;
                    jb_agree_cnt <= (agree4(jb_d00, jb_med_r) + agree4(jb_d01, jb_med_r) + agree4(jb_d02, jb_med_r)) +
                                    (agree4(jb_d10, jb_med_r) + agree4(jb_d11, jb_med_r) + agree4(jb_d12, jb_med_r)) +
                                    (agree4(jb_d20, jb_med_r) + agree4(jb_d21, jb_med_r) + agree4(jb_d22, jb_med_r));
                    st <= S_WR_JB2;
                end

                S_WR_JB2: begin
                    // Stage 4: 有效性/小空洞补全门控 (大死区保持纯黑，绝不造假深度)
                    // 忠于原始匹配 + 多数派去噪：无效中心(黑区/黑边)绝不强行填洞，且 3x3 至少 5/9 邻域一致才保留
                    if ((jb_den == 8'd0) || (jb_d11 == 7'd0) || (jb_med_r == 7'd0) || (jb_agree_cnt < 4'd5)) begin
                        d_out_r <= 7'd0;
                        st      <= S_WR_RGB;
                    end else begin
                        div_rem <= {8'd0, jb_num[14:8]};
                        div_den <= jb_den;
                        div_q   <= 7'd0;
                        div_cnt <= 4'd7;
                        st      <= S_WR_DIV;
                    end
                end

                S_WR_DIV: begin
                    // 8 周期无 DSP 恢复式除法 (精确计算 jb_num / jb_den，结果钳位 0..111)
                    if ({div_rem[13:0], jb_num[div_cnt]} >= {7'd0, div_den}) begin
                        div_rem <= {div_rem[13:0], jb_num[div_cnt]} - {7'd0, div_den};
                        div_q   <= {div_q[5:0], 1'b1};
                    end else begin
                        div_rem <= {div_rem[13:0], jb_num[div_cnt]};
                        div_q   <= {div_q[5:0], 1'b0};
                    end
                    if (div_cnt == 4'd0) begin
                        if (({div_rem[13:0], jb_num[0]} >= {7'd0, div_den}) && ({div_q[5:0], 1'b1} > 7'd111))
                            d_out_r <= 7'd111;
                        else if (({div_rem[13:0], jb_num[0]} < {7'd0, div_den}) && ({div_q[5:0], 1'b0} > 7'd111))
                            d_out_r <= 7'd111;
                        else
                            d_out_r <= (({div_rem[13:0], jb_num[0]} >= {7'd0, div_den}) ?
                                        {div_q[5:0], 1'b1} : {div_q[5:0], 1'b0});
                        st <= S_WR_RGB;
                    end else begin
                        div_cnt <= div_cnt - 4'd1;
                    end
                end

                S_WR_RGB: begin
                    cmap_v_r    <= disp_to_v8(d_out_r, adapt_valid, adapt_lo, adapt_scale_q6);
                    cmap_zero_r <= (d_out_r == 7'd0);
                    if (d_out_r != 7'd0) begin
                        hist[d_out_r[6:2]] <= hist[d_out_r[6:2]] + 17'd1;
                        valid_cnt_f        <= valid_cnt_f + 17'd1;
                    end
                    st <= S_WR_RGB2;
                end

                S_WR_RGB2: begin
                    wr_pack <= {rgb_out_w, rgb_out_w, wr_pack[255:32]};
                    if (wr_pix == 4'd14) begin
                        wr_pix <= 4'd0;
                        wx     <= wx + 9'd1;
                        st     <= S_WR_DDR;
                    end else begin
                        wr_pix <= wr_pix + 4'd2;
                        wx     <= wx + 9'd1;
                        st     <= S_WR_MED;
                    end
                end

                S_WR_DDR: begin
                    wr_req  <= 1'b1;
                    wr_addr <= {wr_beat_addr[25:0], 3'b000};
                    wr_data <= wr_pack;
                    if (wr_ack) begin
                        wr_req <= 1'b0;
                        if (wr_beat == LINE_BEATS[4:0] - 5'd1) begin
                            if (y_out == IMG_H - 10'd1) begin
                                // 帧尾 16 拍扫描直方图，更新下一帧 P3..P97 自适应色带范围
                                hist_idx    <= 5'd0;
                                hist_cum    <= 17'd0;
                                hist_lo_thr <= (valid_cnt_f >> 5);
                                hist_hi_thr <= valid_cnt_f - (valid_cnt_f >> 5);
                                hist_lo_bin <= 5'd0;
                                hist_hi_bin <= 5'd31;
                                hist_lo_got <= 1'b0;
                                hist_hi_got <= 1'b0;
                                st          <= S_HIST_SCAN;
                            end else begin
                                y_out       <= y_out + 10'd1;
                                cen_wr_slot <= inc_mod5(cen_wr_slot);
                                dl_wr_slot  <= inc_mod3(dl_wr_slot);
                                if (y_out + 10'd3 < IMG_H) begin
                                    ls0       <= ls1;
                                    ls1       <= ls2;
                                    ls2       <= ls3;
                                    ls3       <= ls4;
                                    ls4       <= inc_mod5(load_slot);
                                    load_slot <= inc_mod5(load_slot);
                                    y_load    <= y_out + 10'd3;
                                    load_side <= 1'b0;
                                    beat      <= 5'd0;
                                    st        <= S_RD_REQ;
                                end else begin
                                    ls0          <= ls1;
                                    ls1          <= ls2;
                                    ls2          <= ls3;
                                    ls3          <= ls4;
                                    line_rd_addr <= 8'd0;
                                    cx           <= 9'd0;
                                    prime_cnt    <= 3'd0;
                                    st           <= S_CEN_PRIME;
                                end
                            end
                        end else begin
                            wr_beat <= wr_beat + 5'd1;
                            st      <= S_WR_MED;
                        end
                    end
                end

                S_HIST_SCAN: begin
                    if (!hist_lo_got && ((hist_cum + hist[hist_idx]) >= hist_lo_thr)) begin
                        hist_lo_bin <= hist_idx;
                        hist_lo_got <= 1'b1;
                    end
                    if (!hist_hi_got && ((hist_cum + hist[hist_idx]) >= hist_hi_thr)) begin
                        hist_hi_bin <= hist_idx;
                        hist_hi_got <= 1'b1;
                    end
                    hist_cum <= hist_cum + hist[hist_idx];
                    if (hist_idx == 5'd31) begin
                        if (valid_cnt_f >= 17'd1024) begin
                            adapt_valid    <= 1'b1;
                            adapt_lo       <= {hist_lo_bin, 2'b00};
                            adapt_scale_q6 <= scale_q6_lut((hist_hi_bin > hist_lo_bin) ?
                                                            (hist_hi_bin - hist_lo_bin) : 5'd4);
                        end else begin
                            adapt_valid <= 1'b0;
                        end
                        invalid_pct <= inv_pct_acc;
                        done        <= 1'b1;
                        busy        <= 1'b0;
                        st          <= S_IDLE;
                    end else begin
                        hist_idx <= hist_idx + 5'd1;
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
