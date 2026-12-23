// =====================================================================
// stereo_core_v2 —— v2.2 严格 Gowin 1W1R 同步 BSRAM 版立体匹配核
//   算法严格对齐 tools/fpga_depth_golden.py (commit 9a08a0d)：
//     1) 2x 水平盒式均值降采样 (400 -> 200 列)，左目坐标系 x_R = x_L - d
//     2) 5x5 对称 16-bit Census 汉明距盒式聚合 (0..90)
//        + 3x3 水平梯度 |I(x+1)-I(x-1)| 绝对差 (0..36) -> 免疫双目自动曝光/白平衡差
//     3) 5 路径流式 SGM (L->R, T->B, TL->BR, TR->BL + 行内 R->L) + 边缘自适应 P2
//        - 平坦区强平滑 P2_FLAT=88，亮度边缘弱罚 P2_EDGE=20
//     4) 比值唯一性 (sec - best > max(5, best >> UNIQ_SHIFT))
//        + 同遍免费维护右目最小代价表 (min_cost_r[x_R], best_d_r[x_R])
//        + 行尾真 LRC 左右一致性校验 (|d_L - d_R| <= LRC_TOL)
//     5) 非补洞 3x3 掩膜中值 + 5/9 同值门控（中心为 0 永远输出纯黑 0，忠于原始黑边）
//     6) 32-bin 帧间自适应 P3..P97 拉伸 + Turbo RGB565 输出（倒数查表，零除法器）
//
//   Gowin BSRAM 综合铁律（彻底杜绝 IF0007 / IF0008）：
//     - 所有 (* syn_ramstyle = "block_ram" *) 数组均独立放在无复位的
//       always @(posedge clk) 中，严格 1 写端口 (we/waddr/wdata) + 1 同步读端口 (raddr/q)
//     - 零同拍多地址读取、零异步读取、零函数读取、零复位清零循环
//     - 3-tap 移位寄存器实现 d-1 / d / d+1 滑动，5 拍窗口累加实现 5x5 代价
// =====================================================================
`timescale 1ns / 1ps

module stereo_core_v2 #(
    parameter [9:0] IMG_W       = 10'd400,
    parameter [9:0] IMG_H       = 10'd480,
    parameter [9:0] LINE_BEATS  = 10'd25,
    parameter [6:0] MAX_DISP_H  = 7'd111,   // 半分辨最大视差索引 0..111 (112 档)
    parameter [7:0] SGM_P1      = 8'd10,
    parameter [7:0] SGM_P2_FLAT = 8'd88,
    parameter [7:0] SGM_P2_EDGE = 8'd20,
    parameter [7:0] EDGE_THR    = 8'd8,
    parameter [2:0] UNIQ_SHIFT  = 3'd4,     // best >> 4 (6.25% 比值唯一性)
    parameter [3:0] LRC_TOL     = 4'd2,
    parameter [3:0] MIN_AGREE   = 4'd5,
    parameter [6:0] AGREE_DIFF  = 7'd3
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
    localparam integer W_H      = (IMG_W >> 1);    // 200
    localparam integer D_CNT    = MAX_DISP_H + 1;  // 112
    localparam integer ROW_SIZE = W_H * D_CNT;     // 22400

    // =================================================================
    // 1) 全部严格 1W1R 同步 BSRAM 数组与端口信号
    // =================================================================
    // -- 5 行旋转亮度 --
    (* syn_ramstyle = "block_ram" *) reg [7:0] yl0 [0:255], yl1 [0:255], yl2 [0:255], yl3 [0:255], yl4 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] yr0 [0:255], yr1 [0:255], yr2 [0:255], yr3 [0:255], yr4 [0:255];
    reg        yl0_we, yl1_we, yl2_we, yl3_we, yl4_we;
    reg        yr0_we, yr1_we, yr2_we, yr3_we, yr4_we;
    reg [7:0]  y_wa, y_wd, yl_ra, yr_ra;
    reg [7:0]  yl0_q, yl1_q, yl2_q, yl3_q, yl4_q;
    reg [7:0]  yr0_q, yr1_q, yr2_q, yr3_q, yr4_q;

    // -- 5 行旋转 16-bit Census --
    (* syn_ramstyle = "block_ram" *) reg [15:0] cl0 [0:255], cl1 [0:255], cl2 [0:255], cl3 [0:255], cl4 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [15:0] cr0 [0:255], cr1 [0:255], cr2 [0:255], cr3 [0:255], cr4 [0:255];
    reg        c0_we, c1_we, c2_we, c3_we, c4_we;
    reg [7:0]  c_wa, cl_ra, cr_ra;
    reg [15:0] cl_wd, cr_wd;
    reg [15:0] cl0_q, cl1_q, cl2_q, cl3_q, cl4_q;
    reg [15:0] cr0_q, cr1_q, cr2_q, cr3_q, cr4_q;

    // -- 3 行旋转 6-bit 有符号水平梯度 x-Sobel --
    (* syn_ramstyle = "block_ram" *) reg [5:0] gxl0 [0:255], gxl1 [0:255], gxl2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [5:0] gxr0 [0:255], gxr1 [0:255], gxr2 [0:255];
    reg        g0_we, g1_we, g2_we;
    reg [7:0]  g_wa, gxl_ra, gxr_ra;
    reg [5:0]  gxl_wd, gxr_wd;
    reg [5:0]  gxl0_q, gxl1_q, gxl2_q;
    reg [5:0]  gxr0_q, gxr1_q, gxr2_q;

    // -- 大型行代价 / 4 路径和 / 3 跨行 SGM 路径缓存 (22400 深度) --
    (* syn_ramstyle = "block_ram" *) reg [6:0] cost_row [0:ROW_SIZE-1];
    (* syn_ramstyle = "block_ram" *) reg [9:0] s4_row   [0:ROW_SIZE-1];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lv_buf   [0:ROW_SIZE-1];
    (* syn_ramstyle = "block_ram" *) reg [7:0] ldl_buf  [0:ROW_SIZE-1];
    (* syn_ramstyle = "block_ram" *) reg [7:0] ldr_buf  [0:ROW_SIZE-1];

    reg        cost_we, s4_we, lv_we, ldl_we, ldr_we;
    reg [14:0] cost_wa, cost_ra, s4_wa, s4_ra;
    reg [14:0] lv_wa, lv_ra, ldl_wa, ldl_ra, ldr_wa, ldr_ra;
    reg [6:0]  cost_wd, cost_q;
    reg [9:0]  s4_wd, s4_q;
    reg [7:0]  lv_wd, lv_q, ldl_wd, ldl_q, ldr_wd, ldr_q;

    // -- 单列水平 SGM 乒乓向量 (128x8) --
    (* syn_ramstyle = "block_ram" *) reg [7:0] lh_a  [0:127], lh_b  [0:127];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lhr_a [0:127], lhr_b [0:127];
    reg        lha_we, lhb_we, lhra_we, lhrb_we;
    reg [6:0]  lh_wa, lh_ra, lhr_wa, lhr_ra;
    reg [7:0]  lh_wd, lha_q, lhb_q, lhr_wd, lhra_q, lhrb_q;

    // -- 行级标量表 (256 深度) --
    (* syn_ramstyle = "block_ram" *) reg [7:0]  min_v_row   [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  min_dl_row  [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  min_dr_row  [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  prev_yl_row [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  cur_yl_row  [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  cur_yr_row  [0:255];
    reg        mv_we, mdl_we, mdr_we, pyl_we, cyl_we, cyr_we;
    reg [7:0]  mv_wa, mv_ra, mv_wd, mv_q;
    reg [7:0]  mdl_wa, mdl_ra, mdl_wd, mdl_q;
    reg [7:0]  mdr_wa, mdr_ra, mdr_wd, mdr_q;
    reg [7:0]  pyl_wa, pyl_ra, pyl_wd, pyl_q;
    reg [7:0]  cyl_wa, cyl_ra, cyl_wd, cyl_q;
    reg [7:0]  cyr_wa, cyr_ra, cyr_wd, cyr_q;

    // -- LRC 行表 / 非补洞 3 行中值 / 输出行 / 临时总代价 (256 深度) --
    (* syn_ramstyle = "block_ram" *) reg [6:0]  d_l_row       [0:255];
    (* syn_ramstyle = "block_ram" *) reg [10:0] min_cost_r    [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  best_d_r      [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl0           [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl1           [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl2           [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  out_row       [0:255];
    (* syn_ramstyle = "block_ram" *) reg [10:0] scost_row_tmp [0:127];

    reg        dlr_we, mcr_we, bdr_we, d0_we, d1_we, d2_we, out_we, sct_we;
    reg [7:0]  dlr_wa, dlr_ra, mcr_wa, mcr_ra, bdr_wa, bdr_ra;
    reg [7:0]  dl_wa, dl_ra, out_wa, out_ra;
    reg [6:0]  sct_wa, sct_ra;
    reg [6:0]  dlr_wd, dlr_q, bdr_wd, bdr_q, dl_wd, d0_q, d1_q, d2_q, out_wd, out_q;
    reg [10:0] mcr_wd, mcr_q, sct_wd, sct_q;

    // 独立无复位同步 BSRAM 进程（100% 匹配 Gowin 推断模板）
    always @(posedge clk) begin
        if (yl0_we) yl0[y_wa] <= y_wd; yl0_q <= yl0[yl_ra];
        if (yl1_we) yl1[y_wa] <= y_wd; yl1_q <= yl1[yl_ra];
        if (yl2_we) yl2[y_wa] <= y_wd; yl2_q <= yl2[yl_ra];
        if (yl3_we) yl3[y_wa] <= y_wd; yl3_q <= yl3[yl_ra];
        if (yl4_we) yl4[y_wa] <= y_wd; yl4_q <= yl4[yl_ra];

        if (yr0_we) yr0[y_wa] <= y_wd; yr0_q <= yr0[yr_ra];
        if (yr1_we) yr1[y_wa] <= y_wd; yr1_q <= yr1[yr_ra];
        if (yr2_we) yr2[y_wa] <= y_wd; yr2_q <= yr2[yr_ra];
        if (yr3_we) yr3[y_wa] <= y_wd; yr3_q <= yr3[yr_ra];
        if (yr4_we) yr4[y_wa] <= y_wd; yr4_q <= yr4[yr_ra];

        if (c0_we) begin cl0[c_wa] <= cl_wd; cr0[c_wa] <= cr_wd; end
        cl0_q <= cl0[cl_ra]; cr0_q <= cr0[cr_ra];
        if (c1_we) begin cl1[c_wa] <= cl_wd; cr1[c_wa] <= cr_wd; end
        cl1_q <= cl1[cl_ra]; cr1_q <= cr1[cr_ra];
        if (c2_we) begin cl2[c_wa] <= cl_wd; cr2[c_wa] <= cr_wd; end
        cl2_q <= cl2[cl_ra]; cr2_q <= cr2[cr_ra];
        if (c3_we) begin cl3[c_wa] <= cl_wd; cr3[c_wa] <= cr_wd; end
        cl3_q <= cl3[cl_ra]; cr3_q <= cr3[cr_ra];
        if (c4_we) begin cl4[c_wa] <= cl_wd; cr4[c_wa] <= cr_wd; end
        cl4_q <= cl4[cl_ra]; cr4_q <= cr4[cr_ra];

        if (g0_we) begin gxl0[g_wa] <= gxl_wd; gxr0[g_wa] <= gxr_wd; end
        gxl0_q <= gxl0[gxl_ra]; gxr0_q <= gxr0[gxr_ra];
        if (g1_we) begin gxl1[g_wa] <= gxl_wd; gxr1[g_wa] <= gxr_wd; end
        gxl1_q <= gxl1[gxl_ra]; gxr1_q <= gxr1[gxr_ra];
        if (g2_we) begin gxl2[g_wa] <= gxl_wd; gxr2[g_wa] <= gxr_wd; end
        gxl2_q <= gxl2[gxl_ra]; gxr2_q <= gxr2[gxr_ra];

        if (cost_we) cost_row[cost_wa] <= cost_wd;
        cost_q <= cost_row[cost_ra];

        if (s4_we) s4_row[s4_wa] <= s4_wd;
        s4_q <= s4_row[s4_ra];

        if (lv_we)  lv_buf[lv_wa]   <= lv_wd;
        lv_q  <= lv_buf[lv_ra];
        if (ldl_we) ldl_buf[ldl_wa] <= ldl_wd;
        ldl_q <= ldl_buf[ldl_ra];
        if (ldr_we) ldr_buf[ldr_wa] <= ldr_wd;
        ldr_q <= ldr_buf[ldr_ra];

        if (lha_we)  lh_a[lh_wa]   <= lh_wd;  lha_q  <= lh_a[lh_ra];
        if (lhb_we)  lh_b[lh_wa]   <= lh_wd;  lhb_q  <= lh_b[lh_ra];
        if (lhra_we) lhr_a[lhr_wa] <= lhr_wd; lhra_q <= lhr_a[lhr_ra];
        if (lhrb_we) lhr_b[lhr_wa] <= lhr_wd; lhrb_q <= lhr_b[lhr_ra];

        if (mv_we)  min_v_row[mv_wa]     <= mv_wd;  mv_q  <= min_v_row[mv_ra];
        if (mdl_we) min_dl_row[mdl_wa]   <= mdl_wd; mdl_q <= min_dl_row[mdl_ra];
        if (mdr_we) min_dr_row[mdr_wa]   <= mdr_wd; mdr_q <= min_dr_row[mdr_ra];
        if (pyl_we) prev_yl_row[pyl_wa]  <= pyl_wd; pyl_q <= prev_yl_row[pyl_ra];
        if (cyl_we) cur_yl_row[cyl_wa]   <= cyl_wd; cyl_q <= cur_yl_row[cyl_ra];
        if (cyr_we) cur_yr_row[cyr_wa]   <= cyr_wd; cyr_q <= cur_yr_row[cyr_ra];

        if (dlr_we) d_l_row[dlr_wa]      <= dlr_wd; dlr_q <= d_l_row[dlr_ra];
        if (mcr_we) min_cost_r[mcr_wa]   <= mcr_wd; mcr_q <= min_cost_r[mcr_ra];
        if (bdr_we) best_d_r[bdr_wa]     <= bdr_wd; bdr_q <= best_d_r[bdr_ra];
        if (d0_we)  dl0[dl_wa]           <= dl_wd;  d0_q  <= dl0[dl_ra];
        if (d1_we)  dl1[dl_wa]           <= dl_wd;  d1_q  <= dl1[dl_ra];
        if (d2_we)  dl2[dl_wa]           <= dl_wd;  d2_q  <= dl2[dl_ra];
        if (out_we) out_row[out_wa]      <= out_wd; out_q <= out_row[out_ra];
        if (sct_we) scost_row_tmp[sct_wa] <= sct_wd; sct_q <= scost_row_tmp[sct_ra];
    end

    // =================================================================
    // 2) 纯组合辅助函数（零数组访问、零除法）
    // =================================================================
    function [4:0] popcnt16;
        input [15:0] v;
        reg [2:0] a, b, c, d;
        begin
            a = {2'b0, v[0]}  + {2'b0, v[1]}  + {2'b0, v[2]}  + {2'b0, v[3]};
            b = {2'b0, v[4]}  + {2'b0, v[5]}  + {2'b0, v[6]}  + {2'b0, v[7]};
            c = {2'b0, v[8]}  + {2'b0, v[9]}  + {2'b0, v[10]} + {2'b0, v[11]};
            d = {2'b0, v[12]} + {2'b0, v[13]} + {2'b0, v[14]} + {2'b0, v[15]};
            popcnt16 = {2'b0, a} + {2'b0, b} + {2'b0, c} + {2'b0, d};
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

    function [5:0] clip_gx;
        input signed [9:0] dv;
        begin
            if (dv > 10'sd31)       clip_gx = 6'sd31;
            else if (dv < -10'sd31) clip_gx = -6'sd31;
            else                    clip_gx = dv[5:0];
        end
    endfunction

    function [5:0] abs6_diff;
        input [5:0] a;
        input [5:0] b;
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
            c1 = {1'b0, p_m1}  + {1'b0, SGM_P1};
            c2 = {1'b0, p_p1}  + {1'b0, SGM_P1};
            c3 = {1'b0, p_min} + {1'b0, p2_eff};
            m_ab   = (c0 < c1) ? c0 : c1;
            m_cd   = (c2 < c3) ? c2 : c3;
            m_best = (m_ab < m_cd) ? m_ab : m_cd;
            raw_l  = {2'b0, ci} + {1'b0, m_best} - {2'b0, p_min};
            sgm_update = (raw_l > 10'd255) ? 8'd255 : raw_l[7:0];
        end
    endfunction


    function [8:0] sgm_m;
        input [7:0] p_same;
        input [7:0] p_m1;
        input [7:0] p_p1;
        input [7:0] p_min;
        input [7:0] p2_eff;
        reg [8:0] c0, c1, c2, c3, m_ab, m_cd;
        begin
            c0 = {1'b0, p_same};
            c1 = {1'b0, p_m1}  + {1'b0, SGM_P1};
            c2 = {1'b0, p_p1}  + {1'b0, SGM_P1};
            c3 = {1'b0, p_min} + {1'b0, p2_eff};
            m_ab = (c0 < c1) ? c0 : c1;
            m_cd = (c2 < c3) ? c2 : c3;
            sgm_m = (m_ab < m_cd) ? m_ab : m_cd;
        end
    endfunction

    function [15:0] disp_to_rgb565;
        input [6:0] val;
        input [6:0] lo;
        input [6:0] hi;
        input [8:0] inv_q8;
        input [1:0] sel;
        reg [6:0]  num;
        reg [15:0] prod;
        reg [7:0]  t;
        reg [4:0]  r5, b5;
        reg [5:0]  g6;
        begin
            if (val == 7'd0) begin
                disp_to_rgb565 = 16'h0000;
            end else begin
                if (val <= lo)      t = 8'd0;
                else if (val >= hi) t = 8'd255;
                else begin
                    num  = val - lo;
                    prod = num * inv_q8;
                    t    = (prod[15:8] > 8'd255) ? 8'd255 : prod[15:8];
                end
                if (sel == 2'd3) begin
                    r5 = t[7:3]; g6 = t[7:2]; b5 = t[7:3];
                end else begin
                    case (t[7:6])
                        2'b00: begin r5 = 5'd0;    g6 = t[5:0];         b5 = 5'd31;          end
                        2'b01: begin r5 = 5'd0;    g6 = 6'd63;          b5 = 5'd31 - t[5:1]; end
                        2'b10: begin r5 = t[5:1];  g6 = 6'd63;          b5 = 5'd0;           end
                        default: begin r5 = 5'd31; g6 = 6'd63 - t[5:0]; b5 = 5'd0;           end
                    endcase
                end
                disp_to_rgb565 = {r5, g6, b5};
            end
        end
    endfunction

    // =================================================================
    // 3) 主控状态机（严格 1 拍 1 次 BSRAM 读写，带 1 拍同步读延迟）
    // =================================================================
    localparam [6:0]
        S_IDLE       = 6'd0,
        S_CLR_ROW    = 6'd1,
        S_RD_A_REQ   = 6'd2,
        S_RD_A_WAIT  = 6'd3,
        S_RD_A_WR    = 6'd4,
        S_RD_B_REQ   = 6'd5,
        S_RD_B_WAIT  = 6'd6,
        S_RD_B_WR    = 6'd7,
        S_GX_ISSUE   = 6'd8,
        S_GX_CAP     = 6'd9,
        S_CEN_ISSUE  = 6'd10,
        S_CEN_WAIT   = 6'd11,
        S_CEN_CALC   = 6'd12,
        S_COST_ISS   = 6'd13,
        S_COST_WAIT  = 6'd43,
        S_COST_ACC   = 6'd14,
        S_COST_WR    = 6'd15,
        S_FWD_HDR    = 6'd16,
        S_FWD_HDR_W  = 6'd44,
        S_FWD_HDR2   = 6'd17,
        S_FWD_WAIT   = 6'd41,
        S_FWD_PRE    = 6'd18,
        S_FWD_STEP   = 6'd19,
        S_FWD_END    = 6'd20,
        S_BWD_CLR    = 6'd21,
        S_BWD_HDR    = 6'd22,
        S_BWD_HDR_W  = 6'd45,
        S_BWD_HDR2   = 6'd23,
        S_BWD_WAIT   = 6'd42,
        S_BWD_PRE    = 6'd24,
        S_BWD_STEP   = 6'd25,
        S_BWD_RWAIT  = 6'd46,
        S_BWD_RWR    = 6'd26,
        S_BWD_SEC    = 6'd27,
        S_BWD_END    = 6'd28,
        S_LRC_ISS    = 6'd29,
        S_LRC_W1     = 6'd47,
        S_LRC_ISS2   = 6'd30,
        S_LRC_W2     = 6'd48,
        S_LRC_CAP    = 6'd31,
        S_MED_ISS    = 6'd32,
        S_MED_WAIT   = 6'd49,
        S_MED_ACC    = 6'd33,
        S_MED_OUT    = 6'd34,
        S_WR_ISS     = 6'd35,
        S_WR_WAIT    = 6'd50,
        S_WR_CAP     = 6'd36,
        S_WR_REQ     = 6'd37,
        S_WR_ACK     = 6'd38,
        S_HIST_FIN   = 6'd39,
        S_DONE       = 6'd40,
        S_MED_CMP    = 6'd51,
        S_SORT0      = 6'd52,
        S_SORT1      = 6'd53,
        S_SORT2      = 6'd54,
        S_SORT3      = 6'd55,
        S_SORT4      = 6'd56,
        S_SORT5      = 6'd57,
        S_SORT6      = 6'd58,
        S_SORT7      = 6'd59,
        S_SORT8      = 6'd60,
        S_MED_SEL    = 6'd61,
        S_MED_PICK   = 6'd62,
        S_MED_HIST   = 6'd63,
        S_FWD_WRIT   = 7'd64,
        S_BWD_WRIT   = 7'd65,
        S_COST_FIN   = 7'd66,
        S_FWD_CALC2  = 7'd67,
        S_BWD_CALC2  = 7'd68,
        S_COST_SUM   = 7'd69,
        S_FWD_CALC3  = 7'd70,
        S_BWD_CALC3  = 7'd71;

    reg [6:0]   st;
    reg [9:0]   cur_y, out_y;
    reg [2:0]   ymod5, s0, s1, s2, s3, s4;
    reg [1:0]   ymod3, g0, g1, g2;
    reg [4:0]   beat_idx, w_beat;
    reg [3:0]   sub_i;
    reg [7:0]   x_idx;
    reg [6:0]   d_idx;
    reg [14:0]  row_addr;
    reg [255:0] rd_buf, wpack;

    // 3-tap GX 移位
    reg [7:0] gx_lm1, gx_lc, gx_lp1, gx_rm1, gx_rc, gx_rp1;
    // Census 5 拍水平窗
    reg [2:0]  cen_sub;
    reg [7:0]  cl_row_w [0:4][0:4];
    reg [7:0]  cr_row_w [0:4][0:4];
    // Cost 5 拍水平累加
    reg [2:0]  cost_dx;
    reg [8:0]  s_cen_acc, s_gx_acc;
    // SGM 3-tap 移位寄存器
    reg [7:0]  lh_m1, lh_c, lh_p1;
    reg [7:0]  lv_m1, lv_c, lv_p1;
    reg [7:0]  dl_m1, dl_c, dl_p1;
    reg [7:0]  dr_m1, dr_c, dr_p1;
    reg [7:0]  lhr_m1, lhr_c, lhr_p1;
    reg        lh_ping, lhr_ping;
    reg [7:0]  min_h_prev, min_h_next, min_hr_prev, min_hr_next;
    reg [7:0]  min_v_cur, min_v_next, min_dl_cur, min_dl_next, min_dr_cur, min_dr_next;
    reg [7:0]  p2_h_r, p2_v_r, p2_dl_r, p2_dr_r, p2_hr_r;
    reg [7:0]  yl_c_r, yl_m1_r;
    reg [6:0]  cost_c_r;
    reg [9:0]  s4_c_r;
    reg [10:0] best_c_l, sec_c_l, scost_cur, scost_cur_r;
    reg [6:0]  best_d_l, bwd_xr_r;
    reg [7:0]  lhr_p1_r;
    reg [7:0]  f_p1_h, f_p1_v, f_p1_dl, f_p1_dr;
    reg [7:0]  f_lh_n, f_lv_n, f_ldl_n, f_ldr_n;
    reg [7:0]  f_lhr_p1, f_lhr_n;
    reg [10:0] f_scost;
    reg [9:0]  nh_raw, nv_raw, ndl_raw, ndr_raw, nhr_raw, bwd_scost;
    reg [6:0]  f_cost_q8;
    reg [9:0]  f_s4_q8;
    reg [8:0]  f_mh, f_mv, f_mdl, f_mdr, f_mhr;
    reg [8:0]  f_mabh, f_mcdh, f_mabv, f_mcdv, f_mabdl, f_mcddl, f_mabdr, f_mcddr, f_mabhr, f_mcdhr;
    reg [9:0]  f_totcen, f_totgx;
    reg [8:0]  f_addcen, f_addgx;
    reg [4:0]  pc0, pc1, pc2, pc3, pc4;
    reg [8:0]  addcen_c;
    // LRC
    reg [6:0]  lrc_dl_r;
    // Median 3x3
    reg [1:0]  med_dx;
    reg [6:0]  med_w [0:8];
    reg [6:0]  med_c_r;
    reg [6:0]  srt [0:8];
    reg [8:0]  med_ag;
    reg [3:0]  srt_mcnt;
    reg [4:0]  srt_idx;
    reg        med_valid;
    reg [4:0]  hist_idx_r;
    // Histogram & stretch
    reg [15:0] hist_bin [0:31];
    reg [15:0] hist_tot;
    reg [19:0] invalid_cnt;
    reg [6:0]  str_lo, str_hi;
    reg [8:0]  str_inv_q8;
    reg [5:0]  hbin_i;
    reg [15:0] h_acc, thr_lo_cnt, thr_hi_cnt;
    reg [6:0]  next_lo, next_hi, next_span;

    // 临时组合变量
    integer    k, j;
    reg [7:0]  yc_l, yc_r, yn_l, yn_r, yavg;
    reg [15:0] cword_l, cword_r, pix_r;
    reg [7:0]  lh_n, lv_n, ldl_n, ldr_n, lhr_n;
    reg [10:0] uniq_thr;
    reg [6:0]  cen_c, ad_c, mv_n, mtmp;
    reg [6:0]  mvals [0:8];
    reg [3:0]  mcnt;
    reg [7:0]  cl_v0, cl_v1, cl_v2, cl_v3, cl_v4;
    reg [7:0]  cr_v0, cr_v1, cr_v2, cr_v3, cr_v4;
    reg [15:0] wcl0, wcl1, wcl2, wcl3, wcl4, wcr0, wcr1, wcr2, wcr3, wcr4;
    reg [5:0]  wgl0, wgl1, wgl2, wgr0, wgr1, wgr2;
    reg [8:0]  add_cen, add_gx;
    reg signed [9:0] sdx;
    reg [7:0]  xr_tmp;
    reg [7:0]  ra_clamp;

    // 组合槽位映射辅助 (不读任何 RAM)
    always @(*) begin
        s0 = (ymod5 == 3'd4) ? 3'd0 : (ymod5 + 3'd1);
        s1 = (s0    == 3'd4) ? 3'd0 : (s0    + 3'd1);
        s2 = (s1    == 3'd4) ? 3'd0 : (s1    + 3'd1);
        s3 = (s2    == 3'd4) ? 3'd0 : (s2    + 3'd1);
        s4 = ymod5;
        g0 = (ymod3 == 2'd2) ? 2'd0 : (ymod3 + 2'd1);
        g1 = (g0    == 2'd2) ? 2'd0 : (g0    + 2'd1);
        g2 = ymod3;
    end

    wire mag0 = (med_w[0] != 7'd0) && (abs8_diff({1'b0, med_w[0]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag1 = (med_w[1] != 7'd0) && (abs8_diff({1'b0, med_w[1]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag2 = (med_w[2] != 7'd0) && (abs8_diff({1'b0, med_w[2]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag3 = (med_w[3] != 7'd0) && (abs8_diff({1'b0, med_w[3]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag4 = (med_w[4] != 7'd0) && (abs8_diff({1'b0, med_w[4]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag5 = (med_w[5] != 7'd0) && (abs8_diff({1'b0, med_w[5]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag6 = (med_w[6] != 7'd0) && (abs8_diff({1'b0, med_w[6]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag7 = (med_w[7] != 7'd0) && (abs8_diff({1'b0, med_w[7]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});
    wire mag8 = (med_w[8] != 7'd0) && (abs8_diff({1'b0, med_w[8]}, {1'b0, med_c_r}) <= {1'b0, AGREE_DIFF});

    // 默认写使能清零（每个时钟周期按当前状态打开至多 1 路）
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
            ymod5       <= 3'd0;
            ymod3       <= 2'd0;
            beat_idx    <= 5'd0;
            w_beat      <= 5'd0;
            sub_i       <= 4'd0;
            x_idx       <= 8'd0;
            d_idx       <= 7'd0;
            row_addr    <= 15'd0;
            cen_sub     <= 3'd0;
            cost_dx     <= 3'd0;
            med_dx      <= 2'd0;
            lh_ping     <= 1'b0;
            lhr_ping    <= 1'b0;
            invalid_cnt <= 20'd0;
            invalid_pct <= 8'd0;
            hist_tot    <= 16'd0;
            str_lo      <= 7'd1;
            str_hi      <= 7'd64;
            str_inv_q8  <= 9'd255;
            min_h_prev  <= 8'd0;   min_h_next  <= 8'd255;
            min_hr_prev <= 8'd0;   min_hr_next <= 8'd255;
            min_v_next  <= 8'd255; min_dl_next <= 8'd255; min_dr_next <= 8'd255;
            p2_h_r <= SGM_P2_FLAT; p2_v_r <= SGM_P2_FLAT; p2_dl_r <= SGM_P2_FLAT;
            p2_dr_r <= SGM_P2_FLAT; p2_hr_r <= SGM_P2_FLAT;
            yl0_we<=0; yl1_we<=0; yl2_we<=0; yl3_we<=0; yl4_we<=0;
            yr0_we<=0; yr1_we<=0; yr2_we<=0; yr3_we<=0; yr4_we<=0;
            c0_we<=0; c1_we<=0; c2_we<=0; c3_we<=0; c4_we<=0;
            g0_we<=0; g1_we<=0; g2_we<=0;
            cost_we<=0; s4_we<=0; lv_we<=0; ldl_we<=0; ldr_we<=0;
            lha_we<=0; lhb_we<=0; lhra_we<=0; lhrb_we<=0;
            mv_we<=0; mdl_we<=0; mdr_we<=0; pyl_we<=0; cyl_we<=0; cyr_we<=0;
            dlr_we<=0; mcr_we<=0; bdr_we<=0; d0_we<=0; d1_we<=0; d2_we<=0; out_we<=0; sct_we<=0;
            for (k = 0; k < 32; k = k + 1) hist_bin[k] <= 16'd0;
        end else begin
            done <= 1'b0;
            // 每拍默认关闭全部 BSRAM 写使能
            yl0_we<=0; yl1_we<=0; yl2_we<=0; yl3_we<=0; yl4_we<=0;
            yr0_we<=0; yr1_we<=0; yr2_we<=0; yr3_we<=0; yr4_we<=0;
            c0_we<=0; c1_we<=0; c2_we<=0; c3_we<=0; c4_we<=0;
            g0_we<=0; g1_we<=0; g2_we<=0;
            cost_we<=0; s4_we<=0; lv_we<=0; ldl_we<=0; ldr_we<=0;
            lha_we<=0; lhb_we<=0; lhra_we<=0; lhrb_we<=0;
            mv_we<=0; mdl_we<=0; mdr_we<=0; pyl_we<=0; cyl_we<=0; cyr_we<=0;
            dlr_we<=0; mcr_we<=0; bdr_we<=0; d0_we<=0; d1_we<=0; d2_we<=0; out_we<=0; sct_we<=0;

            case (st)
                S_IDLE: begin
                    busy   <= 1'b0;
                    rd_req <= 1'b0;
                    wr_req <= 1'b0;
                    if (start) begin
                        busy        <= 1'b1;
                        cur_y       <= 10'd0;
                        out_y       <= 10'd0;
                        ymod5       <= 3'd0;
                        ymod3       <= 2'd0;
                        beat_idx    <= 5'd0;
                        x_idx       <= 8'd0;
                        invalid_cnt <= 20'd0;
                        hist_tot    <= 16'd0;
                        for (k = 0; k < 32; k = k + 1) hist_bin[k] <= 16'd0;
                        st <= S_CLR_ROW;
                    end
                end

                // ---- 逐拍清零全部行缓存 (W_H 拍，严格 1W/cycle) ----
                S_CLR_ROW: begin
                    y_wa <= x_idx; y_wd <= 8'd0;
                    yl0_we<=1; yl1_we<=1; yl2_we<=1; yl3_we<=1; yl4_we<=1;
                    yr0_we<=1; yr1_we<=1; yr2_we<=1; yr3_we<=1; yr4_we<=1;
                    c_wa <= x_idx; cl_wd <= 16'd0; cr_wd <= 16'd0;
                    c0_we<=1; c1_we<=1; c2_we<=1; c3_we<=1; c4_we<=1;
                    g_wa <= x_idx; gxl_wd <= 6'd0; gxr_wd <= 6'd0;
                    g0_we<=1; g1_we<=1; g2_we<=1;
                    mv_wa<=x_idx; mv_wd<=8'd0; mv_we<=1;
                    mdl_wa<=x_idx; mdl_wd<=8'd0; mdl_we<=1;
                    mdr_wa<=x_idx; mdr_wd<=8'd0; mdr_we<=1;
                    pyl_wa<=x_idx; pyl_wd<=8'd0; pyl_we<=1;
                    dlr_wa<=x_idx; dlr_wd<=7'd0; dlr_we<=1;
                    dl_wa<=x_idx; dl_wd<=7'd0; d0_we<=1; d1_we<=1; d2_we<=1;
                    out_wa<=x_idx; out_wd<=7'd0; out_we<=1;
                    if (x_idx == W_H - 1) begin
                        x_idx    <= 8'd0;
                        beat_idx <= 5'd0;
                        st       <= S_RD_A_REQ;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 读左目 1 beat (16px) -> 8 拍写入 8 个降采样像素 ----
                S_RD_A_REQ: begin
                    rd_req  <= 1'b1;
                    rd_addr <= rect_a_base + {(({6'd0, cur_y} * {6'd0, LINE_BEATS}) + {11'd0, beat_idx}), 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_A_WAIT;
                    end
                end

                S_RD_A_WAIT: begin
                    if (rd_valid) begin
                        rd_buf <= rd_data;
                        sub_i  <= 4'd0;
                        st     <= S_RD_A_WR;
                    end
                end

                S_RD_A_WR: begin
                    yc_l = rgb565_luma(rd_buf[sub_i[2:0]*32 +: 16]);
                    yn_l = rgb565_luma(rd_buf[sub_i[2:0]*32+16 +: 16]);
                    yavg = ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                    y_wa   <= {beat_idx, sub_i[2:0]};
                    y_wd   <= yavg;
                    cyl_wa <= {beat_idx, sub_i[2:0]};
                    cyl_wd <= yavg;
                    cyl_we <= 1'b1;
                    case (ymod5)
                        3'd0: yl0_we <= 1'b1;
                        3'd1: yl1_we <= 1'b1;
                        3'd2: yl2_we <= 1'b1;
                        3'd3: yl3_we <= 1'b1;
                        default: yl4_we <= 1'b1;
                    endcase
                    if (sub_i == 4'd7) begin
                        sub_i <= 4'd0;
                        if (beat_idx == LINE_BEATS - 1) begin
                            beat_idx <= 5'd0;
                            st       <= S_RD_B_REQ;
                        end else begin
                            beat_idx <= beat_idx + 5'd1;
                            st       <= S_RD_A_REQ;
                        end
                    end else begin
                        sub_i <= sub_i + 4'd1;
                    end
                end

                // ---- 读右目 1 beat (16px) -> 8 拍写入 8 个降采样像素 ----
                S_RD_B_REQ: begin
                    rd_req  <= 1'b1;
                    rd_addr <= rect_b_base + {(({6'd0, cur_y} * {6'd0, LINE_BEATS}) + {11'd0, beat_idx}), 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_B_WAIT;
                    end
                end

                S_RD_B_WAIT: begin
                    if (rd_valid) begin
                        rd_buf <= rd_data;
                        sub_i  <= 4'd0;
                        st     <= S_RD_B_WR;
                    end
                end

                S_RD_B_WR: begin
                    yc_r = rgb565_luma(rd_buf[sub_i[2:0]*32 +: 16]);
                    yn_r = rgb565_luma(rd_buf[sub_i[2:0]*32+16 +: 16]);
                    yavg = ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                    y_wa   <= {beat_idx, sub_i[2:0]};
                    y_wd   <= yavg;
                    cyr_wa <= {beat_idx, sub_i[2:0]};
                    cyr_wd <= yavg;
                    cyr_we <= 1'b1;
                    case (ymod5)
                        3'd0: yr0_we <= 1'b1;
                        3'd1: yr1_we <= 1'b1;
                        3'd2: yr2_we <= 1'b1;
                        3'd3: yr3_we <= 1'b1;
                        default: yr4_we <= 1'b1;
                    endcase
                    if (sub_i == 4'd7) begin
                        sub_i <= 4'd0;
                        if (beat_idx == LINE_BEATS - 1) begin
                            beat_idx <= 5'd0;
                            x_idx    <= 8'd0;
                            cyl_ra   <= 8'd0;
                            cyr_ra   <= 8'd0;
                            gx_lm1   <= 8'd0; gx_lc <= 8'd0; gx_lp1 <= 8'd0;
                            gx_rm1   <= 8'd0; gx_rc <= 8'd0; gx_rp1 <= 8'd0;
                            st       <= S_GX_ISSUE;
                        end else begin
                            beat_idx <= beat_idx + 5'd1;
                            st       <= S_RD_B_REQ;
                        end
                    end else begin
                        sub_i <= sub_i + 4'd1;
                    end
                end

                // ---- 流式 3-tap 移位计算 6-bit 有符号水平梯度 x-Sobel ----
                S_GX_ISSUE: begin
                    cyl_ra <= (x_idx < W_H - 1) ? (x_idx + 8'd1) : (W_H - 1);
                    cyr_ra <= (x_idx < W_H - 1) ? (x_idx + 8'd1) : (W_H - 1);
                    st     <= S_GX_CAP;
                end

                S_GX_CAP: begin
                    gx_lm1 <= gx_lc; gx_lc <= gx_lp1; gx_lp1 <= cyl_q;
                    gx_rm1 <= gx_rc; gx_rc <= gx_rp1; gx_rp1 <= cyr_q;
                    if (x_idx >= 8'd1) begin
                        g_wa <= x_idx - 8'd1;
                        if (x_idx == 8'd1) begin
                            gxl_wd <= 6'd0; gxr_wd <= 6'd0;
                        end else begin
                            gxl_wd <= clip_gx($signed({2'b0, cyl_q}) - $signed({2'b0, gx_lc}));
                            gxr_wd <= clip_gx($signed({2'b0, cyr_q}) - $signed({2'b0, gx_rc}));
                        end
                        case (ymod3)
                            2'd0: g0_we <= 1'b1;
                            2'd1: g1_we <= 1'b1;
                            default: g2_we <= 1'b1;
                        endcase
                    end
                    if (x_idx == W_H) begin
                        g_wa <= W_H - 1; gxl_wd <= 6'd0; gxr_wd <= 6'd0;
                        case (ymod3)
                            2'd0: g0_we <= 1'b1;
                            2'd1: g1_we <= 1'b1;
                            default: g2_we <= 1'b1;
                        endcase
                        x_idx   <= 8'd0;
                        cen_sub <= 3'd0;
                        yl_ra   <= 8'd0;
                        yr_ra   <= 8'd0;
                        st      <= S_CEN_ISSUE;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                        st    <= S_GX_ISSUE;
                    end
                end

                // ---- 流式 5x5 滑窗计算 16-bit 对称 Census（1 读/拍/行缓存） ----
                S_CEN_ISSUE: begin
                    yl_ra <= (x_idx < W_H - 1) ? (x_idx + 8'd1) : (W_H - 1);
                    yr_ra <= (x_idx < W_H - 1) ? (x_idx + 8'd1) : (W_H - 1);
                    st    <= S_CEN_WAIT;
                end

                S_CEN_WAIT: begin
                    // 5 行同步读数据已锁存在 yl*_q / yr*_q，按槽位 s0..s4 移入 5x5 窗
                    for (k = 0; k < 5; k = k + 1) begin
                        for (j = 0; j < 4; j = j + 1) begin
                            cl_row_w[k][j] <= cl_row_w[k][j+1];
                            cr_row_w[k][j] <= cr_row_w[k][j+1];
                        end
                    end
                    case (s0) 3'd0: begin cl_v0=yl0_q; cr_v0=yr0_q; end 3'd1: begin cl_v0=yl1_q; cr_v0=yr1_q; end 3'd2: begin cl_v0=yl2_q; cr_v0=yr2_q; end 3'd3: begin cl_v0=yl3_q; cr_v0=yr3_q; end default: begin cl_v0=yl4_q; cr_v0=yr4_q; end endcase
                    case (s1) 3'd0: begin cl_v1=yl0_q; cr_v1=yr0_q; end 3'd1: begin cl_v1=yl1_q; cr_v1=yr1_q; end 3'd2: begin cl_v1=yl2_q; cr_v1=yr2_q; end 3'd3: begin cl_v1=yl3_q; cr_v1=yr3_q; end default: begin cl_v1=yl4_q; cr_v1=yr4_q; end endcase
                    case (s2) 3'd0: begin cl_v2=yl0_q; cr_v2=yr0_q; end 3'd1: begin cl_v2=yl1_q; cr_v2=yr1_q; end 3'd2: begin cl_v2=yl2_q; cr_v2=yr2_q; end 3'd3: begin cl_v2=yl3_q; cr_v2=yr3_q; end default: begin cl_v2=yl4_q; cr_v2=yr4_q; end endcase
                    case (s3) 3'd0: begin cl_v3=yl0_q; cr_v3=yr0_q; end 3'd1: begin cl_v3=yl1_q; cr_v3=yr1_q; end 3'd2: begin cl_v3=yl2_q; cr_v3=yr2_q; end 3'd3: begin cl_v3=yl3_q; cr_v3=yr3_q; end default: begin cl_v3=yl4_q; cr_v3=yr4_q; end endcase
                    case (s4) 3'd0: begin cl_v4=yl0_q; cr_v4=yr0_q; end 3'd1: begin cl_v4=yl1_q; cr_v4=yr1_q; end 3'd2: begin cl_v4=yl2_q; cr_v4=yr2_q; end 3'd3: begin cl_v4=yl3_q; cr_v4=yr3_q; end default: begin cl_v4=yl4_q; cr_v4=yr4_q; end endcase
                    cl_row_w[0][4] <= cl_v0; cr_row_w[0][4] <= cr_v0;
                    cl_row_w[1][4] <= cl_v1; cr_row_w[1][4] <= cr_v1;
                    cl_row_w[2][4] <= cl_v2; cr_row_w[2][4] <= cr_v2;
                    cl_row_w[3][4] <= cl_v3; cr_row_w[3][4] <= cr_v3;
                    cl_row_w[4][4] <= cl_v4; cr_row_w[4][4] <= cr_v4;
                    st <= S_CEN_CALC;
                end

                S_CEN_CALC: begin
                    cword_l = 16'd0;
                    cword_r = 16'd0;
                    if (cur_y >= 10'd4 && x_idx >= 8'd4) begin
                        yc_l = cl_row_w[2][2];
                        cword_l[0]  = (cl_row_w[0][0] < yc_l); cword_l[1]  = (cl_row_w[0][2] < yc_l); cword_l[2]  = (cl_row_w[0][4] < yc_l);
                        cword_l[3]  = (cl_row_w[1][1] < yc_l); cword_l[4]  = (cl_row_w[1][2] < yc_l); cword_l[5]  = (cl_row_w[1][3] < yc_l);
                        cword_l[6]  = (cl_row_w[2][0] < yc_l); cword_l[7]  = (cl_row_w[2][1] < yc_l);
                        cword_l[8]  = (cl_row_w[2][3] < yc_l); cword_l[9]  = (cl_row_w[2][4] < yc_l);
                        cword_l[10] = (cl_row_w[3][1] < yc_l); cword_l[11] = (cl_row_w[3][2] < yc_l); cword_l[12] = (cl_row_w[3][3] < yc_l);
                        cword_l[13] = (cl_row_w[4][0] < yc_l); cword_l[14] = (cl_row_w[4][2] < yc_l); cword_l[15] = (cl_row_w[4][4] < yc_l);

                        yc_r = cr_row_w[2][2];
                        cword_r[0]  = (cr_row_w[0][0] < yc_r); cword_r[1]  = (cr_row_w[0][2] < yc_r); cword_r[2]  = (cr_row_w[0][4] < yc_r);
                        cword_r[3]  = (cr_row_w[1][1] < yc_r); cword_r[4]  = (cr_row_w[1][2] < yc_r); cword_r[5]  = (cr_row_w[1][3] < yc_r);
                        cword_r[6]  = (cr_row_w[2][0] < yc_r); cword_r[7]  = (cr_row_w[2][1] < yc_r);
                        cword_r[8]  = (cr_row_w[2][3] < yc_r); cword_r[9]  = (cr_row_w[2][4] < yc_r);
                        cword_r[10] = (cr_row_w[3][1] < yc_r); cword_r[11] = (cr_row_w[3][2] < yc_r); cword_r[12] = (cr_row_w[3][3] < yc_r);
                        cword_r[13] = (cr_row_w[4][0] < yc_r); cword_r[14] = (cr_row_w[4][2] < yc_r); cword_r[15] = (cr_row_w[4][4] < yc_r);
                    end
                    if (x_idx >= 8'd2) begin
                        c_wa  <= x_idx - 8'd2;
                        cl_wd <= cword_l;
                        cr_wd <= cword_r;
                        case (s2)
                            3'd0: c0_we <= 1'b1;
                            3'd1: c1_we <= 1'b1;
                            3'd2: c2_we <= 1'b1;
                            3'd3: c3_we <= 1'b1;
                            default: c4_we <= 1'b1;
                        endcase
                    end
                    if (x_idx == W_H - 1) begin
                        x_idx     <= 8'd0;
                        d_idx     <= 7'd0;
                        row_addr  <= 15'd0;
                        cost_dx   <= 3'd0;
                        s_cen_acc <= 9'd0;
                        s_gx_acc  <= 9'd0;
                        st        <= S_COST_ISS;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                        st    <= S_CEN_ISSUE;
                    end
                end

                // ---- 流式 5 拍水平累加构建 5x5 Census + 3x3 x-Sobel 代价 (严格 1R/BSRAM/拍) ----
                S_COST_ISS: begin
                    if (cur_y < 10'd4 || d_idx > x_idx) begin
                        cost_we <= 1'b1;
                        cost_wa <= row_addr;
                        cost_wd <= (d_idx > x_idx) ? 7'd127 : 7'd64;
                        st      <= S_COST_WR;
                    end else begin
                        sdx = $signed({2'b0, x_idx}) + $signed({7'b0, cost_dx}) - 10'sd2;
                        if (sdx < 0)             cl_ra <= 8'd0;
                        else if (sdx >= W_H)     cl_ra <= W_H - 1;
                        else                     cl_ra <= sdx[7:0];
                        sdx = $signed({2'b0, x_idx}) - $signed({3'b0, d_idx}) + $signed({7'b0, cost_dx}) - 10'sd2;
                        if (sdx < 0)             cr_ra <= 8'd0;
                        else if (sdx >= W_H)     cr_ra <= W_H - 1;
                        else                     cr_ra <= sdx[7:0];

                        gxl_ra <= (x_idx + cost_dx >= 8'd2 && x_idx + cost_dx < W_H + 2) ? (x_idx + cost_dx - 8'd2) : 8'd0;
                        gxr_ra <= (x_idx - d_idx + cost_dx >= 8'd2 && x_idx - d_idx + cost_dx < W_H + 2) ? (x_idx - d_idx + cost_dx - 8'd2) : 8'd0;
                        st     <= S_COST_WAIT;
                    end
                end

                S_COST_WAIT: begin
                    st <= S_COST_ACC;
                end

                S_COST_ACC: begin
                    // 只算 5 个 popcount -> 寄存器（不再同拍求和）
                    if ((x_idx + cost_dx >= 8'd2) && (x_idx + cost_dx < W_H + 2) &&
                        (x_idx - d_idx + cost_dx >= 8'd2) && (x_idx - d_idx + cost_dx < W_H + 2)) begin
                        pc0 <= popcnt16(cl0_q ^ cr0_q);
                        pc1 <= popcnt16(cl1_q ^ cr1_q);
                        pc2 <= popcnt16(cl2_q ^ cr2_q);
                        pc3 <= popcnt16(cl3_q ^ cr3_q);
                        pc4 <= popcnt16(cl4_q ^ cr4_q);
                        add_gx = 9'd0;
                        if (cost_dx >= 3'd1 && cost_dx <= 3'd3) begin
                            add_gx = {3'd0, abs6_diff(gxl0_q, gxr0_q)} +
                                     {3'd0, abs6_diff(gxl1_q, gxr1_q)} +
                                     {3'd0, abs6_diff(gxl2_q, gxr2_q)};
                        end
                        f_addgx <= add_gx;
                    end else begin
                        pc0 <= 5'd0; pc1 <= 5'd0; pc2 <= 5'd0; pc3 <= 5'd0; pc4 <= 5'd0;
                        f_addgx <= 9'd0;
                    end
                    st <= S_COST_SUM;
                end

                S_COST_SUM: begin
                    addcen_c = {4'd0, pc0} + {4'd0, pc1} + {4'd0, pc2} + {4'd0, pc3} + {4'd0, pc4};
                    if (cost_dx == 3'd4) begin
                        f_totcen <= {1'b0, s_cen_acc} + {1'b0, addcen_c};
                        f_totgx  <= {1'b0, s_gx_acc} + {1'b0, f_addgx};
                        cost_dx   <= 3'd0;
                        s_cen_acc <= 9'd0;
                        s_gx_acc  <= 9'd0;
                        st        <= S_COST_FIN;
                    end else begin
                        s_cen_acc <= s_cen_acc + addcen_c;
                        s_gx_acc  <= s_gx_acc  + f_addgx;
                        cost_dx   <= cost_dx + 3'd1;
                        st        <= S_COST_ISS;
                    end
                end

                S_COST_FIN: begin
                    cen_c = ((f_totcen >> 2) > 10'd90) ? 7'd90 : f_totcen[8:2];
                    ad_c  = ((f_totgx  >> 2) > 10'd36) ? 7'd36 : {1'b0, f_totgx[7:2]};
                    cost_we <= 1'b1;
                    cost_wa <= row_addr;
                    cost_wd <= (cen_c + ad_c > 7'd127) ? 7'd127 : (cen_c + ad_c);
                    st <= S_COST_WR;
                end

                S_COST_WR: begin
                    row_addr <= row_addr + 15'd1;
                    if (d_idx == MAX_DISP_H) begin
                        d_idx <= 7'd0;
                        if (x_idx == W_H - 1) begin
                            x_idx       <= 8'd0;
                            row_addr    <= 15'd0;
                            lh_ping     <= 1'b0;
                            min_h_prev  <= 8'd0;   min_h_next  <= 8'd255;
                            min_v_next  <= 8'd255; min_dl_next <= 8'd255; min_dr_next <= 8'd255;
                            st          <= S_FWD_HDR;
                        end else begin
                            x_idx <= x_idx + 8'd1;
                            st    <= S_COST_ISS;
                        end
                    end else begin
                        d_idx <= d_idx + 7'd1;
                        st    <= S_COST_ISS;
                    end
                end

                // ---- 前向 4 路径 SGM (读取边缘亮度与上一行 min_*，严格 1R/BSRAM) ----
                S_FWD_HDR: begin
                    cyl_ra <= x_idx;
                    pyl_ra <= x_idx;
                    mv_ra  <= x_idx;
                    mdl_ra <= (x_idx > 0) ? (x_idx - 8'd1) : 8'd0;
                    mdr_ra <= (x_idx < W_H - 1) ? (x_idx + 8'd1) : (W_H - 1);
                    st     <= S_FWD_HDR_W;
                end

                S_FWD_HDR_W: begin
                    st <= S_FWD_HDR2;
                end

                S_FWD_HDR2: begin
                    yl_c_r     <= cyl_q;
                    min_v_cur  <= mv_q;
                    min_dl_cur <= mdl_q;
                    min_dr_cur <= mdr_q;
                    p2_v_r     <= (cur_y > 0 && abs8_diff(cyl_q, pyl_q) >= EDGE_THR) ? SGM_P2_EDGE : SGM_P2_FLAT;
                    p2_h_r     <= (x_idx > 0 && abs8_diff(cyl_q, yl_m1_r) >= EDGE_THR) ? SGM_P2_EDGE : SGM_P2_FLAT;
                    p2_dl_r    <= (cur_y > 0 && x_idx > 0) ? SGM_P2_FLAT : SGM_P2_FLAT;
                    p2_dr_r    <= (cur_y > 0 && x_idx < W_H - 1) ? SGM_P2_FLAT : SGM_P2_FLAT;
                    // 预取 d=0（同步 BSRAM 需 1 拍地址寄存 + 1 拍数据寄存）
                    cost_ra <= row_addr;
                    lh_ra   <= 7'd0;
                    lv_ra   <= row_addr;
                    ldl_ra  <= (x_idx > 0) ? (row_addr - D_CNT) : 15'd0;
                    ldr_ra  <= (x_idx < W_H - 1) ? (row_addr + D_CNT) : 15'd0;
                    d_idx   <= 7'd0;
                    st      <= S_FWD_WAIT;
                end

                S_FWD_WAIT: begin
                    // 预取 d=1；d=0 读出数据将在下一拍 (S_FWD_PRE) 锁存就绪
                    cost_ra <= row_addr + 15'd1;
                    lh_ra   <= 7'd1;
                    lv_ra   <= row_addr + 15'd1;
                    ldl_ra  <= (x_idx > 0) ? (row_addr - D_CNT + 15'd1) : 15'd0;
                    ldr_ra  <= (x_idx < W_H - 1) ? (row_addr + D_CNT + 15'd1) : 15'd0;
                    st      <= S_FWD_PRE;
                end

                S_FWD_PRE: begin
                    // 锁存 d=0，同时预取 d=2
                    lh_m1 <= 8'd255; lh_c <= lh_ping ? lhb_q : lha_q;
                    lv_m1 <= 8'd255; lv_c <= lv_q;
                    dl_m1 <= 8'd255; dl_c <= ldl_q;
                    dr_m1 <= 8'd255; dr_c <= ldr_q;
                    cost_c_r <= cost_q;

                    st      <= S_FWD_STEP;
                end

                S_FWD_STEP: begin
                    // ---- CALC 拍：只算 L(d)，结果入寄存器（不写 RAM / 不比较） ----
                    // 用阻塞临时量取当前 d+1（下一拍 q 仍是同一地址，WRIT 拍移位直接用 q）
                    lh_p1 = (d_idx < MAX_DISP_H) ? (lh_ping ? lhb_q : lha_q) : 8'd255;
                    lv_p1 = (d_idx < MAX_DISP_H) ? lv_q : 8'd255;
                    dl_p1 = (d_idx < MAX_DISP_H) ? ldl_q : 8'd255;
                    dr_p1 = (d_idx < MAX_DISP_H) ? ldr_q : 8'd255;
                    f_p1_h  <= lh_p1;
                    f_p1_v  <= lv_p1;
                    f_p1_dl <= dl_p1;
                    f_p1_dr <= dr_p1;

                    if ({1'b0, lh_c} < ({1'b0, lh_m1} + {1'b0, SGM_P1}))
                        f_mabh <= {1'b0, lh_c};
                    else
                        f_mabh <= {1'b0, lh_m1} + {1'b0, SGM_P1};
                    f_mcdh <= (({1'b0, lh_p1} + {1'b0, SGM_P1}) < ({1'b0, min_h_prev} + {1'b0, p2_h_r}))
                              ? ({1'b0, lh_p1} + {1'b0, SGM_P1})
                              : ({1'b0, min_h_prev} + {1'b0, p2_h_r});
                    if ({1'b0, lv_c} < ({1'b0, lv_m1} + {1'b0, SGM_P1}))
                        f_mabv <= {1'b0, lv_c};
                    else
                        f_mabv <= {1'b0, lv_m1} + {1'b0, SGM_P1};
                    f_mcdv <= (({1'b0, lv_p1} + {1'b0, SGM_P1}) < ({1'b0, min_v_cur} + {1'b0, p2_v_r}))
                              ? ({1'b0, lv_p1} + {1'b0, SGM_P1})
                              : ({1'b0, min_v_cur} + {1'b0, p2_v_r});
                    if ({1'b0, dl_c} < ({1'b0, dl_m1} + {1'b0, SGM_P1}))
                        f_mabdl <= {1'b0, dl_c};
                    else
                        f_mabdl <= {1'b0, dl_m1} + {1'b0, SGM_P1};
                    f_mcddl <= (({1'b0, dl_p1} + {1'b0, SGM_P1}) < ({1'b0, min_dl_cur} + {1'b0, p2_dl_r}))
                               ? ({1'b0, dl_p1} + {1'b0, SGM_P1})
                               : ({1'b0, min_dl_cur} + {1'b0, p2_dl_r});
                    if ({1'b0, dr_c} < ({1'b0, dr_m1} + {1'b0, SGM_P1}))
                        f_mabdr <= {1'b0, dr_c};
                    else
                        f_mabdr <= {1'b0, dr_m1} + {1'b0, SGM_P1};
                    f_mcddr <= (({1'b0, dr_p1} + {1'b0, SGM_P1}) < ({1'b0, min_dr_cur} + {1'b0, p2_dr_r}))
                               ? ({1'b0, dr_p1} + {1'b0, SGM_P1})
                               : ({1'b0, min_dr_cur} + {1'b0, p2_dr_r});

                    // 发起 d+2 读取（2 拍延迟 -> 正好在下一个 CALC 拍可用）
                    if (d_idx < MAX_DISP_H) begin
                        cost_ra <= (d_idx + 2 <= MAX_DISP_H) ? (row_addr + d_idx + 15'd2) : (row_addr + MAX_DISP_H);
                        lh_ra   <= (d_idx + 2 <= MAX_DISP_H) ? (d_idx + 7'd2) : MAX_DISP_H;
                        lv_ra   <= (d_idx + 2 <= MAX_DISP_H) ? (row_addr + d_idx + 15'd2) : (row_addr + MAX_DISP_H);
                        ldl_ra  <= (x_idx > 0) ? ((d_idx + 2 <= MAX_DISP_H) ? (row_addr - D_CNT + d_idx + 15'd2) : (row_addr - D_CNT + MAX_DISP_H)) : 15'd0;
                        ldr_ra  <= (x_idx < W_H - 1) ? ((d_idx + 2 <= MAX_DISP_H) ? (row_addr + D_CNT + d_idx + 15'd2) : (row_addr + D_CNT + MAX_DISP_H)) : 15'd0;
                    end
                    f_cost_q8 <= cost_q;
                    st <= S_FWD_CALC2;
                end

                S_FWD_CALC2: begin
                    f_mh  <= (f_mabh < f_mcdh) ? f_mabh : f_mcdh;
                    f_mv  <= (f_mabv < f_mcdv) ? f_mabv : f_mcdv;
                    f_mdl <= (f_mabdl < f_mcddl) ? f_mabdl : f_mcddl;
                    f_mdr <= (f_mabdr < f_mcddr) ? f_mabdr : f_mcddr;
                    st <= S_FWD_CALC3;
                end

                S_FWD_CALC3: begin
                    if (x_idx == 8'd0) f_lh_n <= {1'b0, cost_c_r};
                    else begin
                        nh_raw = {2'b00, cost_c_r} + {1'b0, f_mh} - {2'b00, min_h_prev};
                        f_lh_n <= (nh_raw > 10'd255) ? 8'd255 : nh_raw[7:0];
                    end
                    if (cur_y <= 10'd4) begin
                        f_lv_n  <= {1'b0, cost_c_r};
                        f_ldl_n <= {1'b0, cost_c_r};
                        f_ldr_n <= {1'b0, cost_c_r};
                    end else begin
                        nv_raw = {2'b00, cost_c_r} + {1'b0, f_mv} - {2'b00, min_v_cur};
                        f_lv_n  <= (nv_raw > 10'd255) ? 8'd255 : nv_raw[7:0];
                        if (x_idx > 0) begin
                            ndl_raw = {2'b00, cost_c_r} + {1'b0, f_mdl} - {2'b00, min_dl_cur};
                            f_ldl_n <= (ndl_raw > 10'd255) ? 8'd255 : ndl_raw[7:0];
                        end else f_ldl_n <= {1'b0, cost_c_r};
                        if (x_idx < W_H - 1) begin
                            ndr_raw = {2'b00, cost_c_r} + {1'b0, f_mdr} - {2'b00, min_dr_cur};
                            f_ldr_n <= (ndr_raw > 10'd255) ? 8'd255 : ndr_raw[7:0];
                        end else f_ldr_n <= {1'b0, cost_c_r};
                    end
                    st <= S_FWD_WRIT;
                end

                S_FWD_WRIT: begin
                    // ---- WRIT 拍：写 RAM + 最小值比较 + s4 求和 + 3-tap 移位 + 推进 ----
                    lh_wa <= d_idx; lh_wd <= f_lh_n;
                    if (lh_ping) lha_we <= 1'b1; else lhb_we <= 1'b1;
                    lv_wa  <= row_addr + d_idx; lv_wd  <= f_lv_n;  lv_we  <= 1'b1;
                    ldl_wa <= row_addr + d_idx; ldl_wd <= f_ldl_n; ldl_we <= 1'b1;
                    ldr_wa <= row_addr + d_idx; ldr_wd <= f_ldr_n; ldr_we <= 1'b1;
                    s4_wa  <= row_addr + d_idx;
                    s4_wd  <= {2'b0, f_lh_n} + {2'b0, f_lv_n} + {2'b0, f_ldl_n} + {2'b0, f_ldr_n};
                    s4_we  <= 1'b1;

                    if (f_lh_n  < min_h_next)  min_h_next  <= f_lh_n;
                    if (f_lv_n  < min_v_next)  min_v_next  <= f_lv_n;
                    if (f_ldl_n < min_dl_next) min_dl_next <= f_ldl_n;
                    if (f_ldr_n < min_dr_next) min_dr_next <= f_ldr_n;

                    lh_m1 <= lh_c; lh_c <= f_p1_h;
                    lv_m1 <= lv_c; lv_c <= f_p1_v;
                    dl_m1 <= dl_c; dl_c <= f_p1_dl;
                    dr_m1 <= dr_c; dr_c <= f_p1_dr;
                    cost_c_r <= f_cost_q8;

                    if (d_idx == MAX_DISP_H) begin
                        st <= S_FWD_END;
                    end else begin
                        d_idx <= d_idx + 7'd1;
                        st    <= S_FWD_STEP;
                    end
                end

                S_FWD_END: begin
                    yl_m1_r <= yl_c_r;
                    mv_wa <= x_idx; mv_wd <= min_v_next;  mv_we <= 1'b1;
                    mdl_wa<= x_idx; mdl_wd<= min_dl_next; mdl_we<= 1'b1;
                    mdr_wa<= x_idx; mdr_wd<= min_dr_next; mdr_we<= 1'b1;
                    min_h_prev  <= min_h_next;
                    min_h_next  <= 8'd255;
                    min_v_next  <= 8'd255;
                    min_dl_next <= 8'd255;
                    min_dr_next <= 8'd255;
                    lh_ping     <= ~lh_ping;
                    d_idx       <= 7'd0;
                    if (x_idx == W_H - 1) begin
                        x_idx <= 8'd0;
                        st    <= S_BWD_CLR;
                    end else begin
                        x_idx    <= x_idx + 8'd1;
                        row_addr <= row_addr + D_CNT;
                        st       <= S_FWD_HDR;
                    end
                end

                // ---- 初始化右目表 (W_H 拍) ----
                S_BWD_CLR: begin
                    mcr_wa <= x_idx; mcr_wd <= 11'd2047; mcr_we <= 1'b1;
                    bdr_wa <= x_idx; bdr_wd <= 7'd0;     bdr_we <= 1'b1;
                    dlr_wa <= x_idx; dlr_wd <= 7'd0;     dlr_we <= 1'b1;
                    if (x_idx == W_H - 1) begin
                        x_idx       <= W_H - 1;
                        row_addr    <= ROW_SIZE - D_CNT;
                        lhr_ping    <= 1'b0;
                        min_hr_prev <= 8'd0;
                        min_hr_next <= 8'd255;
                        yl_m1_r     <= 8'd0;
                        st          <= S_BWD_HDR;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 第 5 路径 (R->L) + 左目 WTA + 单遍更新右目表 ----
                S_BWD_HDR: begin
                    cyl_ra <= x_idx;
                    st     <= S_BWD_HDR_W;
                end

                S_BWD_HDR_W: begin
                    st <= S_BWD_HDR2;
                end

                S_BWD_HDR2: begin
                    yl_c_r   <= cyl_q;
                    p2_hr_r  <= (x_idx < W_H - 1 && abs8_diff(cyl_q, yl_m1_r) >= EDGE_THR) ? SGM_P2_EDGE : SGM_P2_FLAT;
                    best_c_l <= 11'd2047;
                    sec_c_l  <= 11'd2047;
                    best_d_l <= 7'd0;
                    cost_ra  <= row_addr;
                    s4_ra    <= row_addr;
                    lhr_ra   <= 7'd0;
                    d_idx    <= 7'd0;
                    st       <= S_BWD_WAIT;
                end

                S_BWD_WAIT: begin
                    // d=0 正在读出，本拍先发 d=1 地址
                    cost_ra  <= row_addr + 15'd1;
                    s4_ra    <= row_addr + 15'd1;
                    lhr_ra   <= 7'd1;
                    st       <= S_BWD_PRE;
                end

                S_BWD_PRE: begin
                    // 本拍锁存 d=0 数据（同时 BSRAM 已输出 d=1 到 *_q 下一拍生效）
                    lhr_m1   <= 8'd255;
                    lhr_c    <= lhr_ping ? lhrb_q : lhra_q;
                    cost_c_r <= cost_q;
                    s4_c_r   <= s4_q;
                    st       <= S_BWD_STEP;
                end

                S_BWD_STEP: begin
                    // ---- CALC1：第 5 路径取 d+1 + 预取 d+2 ----
                    lhr_p1 = (d_idx < MAX_DISP_H) ? (lhr_ping ? lhrb_q : lhra_q) : 8'd255;
                    f_lhr_p1 <= lhr_p1;
                    if ({1'b0, lhr_c} < ({1'b0, lhr_m1} + {1'b0, SGM_P1}))
                        f_mabhr <= {1'b0, lhr_c};
                    else
                        f_mabhr <= {1'b0, lhr_m1} + {1'b0, SGM_P1};
                    f_mcdhr <= (({1'b0, lhr_p1} + {1'b0, SGM_P1}) < ({1'b0, min_hr_prev} + {1'b0, p2_hr_r}))
                               ? ({1'b0, lhr_p1} + {1'b0, SGM_P1})
                               : ({1'b0, min_hr_prev} + {1'b0, p2_hr_r});
                    f_cost_q8 <= cost_q;
                    f_s4_q8   <= s4_q;
                    if (d_idx < MAX_DISP_H) begin
                        cost_ra <= (d_idx + 2 <= MAX_DISP_H) ? (row_addr + d_idx + 15'd2) : (row_addr + MAX_DISP_H);
                        s4_ra   <= (d_idx + 2 <= MAX_DISP_H) ? (row_addr + d_idx + 15'd2) : (row_addr + MAX_DISP_H);
                        lhr_ra  <= (d_idx + 2 <= MAX_DISP_H) ? (d_idx + 7'd2) : MAX_DISP_H;
                    end
                    st <= S_BWD_CALC2;
                end

                S_BWD_CALC2: begin
                    f_mhr <= (f_mabhr < f_mcdhr) ? f_mabhr : f_mcdhr;
                    st <= S_BWD_CALC3;
                end

                S_BWD_CALC3: begin
                    if (x_idx == W_H - 1) f_lhr_n <= {1'b0, cost_c_r};
                    else begin
                        nhr_raw = {2'b00, cost_c_r} + {1'b0, f_mhr} - {2'b00, min_hr_prev};
                        f_lhr_n <= (nhr_raw > 10'd255) ? 8'd255 : nhr_raw[7:0];
                    end
                    st <= S_BWD_WRIT;
                end

                S_BWD_WRIT: begin
                    // ---- WRIT：写 RAM + 最小值 + WTA + 右目表更新 ----
                    lhr_wa <= d_idx; lhr_wd <= f_lhr_n;
                    if (lhr_ping) lhra_we <= 1'b1; else lhrb_we <= 1'b1;
                    if (f_lhr_n < min_hr_next) min_hr_next <= f_lhr_n;

                    bwd_scost = {1'b0, s4_c_r} + {3'b0, f_lhr_n};
                    sct_wa <= d_idx; sct_wd <= bwd_scost; sct_we <= 1'b1;

                    if (d_idx <= x_idx) begin
                        if (bwd_scost < best_c_l) begin
                            best_c_l <= bwd_scost;
                            best_d_l <= d_idx;
                        end
                        mcr_ra      <= x_idx - d_idx;
                        bwd_xr_r    <= x_idx - d_idx;
                        scost_cur_r <= bwd_scost;
                        lhr_p1_r    <= f_lhr_p1;
                        st          <= S_BWD_RWAIT;
                    end else begin
                        lhr_m1   <= lhr_c; lhr_c <= f_lhr_p1;
                        cost_c_r <= f_cost_q8;
                        s4_c_r   <= f_s4_q8;
                        if (d_idx == MAX_DISP_H) begin
                            d_idx  <= 7'd0;
                            sct_ra <= 7'd0;
                            st     <= S_BWD_SEC;
                        end else begin
                            d_idx <= d_idx + 7'd1;
                            st    <= S_BWD_STEP;
                        end
                    end
                end

                S_BWD_RWAIT: begin
                    // 本拍 mcr_ra 已锁存，下拍 mcr_q 就绪；同时预发 d_idx+2 地址
                    cost_ra <= (d_idx + 2 <= MAX_DISP_H) ? (row_addr + d_idx + 15'd2) : (row_addr + MAX_DISP_H);
                    s4_ra   <= (d_idx + 2 <= MAX_DISP_H) ? (row_addr + d_idx + 15'd2) : (row_addr + MAX_DISP_H);
                    lhr_ra  <= (d_idx + 2 <= MAX_DISP_H) ? (d_idx + 7'd2) : MAX_DISP_H;
                    st      <= S_BWD_RWR;
                end

                S_BWD_RWR: begin
                    // 此时 mcr_q 为精确的 min_cost_r[bwd_xr_r]，cost_q/s4_q/lhr_q 仍为 d_idx+1
                    if (scost_cur_r < mcr_q) begin
                        mcr_wa <= bwd_xr_r; mcr_wd <= scost_cur_r; mcr_we <= 1'b1;
                        bdr_wa <= bwd_xr_r; bdr_wd <= d_idx;       bdr_we <= 1'b1;
                    end
                    lhr_m1   <= lhr_c; lhr_c <= lhr_p1_r;
                    cost_c_r <= f_cost_q8;
                    s4_c_r   <= f_s4_q8;
                    if (d_idx == MAX_DISP_H) begin
                        d_idx  <= 7'd0;
                        sct_ra <= 7'd0;
                        st     <= S_BWD_SEC;
                    end else begin
                        d_idx <= d_idx + 7'd1;
                        st    <= S_BWD_STEP;
                    end
                end

                S_BWD_SEC: begin
                    if (d_idx > 7'd0) begin
                        if ((d_idx - 7'd1) <= x_idx &&
                            ((d_idx - 7'd1) > best_d_l + 7'd1 || best_d_l > d_idx)) begin
                            if (sct_q < sec_c_l) sec_c_l <= sct_q;
                        end
                    end
                    if (d_idx == MAX_DISP_H + 1) begin
                        st <= S_BWD_END;
                    end else begin
                        sct_ra <= (d_idx < MAX_DISP_H) ? (d_idx + 7'd1) : MAX_DISP_H;
                        d_idx  <= d_idx + 7'd1;
                    end
                end

                S_BWD_END: begin
                    uniq_thr = (best_c_l >> UNIQ_SHIFT);
                    if (uniq_thr < 11'd5) uniq_thr = 11'd5;
                    dlr_wa <= x_idx;
                    dlr_wd <= (sec_c_l > best_c_l + uniq_thr) ? ((best_d_l == 7'd0) ? 7'd1 : best_d_l) : 7'd0;
                    dlr_we <= 1'b1;

                    yl_m1_r     <= yl_c_r;
                    min_hr_prev <= min_hr_next;
                    min_hr_next <= 8'd255;
                    lhr_ping    <= ~lhr_ping;
                    if (x_idx == 8'd0) begin
                        x_idx <= 8'd0;
                        st    <= S_LRC_ISS;
                    end else begin
                        x_idx    <= x_idx - 8'd1;
                        row_addr <= row_addr - D_CNT;
                        st       <= S_BWD_HDR;
                    end
                end

                // ---- 行尾真 LRC 左右一致性校验（零补洞） ----
                S_LRC_ISS: begin
                    cyl_ra <= x_idx;
                    dlr_ra <= x_idx;
                    st     <= S_LRC_W1;
                end

                S_LRC_W1: begin
                    st <= S_LRC_ISS2;
                end

                S_LRC_ISS2: begin
                    pyl_wa <= x_idx; pyl_wd <= cyl_q; pyl_we <= 1'b1;
                    lrc_dl_r <= dlr_q;
                    bdr_ra   <= (dlr_q != 7'd0 && x_idx >= dlr_q) ? (x_idx - dlr_q) : 8'd0;
                    st       <= S_LRC_W2;
                end

                S_LRC_W2: begin
                    st <= S_LRC_CAP;
                end

                S_LRC_CAP: begin
                    dl_wa <= x_idx;
                    if (lrc_dl_r != 7'd0 && x_idx >= lrc_dl_r &&
                        ((lrc_dl_r >= bdr_q ? lrc_dl_r - bdr_q : bdr_q - lrc_dl_r) <= LRC_TOL))
                        dl_wd <= lrc_dl_r;
                    else
                        dl_wd <= 7'd0;
                    case (ymod3)
                        2'd0: d0_we <= 1'b1;
                        2'd1: d1_we <= 1'b1;
                        default: d2_we <= 1'b1;
                    endcase
                    if (x_idx == W_H - 1) begin
                        x_idx  <= 8'd0;
                        med_dx <= 2'd0;
                        st     <= S_MED_ISS;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                        st    <= S_LRC_ISS;
                    end
                end

                // ---- 非补洞 3x3 掩膜中值 + 5/9 同值门控 (严格 1R/BSRAM/拍) ----
                S_MED_ISS: begin
                    ra_clamp = (x_idx + med_dx == 0) ? 8'd0 :
                               (x_idx + med_dx >= W_H + 1) ? (W_H - 1) : (x_idx + med_dx - 8'd1);
                    dl_ra <= ra_clamp;
                    st    <= S_MED_WAIT;
                end

                S_MED_WAIT: begin
                    st <= S_MED_ACC;
                end

                S_MED_ACC: begin
                    case (g0) 2'd0: med_w[med_dx] <= d0_q; 2'd1: med_w[med_dx] <= d1_q; default: med_w[med_dx] <= d2_q; endcase
                    case (g1) 2'd0: med_w[3+med_dx] <= d0_q; 2'd1: med_w[3+med_dx] <= d1_q; default: med_w[3+med_dx] <= d2_q; endcase
                    case (g2) 2'd0: med_w[6+med_dx] <= d0_q; 2'd1: med_w[6+med_dx] <= d1_q; default: med_w[6+med_dx] <= d2_q; endcase
                    if (med_dx == 2'd2) begin
                        med_dx <= 2'd0;
                        st     <= S_MED_OUT;
                    end else begin
                        med_dx <= med_dx + 2'd1;
                        st     <= S_MED_ISS;
                    end
                end

                S_MED_OUT: begin
                    med_c_r <= med_w[4];
                    st <= S_MED_CMP;
                end

                S_MED_CMP: begin
                    srt[0] <= mag0 ? med_w[0] : 7'd0;
                    srt[1] <= mag1 ? med_w[1] : 7'd0;
                    srt[2] <= mag2 ? med_w[2] : 7'd0;
                    srt[3] <= mag3 ? med_w[3] : 7'd0;
                    srt[4] <= mag4 ? med_w[4] : 7'd0;
                    srt[5] <= mag5 ? med_w[5] : 7'd0;
                    srt[6] <= mag6 ? med_w[6] : 7'd0;
                    srt[7] <= mag7 ? med_w[7] : 7'd0;
                    srt[8] <= mag8 ? med_w[8] : 7'd0;
                    med_ag <= {mag8, mag7, mag6, mag5, mag4, mag3, mag2, mag1, mag0};
                    st <= S_SORT0;
                end

                S_SORT0: begin
                    srt_mcnt <= {3'd0,mag0} + {3'd0,mag1} + {3'd0,mag2} + {3'd0,mag3} + {3'd0,mag4}
                             + {3'd0,mag5} + {3'd0,mag6} + {3'd0,mag7} + {3'd0,mag8};
                    if (srt[0] > srt[1]) begin srt[0] <= srt[1]; srt[1] <= srt[0]; end
                    if (srt[2] > srt[3]) begin srt[2] <= srt[3]; srt[3] <= srt[2]; end
                    if (srt[4] > srt[5]) begin srt[4] <= srt[5]; srt[5] <= srt[4]; end
                    if (srt[6] > srt[7]) begin srt[6] <= srt[7]; srt[7] <= srt[6]; end
                    st <= S_SORT1;
                end

                S_SORT1: begin
                    if (srt[1] > srt[2]) begin srt[1] <= srt[2]; srt[2] <= srt[1]; end
                    if (srt[3] > srt[4]) begin srt[3] <= srt[4]; srt[4] <= srt[3]; end
                    if (srt[5] > srt[6]) begin srt[5] <= srt[6]; srt[6] <= srt[5]; end
                    if (srt[7] > srt[8]) begin srt[7] <= srt[8]; srt[8] <= srt[7]; end
                    st <= S_SORT2;
                end

                S_SORT2: begin
                    if (srt[0] > srt[1]) begin srt[0] <= srt[1]; srt[1] <= srt[0]; end
                    if (srt[2] > srt[3]) begin srt[2] <= srt[3]; srt[3] <= srt[2]; end
                    if (srt[4] > srt[5]) begin srt[4] <= srt[5]; srt[5] <= srt[4]; end
                    if (srt[6] > srt[7]) begin srt[6] <= srt[7]; srt[7] <= srt[6]; end
                    st <= S_SORT3;
                end

                S_SORT3: begin
                    if (srt[1] > srt[2]) begin srt[1] <= srt[2]; srt[2] <= srt[1]; end
                    if (srt[3] > srt[4]) begin srt[3] <= srt[4]; srt[4] <= srt[3]; end
                    if (srt[5] > srt[6]) begin srt[5] <= srt[6]; srt[6] <= srt[5]; end
                    if (srt[7] > srt[8]) begin srt[7] <= srt[8]; srt[8] <= srt[7]; end
                    st <= S_SORT4;
                end

                S_SORT4: begin
                    if (srt[0] > srt[1]) begin srt[0] <= srt[1]; srt[1] <= srt[0]; end
                    if (srt[2] > srt[3]) begin srt[2] <= srt[3]; srt[3] <= srt[2]; end
                    if (srt[4] > srt[5]) begin srt[4] <= srt[5]; srt[5] <= srt[4]; end
                    if (srt[6] > srt[7]) begin srt[6] <= srt[7]; srt[7] <= srt[6]; end
                    st <= S_SORT5;
                end

                S_SORT5: begin
                    if (srt[1] > srt[2]) begin srt[1] <= srt[2]; srt[2] <= srt[1]; end
                    if (srt[3] > srt[4]) begin srt[3] <= srt[4]; srt[4] <= srt[3]; end
                    if (srt[5] > srt[6]) begin srt[5] <= srt[6]; srt[6] <= srt[5]; end
                    if (srt[7] > srt[8]) begin srt[7] <= srt[8]; srt[8] <= srt[7]; end
                    st <= S_SORT6;
                end

                S_SORT6: begin
                    if (srt[0] > srt[1]) begin srt[0] <= srt[1]; srt[1] <= srt[0]; end
                    if (srt[2] > srt[3]) begin srt[2] <= srt[3]; srt[3] <= srt[2]; end
                    if (srt[4] > srt[5]) begin srt[4] <= srt[5]; srt[5] <= srt[4]; end
                    if (srt[6] > srt[7]) begin srt[6] <= srt[7]; srt[7] <= srt[6]; end
                    st <= S_SORT7;
                end

                S_SORT7: begin
                    if (srt[1] > srt[2]) begin srt[1] <= srt[2]; srt[2] <= srt[1]; end
                    if (srt[3] > srt[4]) begin srt[3] <= srt[4]; srt[4] <= srt[3]; end
                    if (srt[5] > srt[6]) begin srt[5] <= srt[6]; srt[6] <= srt[5]; end
                    if (srt[7] > srt[8]) begin srt[7] <= srt[8]; srt[8] <= srt[7]; end
                    st <= S_SORT8;
                end

                S_SORT8: begin
                    if (srt[0] > srt[1]) begin srt[0] <= srt[1]; srt[1] <= srt[0]; end
                    if (srt[2] > srt[3]) begin srt[2] <= srt[3]; srt[3] <= srt[2]; end
                    if (srt[4] > srt[5]) begin srt[4] <= srt[5]; srt[5] <= srt[4]; end
                    if (srt[6] > srt[7]) begin srt[6] <= srt[7]; srt[7] <= srt[6]; end
                    st <= S_MED_SEL;
                end

                S_MED_SEL: begin
                    srt_idx   <= 5'd9 - {1'b0, srt_mcnt} + {2'b00, srt_mcnt[3:1]};
                    med_valid <= !(med_c_r == 7'd0 || cur_y < 10'd2 || x_idx == 8'd0 || x_idx == W_H - 1)
                                 && (srt_mcnt >= MIN_AGREE);
                    st <= S_MED_PICK;
                end

                S_MED_PICK: begin
                    out_wa <= x_idx;
                    out_we <= 1'b1;
                    if (med_valid) begin
                        out_wd     <= srt[srt_idx];
                        hist_idx_r <= srt[srt_idx][6:2];
                    end else begin
                        out_wd      <= 7'd0;
                        invalid_cnt <= invalid_cnt + 20'd1;
                    end
                    st <= S_MED_HIST;
                end

                S_MED_HIST: begin
                    if (med_valid) begin
                        hist_bin[hist_idx_r] <= hist_bin[hist_idx_r] + 16'd1;
                        hist_tot <= hist_tot + 16'd1;
                    end
                    if (x_idx == W_H - 1) begin
                        w_beat <= 5'd0;
                        sub_i  <= 4'd0;
                        out_y  <= (cur_y >= 10'd1) ? (cur_y - 10'd1) : 10'd0;
                        st     <= S_WR_ISS;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                        st    <= S_MED_ISS;
                    end
                end

                // ---- 写回 DDR3 (严格 1 拍读 1 像素打包 RGB565) ----
                S_WR_ISS: begin
                    out_ra <= {w_beat, sub_i[2:0]};
                    st     <= S_WR_WAIT;
                end

                S_WR_WAIT: begin
                    st <= S_WR_CAP;
                end

                S_WR_CAP: begin
                    pix_r = disp_to_rgb565(out_q, str_lo, str_hi, str_inv_q8, cmap_sel);
                    wpack[sub_i[2:0]*32 +: 16]    <= pix_r;
                    wpack[sub_i[2:0]*32+16 +: 16] <= pix_r;
                    if (sub_i == 4'd7) begin
                        sub_i <= 4'd0;
                        st    <= S_WR_REQ;
                    end else begin
                        sub_i <= sub_i + 4'd1;
                        st    <= S_WR_ISS;
                    end
                end

                S_WR_REQ: begin
                    wr_req  <= 1'b1;
                    wr_addr <= depth_base + {(({6'd0, out_y} * {6'd0, LINE_BEATS}) + {11'd0, w_beat}), 3'b000};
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
                            thr_lo_cnt <= hist_tot >> 5;
                            thr_hi_cnt <= hist_tot - (hist_tot >> 5);
                            next_lo    <= 7'd1;
                            next_hi    <= 7'd64;
                            st         <= S_HIST_FIN;
                        end else begin
                            cur_y    <= cur_y + 10'd1;
                            ymod5    <= (ymod5 == 3'd4) ? 3'd0 : (ymod5 + 3'd1);
                            ymod3    <= (ymod3 == 2'd2) ? 2'd0 : (ymod3 + 2'd1);
                            beat_idx <= 5'd0;
                            st       <= S_RD_A_REQ;
                        end
                    end else begin
                        w_beat <= w_beat + 5'd1;
                        sub_i  <= 4'd0;
                        st     <= S_WR_ISS;
                    end
                end

                // ---- 帧尾 32 拍更新 P3..P97 拉伸区间 + 移位倒数 ----
                S_HIST_FIN: begin
                    if (hbin_i < 6'd32) begin
                        if (h_acc < thr_lo_cnt && h_acc + hist_bin[hbin_i[4:0]] >= thr_lo_cnt)
                            next_lo <= {hbin_i[4:0], 2'b00};
                        if (h_acc < thr_hi_cnt && h_acc + hist_bin[hbin_i[4:0]] >= thr_hi_cnt)
                            next_hi <= {hbin_i[4:0], 2'b11};
                        h_acc  <= h_acc + hist_bin[hbin_i[4:0]];
                        hbin_i <= hbin_i + 6'd1;
                    end else begin
                        next_lo   = (next_lo == 7'd0) ? 7'd1 : next_lo;
                        next_hi   = (next_hi > next_lo + 7'd4) ? next_hi : (next_lo + 7'd8);
                        next_span = next_hi - next_lo;
                        str_lo    <= next_lo;
                        str_hi    <= next_hi;
                        if (next_span <= 7'd8)       str_inv_q8 <= 9'd255;
                        else if (next_span <= 7'd12) str_inv_q8 <= 9'd170;
                        else if (next_span <= 7'd16) str_inv_q8 <= 9'd128;
                        else if (next_span <= 7'd24) str_inv_q8 <= 9'd85;
                        else if (next_span <= 7'd32) str_inv_q8 <= 9'd64;
                        else if (next_span <= 7'd48) str_inv_q8 <= 9'd42;
                        else if (next_span <= 7'd64) str_inv_q8 <= 9'd32;
                        else                         str_inv_q8 <= 9'd20;
                        invalid_pct <= ((invalid_cnt * 20'd273) >> 18) > 20'd100 ? 8'd100 : ((invalid_cnt * 20'd273) >> 18);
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
