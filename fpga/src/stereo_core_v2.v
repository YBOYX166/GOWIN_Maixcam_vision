// =====================================================================
// stereo_core_v2 —— v2.2 可综合流式双目立体匹配核（纯整数定点，零 DSP，零除法）
//   严格对齐 tools/fpga_depth_golden.py (commit 9a08a0d) 的算法结构：
//     1) 2x 水平盒式均值降采样 (400 -> 200 列)，左目坐标系 x_R = x_L - d
//     2) 5x5 对称 16-bit Census 汉明距盒式聚合 (0..90)
//        + 3x3 水平梯度 |I(x+1)-I(x-1)| 绝对差 (0..36) -> 免疫双目自动曝光/白平衡差
//     3) 5 路径流式 SGM (L->R, T->B, TL->BR, TR->BL + 行内 R->L) + 边缘自适应 P2
//        - 平坦区强平滑 P2_FLAT=88，亮度边缘弱罚 P2_EDGE=20（1 比较器 + 1 选择器）
//     4) 比值唯一性校验 (sec - best > max(5, best >> UNIQ_SHIFT))
//        + 同遍免费维护右目最小代价表 (min_cost_r[x_R], best_d_r[x_R])
//        + 行尾 W_H 拍真 LRC 左右一致性校验 (|d_L - d_R| <= LRC_TOL)
//     5) 非补洞 3x3 掩膜中值 + 5/9 同值门控（中心为 0 永远输出纯黑 0，忠于原始黑边）
//     6) 32-bin 帧间自适应 P3..P97 拉伸 + Turbo RGB565 输出（倒数 LUT，零除法器）
//
//   综合/时序设计（Gowin GW5AT-138 / BX72, ddr_clk_x1 = 100 MHz）：
//     - 全程 1 拍 1 个 (x, d) / 1 个像素流式处理，零 k=0..111 展开大循环
//     - 全部行缓冲与代价表采用标准 BSRAM 读写模板，单时钟域，零新增时钟，零 IDDR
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

    // ---------------- 1) 5 行旋转亮度与 16-bit Census (BSRAM) ----------------
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yl4 [0:255];

    (* syn_ramstyle = "block_ram" *) reg [7:0]  yr0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yr1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yr2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yr3 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  yr4 [0:255];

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

    // ---------------- 2) 3 行旋转 6-bit 有符号水平梯度 x-Sobel ----------------
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxl0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxl1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxl2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxr0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxr1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg signed [5:0] gxr2 [0:255];

    // ---------------- 3) 行内代价与 SGM 路径缓存 (BSRAM) ----------------
    (* syn_ramstyle = "block_ram" *) reg [6:0]  cost_row [0:ROW_SIZE-1]; // AD-Census (0..127)
    (* syn_ramstyle = "block_ram" *) reg [9:0]  s4_row   [0:ROW_SIZE-1]; // 前向 4 路径和 (0..1020)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  lv_buf   [0:ROW_SIZE-1]; // 上->下 (T->B)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldl_buf  [0:ROW_SIZE-1]; // 左上->右下 (TL->BR)
    (* syn_ramstyle = "block_ram" *) reg [7:0]  ldr_buf  [0:ROW_SIZE-1]; // 右上->左下 (TR->BL)

    // 当前/上一像素单列 SGM 向量 (双乒乓 128x8)
    (* syn_ramstyle = "block_ram" *) reg [7:0] lh_a [0:127];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lh_b [0:127];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lhr_a [0:127];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lhr_b [0:127];

    // 行级标量状态缓存 (256 项)
    (* syn_ramstyle = "block_ram" *) reg [7:0] min_v_row   [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] min_dl_row  [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] min_dr_row  [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] prev_yl_row [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] cur_yl_row  [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] cur_yr_row  [0:255];

    // ---------------- 4) LRC 行表与 3 行非补洞中值缓存 ----------------
    (* syn_ramstyle = "block_ram" *) reg [6:0]  d_l_row    [0:255];
    (* syn_ramstyle = "block_ram" *) reg [10:0] min_cost_r [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  best_d_r   [0:255];

    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl0     [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl1     [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  dl2     [0:255];
    (* syn_ramstyle = "block_ram" *) reg [6:0]  out_row [0:255];

    // ---------------- 5) 32-bin 帧间自适应 P3..P97 拉伸 ----------------
    reg [15:0] hist_bin [0:31];
    reg [15:0] hist_tot;
    reg [6:0]  str_lo, str_hi;
    reg [8:0]  str_inv_q8; // approx 255*256 / span -> 移位乘法归一化

    // ---------------- 纯组合轻量辅助函数 ----------------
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
                    prod = num * inv_q8; // 单级 7x9 小位宽乘法 (可在 100MHz 1 拍收敛)
                    t    = (prod[15:8] > 8'd255) ? 8'd255 : prod[15:8];
                end
                if (sel == 2'd3) begin
                    r5 = t[7:3]; g6 = t[7:2]; b5 = t[7:3];
                end else begin
                    case (t[7:6])
                        2'b00: begin r5 = 5'd0;    g6 = t[5:0];          b5 = 5'd31;          end
                        2'b01: begin r5 = 5'd0;    g6 = 6'd63;           b5 = 5'd31 - t[5:1]; end
                        2'b10: begin r5 = t[5:1];  g6 = 6'd63;           b5 = 5'd0;           end
                        default: begin r5 = 5'd31; g6 = 6'd63 - t[5:0];  b5 = 5'd0;           end
                    endcase
                end
                disp_to_rgb565 = {r5, g6, b5};
            end
        end
    endfunction

    // 环形槽位辅助
    function [2:0] wrap5;
        input [3:0] v;
        begin
            if (v >= 4'd10)     wrap5 = v - 4'd10;
            else if (v >= 4'd5) wrap5 = v - 4'd5;
            else                wrap5 = v[2:0];
        end
    endfunction

    function [1:0] wrap3;
        input [2:0] v;
        begin
            if (v >= 3'd6)      wrap3 = v - 3'd6;
            else if (v >= 3'd3) wrap3 = v - 3'd3;
            else                wrap3 = v[1:0];
        end
    endfunction

    function [7:0] rd_yl; input [2:0] s; input [7:0] x; begin
        case (s) 3'd0: rd_yl=yl0[x]; 3'd1: rd_yl=yl1[x]; 3'd2: rd_yl=yl2[x]; 3'd3: rd_yl=yl3[x]; default: rd_yl=yl4[x]; endcase
    end endfunction
    function [7:0] rd_yr; input [2:0] s; input [7:0] x; begin
        case (s) 3'd0: rd_yr=yr0[x]; 3'd1: rd_yr=yr1[x]; 3'd2: rd_yr=yr2[x]; 3'd3: rd_yr=yr3[x]; default: rd_yr=yr4[x]; endcase
    end endfunction
    function [15:0] rd_cl; input [2:0] s; input [7:0] x; begin
        case (s) 3'd0: rd_cl=cl0[x]; 3'd1: rd_cl=cl1[x]; 3'd2: rd_cl=cl2[x]; 3'd3: rd_cl=cl3[x]; default: rd_cl=cl4[x]; endcase
    end endfunction
    function [15:0] rd_cr; input [2:0] s; input [7:0] x; begin
        case (s) 3'd0: rd_cr=cr0[x]; 3'd1: rd_cr=cr1[x]; 3'd2: rd_cr=cr2[x]; 3'd3: rd_cr=cr3[x]; default: rd_cr=cr4[x]; endcase
    end endfunction
    function signed [5:0] rd_gxl; input [1:0] s; input [7:0] x; begin
        case (s) 2'd0: rd_gxl=gxl0[x]; 2'd1: rd_gxl=gxl1[x]; default: rd_gxl=gxl2[x]; endcase
    end endfunction
    function signed [5:0] rd_gxr; input [1:0] s; input [7:0] x; begin
        case (s) 2'd0: rd_gxr=gxr0[x]; 2'd1: rd_gxr=gxr1[x]; default: rd_gxr=gxr2[x]; endcase
    end endfunction
    function [6:0] rd_dl; input [1:0] s; input [7:0] x; begin
        case (s) 2'd0: rd_dl=dl0[x]; 2'd1: rd_dl=dl1[x]; default: rd_dl=dl2[x]; endcase
    end endfunction

    // ---------------- 主控状态机 ----------------
    localparam [4:0]
        S_IDLE      = 5'd0,
        S_CLR_ROW   = 5'd1,
        S_RD_A_REQ  = 5'd2,
        S_RD_A_WAIT = 5'd3,
        S_RD_B_REQ  = 5'd4,
        S_RD_B_WAIT = 5'd5,
        S_PREP_GX   = 5'd6,
        S_PREP_CEN  = 5'd7,
        S_COST_STEP = 5'd8,
        S_SGM_FWD   = 5'd9,
        S_SGM_FWD_E = 5'd10,
        S_SGM_BWD   = 5'd11,
        S_SGM_BWD_S = 5'd12,
        S_SGM_BWD_E = 5'd13,
        S_LRC_CHK   = 5'd14,
        S_MED_STEP  = 5'd15,
        S_WR_PACK   = 5'd16,
        S_WR_REQ    = 5'd17,
        S_WR_ACK    = 5'd18,
        S_HIST_FIN  = 5'd19,
        S_DONE      = 5'd20;

    reg [4:0]  st;
    reg [9:0]  cur_y, out_y;
    reg [2:0]  ymod5;
    reg [1:0]  ymod3;
    reg [4:0]  beat_idx, w_beat;
    reg [3:0]  sub_i;
    reg [7:0]  x_idx;
    reg [6:0]  d_idx;
    reg [14:0] row_addr;
    reg [19:0] invalid_cnt;
    reg        lh_ping, lhr_ping;

    // 帧内 256-bit 读行缓存（每次 1 beat 逐拍写入 cur_yl_row/cur_yr_row）
    reg [255:0] rd_buf;

    // 流式 SGM 标量状态
    reg [7:0]  min_h_prev, min_h_next;
    reg [7:0]  min_hr_prev, min_hr_next;
    reg [7:0]  min_v_next, min_dl_next, min_dr_next;
    reg [7:0]  p2_h_r, p2_v_r, p2_dl_r, p2_dr_r, p2_hr_r;
    reg [7:0]  yl_c_r;
    reg [10:0] best_c_l, sec_c_l;
    reg [6:0]  best_d_l;
    reg [10:0] scost_row_tmp [0:127];

    // 写回打包缓存
    reg [255:0] wpack;
    reg [15:0]  pix_r;

    // 直方图收尾
    reg [5:0]  hbin_i;
    reg [15:0] h_acc, thr_lo_cnt, thr_hi_cnt;
    reg [6:0]  next_lo, next_hi;
    reg [6:0]  next_span;

    // 临时组合变量
    integer k, dx, dy, xr_i;
    reg [2:0]  sl0, sl1, sl2, sl3, sl4, sc_s;
    reg [1:0]  g0, g1, g2;
    reg [7:0]  yc_l, yc_r, yn_l, yn_r;
    reg [15:0] cword_l, cword_r;
    reg [8:0]  s_cen;
    reg [8:0]  s_gx;
    reg [6:0]  cen_c, ad_c;
    reg [7:0]  ci_v, p_l, p_lm1, p_lp1;
    reg [7:0]  pv, pvm1, pvp1, pdl, pdlm1, pdlp1, pdr, pdrm1, pdrp1;
    reg [7:0]  lh_n, lv_n, ldl_n, ldr_n, lhr_n;
    reg [10:0] scost_v, uniq_thr;
    reg [6:0]  med_c, med_n, mvals [0:8], mtmp;
    reg [3:0]  mcnt;
    reg [15:0] div_rem;
    reg [8:0]  div_q;
    integer    b;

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
            lh_ping     <= 1'b0;
            lhr_ping    <= 1'b0;
            invalid_cnt <= 20'd0;
            invalid_pct <= 8'd0;
            hist_tot    <= 16'd0;
            str_lo      <= 7'd1;
            str_hi      <= 7'd64;
            str_inv_q8  <= 9'd255;
            min_h_prev  <= 8'd0;
            min_h_next  <= 8'd255;
            min_hr_prev <= 8'd0;
            min_hr_next <= 8'd255;
            min_v_next  <= 8'd255;
            min_dl_next <= 8'd255;
            min_dr_next <= 8'd255;
            for (k = 0; k < 32; k = k + 1) hist_bin[k] <= 16'd0;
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

                // ---- 清零行级标量表 (W_H 拍) ----
                S_CLR_ROW: begin
                    min_v_row[x_idx]   <= 8'd0;
                    min_dl_row[x_idx]  <= 8'd0;
                    min_dr_row[x_idx]  <= 8'd0;
                    prev_yl_row[x_idx] <= 8'd0;
                    d_l_row[x_idx]     <= 7'd0;
                    out_row[x_idx]     <= 7'd0;
                    dl0[x_idx]         <= 7'd0;
                    dl1[x_idx]         <= 7'd0;
                    dl2[x_idx]         <= 7'd0;
                    yl0[x_idx] <= 8'd0; yl1[x_idx] <= 8'd0; yl2[x_idx] <= 8'd0; yl3[x_idx] <= 8'd0; yl4[x_idx] <= 8'd0;
                    yr0[x_idx] <= 8'd0; yr1[x_idx] <= 8'd0; yr2[x_idx] <= 8'd0; yr3[x_idx] <= 8'd0; yr4[x_idx] <= 8'd0;
                    cl0[x_idx] <= 16'd0; cl1[x_idx] <= 16'd0; cl2[x_idx] <= 16'd0; cl3[x_idx] <= 16'd0; cl4[x_idx] <= 16'd0;
                    cr0[x_idx] <= 16'd0; cr1[x_idx] <= 16'd0; cr2[x_idx] <= 16'd0; cr3[x_idx] <= 16'd0; cr4[x_idx] <= 16'd0;
                    gxl0[x_idx] <= 6'sd0; gxl1[x_idx] <= 6'sd0; gxl2[x_idx] <= 6'sd0;
                    gxr0[x_idx] <= 6'sd0; gxr1[x_idx] <= 6'sd0; gxr2[x_idx] <= 6'sd0;
                    if (x_idx == W_H - 1) begin
                        x_idx    <= 8'd0;
                        beat_idx <= 5'd0;
                        st       <= S_RD_A_REQ;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 读左目 1 行 (25 beat x 16px = 400 -> 200) ----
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
                        for (k = 0; k < 8; k = k + 1) begin
                            yc_l = rgb565_luma(rd_data[k*32 +: 16]);
                            yn_l = rgb565_luma(rd_data[k*32+16 +: 16]);
                            cur_yl_row[{beat_idx, k[2:0]}] <= ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                            case (ymod5)
                                3'd0: yl0[{beat_idx, k[2:0]}] <= ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                                3'd1: yl1[{beat_idx, k[2:0]}] <= ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                                3'd2: yl2[{beat_idx, k[2:0]}] <= ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                                3'd3: yl3[{beat_idx, k[2:0]}] <= ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                                default: yl4[{beat_idx, k[2:0]}] <= ({1'b0, yc_l} + {1'b0, yn_l}) >> 1;
                            endcase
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

                // ---- 读右目 1 行 (25 beat x 16px = 400 -> 200) ----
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
                        for (k = 0; k < 8; k = k + 1) begin
                            yc_r = rgb565_luma(rd_data[k*32 +: 16]);
                            yn_r = rgb565_luma(rd_data[k*32+16 +: 16]);
                            cur_yr_row[{beat_idx, k[2:0]}] <= ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                            case (ymod5)
                                3'd0: yr0[{beat_idx, k[2:0]}] <= ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                                3'd1: yr1[{beat_idx, k[2:0]}] <= ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                                3'd2: yr2[{beat_idx, k[2:0]}] <= ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                                3'd3: yr3[{beat_idx, k[2:0]}] <= ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                                default: yr4[{beat_idx, k[2:0]}] <= ({1'b0, yc_r} + {1'b0, yn_r}) >> 1;
                            endcase
                        end
                        if (beat_idx == LINE_BEATS - 1) begin
                            beat_idx <= 5'd0;
                            x_idx    <= 8'd0;
                            st       <= S_PREP_GX;
                        end else begin
                            beat_idx <= beat_idx + 5'd1;
                            st       <= S_RD_B_REQ;
                        end
                    end
                end

                // ---- 1 像素/拍 计算 6-bit 有符号水平梯度 x-Sobel ----
                S_PREP_GX: begin
                    if (x_idx == 8'd0 || x_idx == W_H - 1) begin
                        case (ymod3)
                            2'd0: begin gxl0[x_idx] <= 6'sd0; gxr0[x_idx] <= 6'sd0; end
                            2'd1: begin gxl1[x_idx] <= 6'sd0; gxr1[x_idx] <= 6'sd0; end
                            default: begin gxl2[x_idx] <= 6'sd0; gxr2[x_idx] <= 6'sd0; end
                        endcase
                    end else begin
                        case (ymod3)
                            2'd0: begin
                                gxl0[x_idx] <= clip_gx($signed({2'b0, cur_yl_row[x_idx+1]}) - $signed({2'b0, cur_yl_row[x_idx-1]}));
                                gxr0[x_idx] <= clip_gx($signed({2'b0, cur_yr_row[x_idx+1]}) - $signed({2'b0, cur_yr_row[x_idx-1]}));
                            end
                            2'd1: begin
                                gxl1[x_idx] <= clip_gx($signed({2'b0, cur_yl_row[x_idx+1]}) - $signed({2'b0, cur_yl_row[x_idx-1]}));
                                gxr1[x_idx] <= clip_gx($signed({2'b0, cur_yr_row[x_idx+1]}) - $signed({2'b0, cur_yr_row[x_idx-1]}));
                            end
                            default: begin
                                gxl2[x_idx] <= clip_gx($signed({2'b0, cur_yl_row[x_idx+1]}) - $signed({2'b0, cur_yl_row[x_idx-1]}));
                                gxr2[x_idx] <= clip_gx($signed({2'b0, cur_yr_row[x_idx+1]}) - $signed({2'b0, cur_yr_row[x_idx-1]}));
                            end
                        endcase
                    end
                    if (x_idx == W_H - 1) begin
                        x_idx <= 8'd0;
                        st    <= S_PREP_CEN;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 1 像素/拍 计算 5x5 对称 16-bit Census ----
                S_PREP_CEN: begin
                    sl0 = wrap5({1'b0, ymod5} + 4'd1);
                    sl1 = wrap5({1'b0, ymod5} + 4'd2);
                    sl2 = wrap5({1'b0, ymod5} + 4'd3); // 中心行 cur_y - 2
                    sl3 = wrap5({1'b0, ymod5} + 4'd4);
                    sl4 = ymod5;

                    cword_l = 16'd0;
                    cword_r = 16'd0;
                    if (cur_y >= 10'd4 && x_idx >= 8'd2 && x_idx < W_H - 2) begin
                        yc_l = rd_yl(sl2, x_idx);
                        cword_l[0]  = (rd_yl(sl0, x_idx-2) < yc_l);
                        cword_l[1]  = (rd_yl(sl0, x_idx)   < yc_l);
                        cword_l[2]  = (rd_yl(sl0, x_idx+2) < yc_l);
                        cword_l[3]  = (rd_yl(sl1, x_idx-1) < yc_l);
                        cword_l[4]  = (rd_yl(sl1, x_idx)   < yc_l);
                        cword_l[5]  = (rd_yl(sl1, x_idx+1) < yc_l);
                        cword_l[6]  = (rd_yl(sl2, x_idx-2) < yc_l);
                        cword_l[7]  = (rd_yl(sl2, x_idx-1) < yc_l);
                        cword_l[8]  = (rd_yl(sl2, x_idx+1) < yc_l);
                        cword_l[9]  = (rd_yl(sl2, x_idx+2) < yc_l);
                        cword_l[10] = (rd_yl(sl3, x_idx-1) < yc_l);
                        cword_l[11] = (rd_yl(sl3, x_idx)   < yc_l);
                        cword_l[12] = (rd_yl(sl3, x_idx+1) < yc_l);
                        cword_l[13] = (rd_yl(sl4, x_idx-2) < yc_l);
                        cword_l[14] = (rd_yl(sl4, x_idx)   < yc_l);
                        cword_l[15] = (rd_yl(sl4, x_idx+2) < yc_l);

                        yc_r = rd_yr(sl2, x_idx);
                        cword_r[0]  = (rd_yr(sl0, x_idx-2) < yc_r);
                        cword_r[1]  = (rd_yr(sl0, x_idx)   < yc_r);
                        cword_r[2]  = (rd_yr(sl0, x_idx+2) < yc_r);
                        cword_r[3]  = (rd_yr(sl1, x_idx-1) < yc_r);
                        cword_r[4]  = (rd_yr(sl1, x_idx)   < yc_r);
                        cword_r[5]  = (rd_yr(sl1, x_idx+1) < yc_r);
                        cword_r[6]  = (rd_yr(sl2, x_idx-2) < yc_r);
                        cword_r[7]  = (rd_yr(sl2, x_idx-1) < yc_r);
                        cword_r[8]  = (rd_yr(sl2, x_idx+1) < yc_r);
                        cword_r[9]  = (rd_yr(sl2, x_idx+2) < yc_r);
                        cword_r[10] = (rd_yr(sl3, x_idx-1) < yc_r);
                        cword_r[11] = (rd_yr(sl3, x_idx)   < yc_r);
                        cword_r[12] = (rd_yr(sl3, x_idx+1) < yc_r);
                        cword_r[13] = (rd_yr(sl4, x_idx-2) < yc_r);
                        cword_r[14] = (rd_yr(sl4, x_idx)   < yc_r);
                        cword_r[15] = (rd_yr(sl4, x_idx+2) < yc_r);
                    end

                    case (sl2)
                        3'd0: begin cl0[x_idx] <= cword_l; cr0[x_idx] <= cword_r; end
                        3'd1: begin cl1[x_idx] <= cword_l; cr1[x_idx] <= cword_r; end
                        3'd2: begin cl2[x_idx] <= cword_l; cr2[x_idx] <= cword_r; end
                        3'd3: begin cl3[x_idx] <= cword_l; cr3[x_idx] <= cword_r; end
                        default: begin cl4[x_idx] <= cword_l; cr4[x_idx] <= cword_r; end
                    endcase

                    if (x_idx == W_H - 1) begin
                        x_idx    <= 8'd0;
                        d_idx    <= 7'd0;
                        row_addr <= 15'd0;
                        st       <= S_COST_STEP;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 流式 1 拍 1 个 (x, d) 构建 5x5 Census + 3x3 x-Sobel 代价行 ----
                S_COST_STEP: begin
                    if (cur_y < 10'd4) begin
                        cost_row[row_addr] <= (d_idx > x_idx) ? 7'd127 : 7'd64;
                    end else if (d_idx > x_idx) begin
                        cost_row[row_addr] <= 7'd127;
                    end else begin
                        s_cen = 9'd0;
                        for (dy = -2; dy <= 2; dy = dy + 1) begin
                            sc_s = wrap5({1'b0, ymod5} + (dy + 5));
                            for (dx = -2; dx <= 2; dx = dx + 1) begin
                                if ((x_idx + dx >= 0) && (x_idx + dx < W_H) &&
                                    (x_idx - d_idx + dx >= 0) && (x_idx - d_idx + dx < W_H)) begin
                                    s_cen = s_cen + {4'd0, popcnt16(
                                        rd_cl(sc_s, x_idx + dx) ^ rd_cr(sc_s, x_idx - d_idx + dx)
                                    )};
                                end
                            end
                        end
                        cen_c = (s_cen[8:2] > 7'd90) ? 7'd90 : s_cen[8:2];

                        s_gx = 9'd0;
                        for (dy = -1; dy <= 1; dy = dy + 1) begin
                            g0 = wrap3({1'b0, ymod3} + (dy + 3));
                            for (dx = -1; dx <= 1; dx = dx + 1) begin
                                if ((x_idx + dx >= 0) && (x_idx + dx < W_H) &&
                                    (x_idx - d_idx + dx >= 0) && (x_idx - d_idx + dx < W_H)) begin
                                    s_gx = s_gx + {3'd0, abs6_diff(
                                        rd_gxl(g0, x_idx + dx), rd_gxr(g0, x_idx - d_idx + dx)
                                    )};
                                end
                            end
                        end
                        ad_c = (s_gx[8:2] > 7'd36) ? 7'd36 : s_gx[8:2];
                        cost_row[row_addr] <= (cen_c + ad_c > 7'd127) ? 7'd127 : (cen_c + ad_c);
                    end

                    row_addr <= row_addr + 15'd1;
                    if (d_idx == MAX_DISP_H) begin
                        d_idx <= 7'd0;
                        if (x_idx == W_H - 1) begin
                            x_idx       <= 8'd0;
                            row_addr    <= 15'd0;
                            lh_ping     <= 1'b0;
                            min_h_prev  <= 8'd0;
                            min_h_next  <= 8'd255;
                            min_v_next  <= 8'd255;
                            min_dl_next <= 8'd255;
                            min_dr_next <= 8'd255;
                            p2_h_r      <= SGM_P2_FLAT;
                            p2_v_r      <= SGM_P2_FLAT;
                            p2_dl_r     <= SGM_P2_FLAT;
                            p2_dr_r     <= SGM_P2_FLAT;
                            st          <= S_SGM_FWD;
                        end else begin
                            x_idx <= x_idx + 8'd1;
                        end
                    end else begin
                        d_idx <= d_idx + 7'd1;
                    end
                end

                // ---- 流式 1 拍 1 个 (x, d)：前向 4 路径 SGM (L->R, T->B, TL->BR, TR->BL) ----
                S_SGM_FWD: begin
                    // 像素首拍锁存边缘自适应 P2
                    if (d_idx == 7'd0) begin
                        yl_c_r = cur_yl_row[x_idx];
                        p2_h_r  <= (x_idx > 0 && abs8_diff(yl_c_r, cur_yl_row[x_idx-1]) >= EDGE_THR) ? SGM_P2_EDGE : SGM_P2_FLAT;
                        p2_v_r  <= (cur_y > 0 && abs8_diff(yl_c_r, prev_yl_row[x_idx]) >= EDGE_THR)  ? SGM_P2_EDGE : SGM_P2_FLAT;
                        p2_dl_r <= (cur_y > 0 && x_idx > 0 && abs8_diff(yl_c_r, prev_yl_row[x_idx-1]) >= EDGE_THR) ? SGM_P2_EDGE : SGM_P2_FLAT;
                        p2_dr_r <= (cur_y > 0 && x_idx < W_H - 1 && abs8_diff(yl_c_r, prev_yl_row[x_idx+1]) >= EDGE_THR) ? SGM_P2_EDGE : SGM_P2_FLAT;
                    end

                    ci_v = {1'b0, cost_row[row_addr]};
                    if (x_idx == 8'd0) begin
                        lh_n = ci_v;
                    end else begin
                        p_l   = lh_ping ? lh_b[d_idx] : lh_a[d_idx];
                        p_lm1 = (d_idx > 0) ? (lh_ping ? lh_b[d_idx-1] : lh_a[d_idx-1]) : 8'd255;
                        p_lp1 = (d_idx < MAX_DISP_H) ? (lh_ping ? lh_b[d_idx+1] : lh_a[d_idx+1]) : 8'd255;
                        lh_n  = sgm_update(ci_v, p_l, p_lm1, p_lp1, min_h_prev, p2_h_r);
                    end

                    if (cur_y <= 10'd4) begin
                        lv_n  = ci_v;
                        ldl_n = ci_v;
                        ldr_n = ci_v;
                    end else begin
                        pv   = lv_buf[row_addr];
                        pvm1 = (d_idx > 0) ? lv_buf[row_addr - 1] : 8'd255;
                        pvp1 = (d_idx < MAX_DISP_H) ? lv_buf[row_addr + 1] : 8'd255;
                        lv_n = sgm_update(ci_v, pv, pvm1, pvp1, min_v_row[x_idx], p2_v_r);

                        if (x_idx > 0) begin
                            pdl   = ldl_buf[row_addr - D_CNT];
                            pdlm1 = (d_idx > 0) ? ldl_buf[row_addr - D_CNT - 1] : 8'd255;
                            pdlp1 = (d_idx < MAX_DISP_H) ? ldl_buf[row_addr - D_CNT + 1] : 8'd255;
                            ldl_n = sgm_update(ci_v, pdl, pdlm1, pdlp1, min_dl_row[x_idx - 1], p2_dl_r);
                        end else begin
                            ldl_n = ci_v;
                        end

                        if (x_idx < W_H - 1) begin
                            pdr   = ldr_buf[row_addr + D_CNT];
                            pdrm1 = (d_idx > 0) ? ldr_buf[row_addr + D_CNT - 1] : 8'd255;
                            pdrp1 = (d_idx < MAX_DISP_H) ? ldr_buf[row_addr + D_CNT + 1] : 8'd255;
                            ldr_n = sgm_update(ci_v, pdr, pdrm1, pdrp1, min_dr_row[x_idx + 1], p2_dr_r);
                        end else begin
                            ldr_n = ci_v;
                        end
                    end

                    if (lh_ping) lh_a[d_idx] <= lh_n;
                    else         lh_b[d_idx] <= lh_n;

                    lv_buf[row_addr]  <= lv_n;
                    ldl_buf[row_addr] <= ldl_n;
                    ldr_buf[row_addr] <= ldr_n;
                    s4_row[row_addr]  <= {2'b0, lh_n} + {2'b0, lv_n} + {2'b0, ldl_n} + {2'b0, ldr_n};

                    if (lh_n  < min_h_next)  min_h_next  <= lh_n;
                    if (lv_n  < min_v_next)  min_v_next  <= lv_n;
                    if (ldl_n < min_dl_next) min_dl_next <= ldl_n;
                    if (ldr_n < min_dr_next) min_dr_next <= ldr_n;

                    if (d_idx == MAX_DISP_H) begin
                        d_idx <= 7'd0;
                        st    <= S_SGM_FWD_E;
                    end else begin
                        d_idx    <= d_idx + 7'd1;
                        row_addr <= row_addr + 15'd1;
                    end
                end

                S_SGM_FWD_E: begin
                    min_v_row[x_idx]  <= min_v_next;
                    min_dl_row[x_idx] <= min_dl_next;
                    min_dr_row[x_idx] <= min_dr_next;
                    min_h_prev        <= min_h_next;
                    min_h_next        <= 8'd255;
                    min_v_next        <= 8'd255;
                    min_dl_next       <= 8'd255;
                    min_dr_next       <= 8'd255;
                    lh_ping           <= ~lh_ping;

                    if (x_idx == W_H - 1) begin
                        x_idx <= 8'd0;
                        st    <= S_SGM_BWD_S; // 复用 1 轮 W_H 拍初始化右目表
                    end else begin
                        x_idx    <= x_idx + 8'd1;
                        row_addr <= row_addr + 15'd1;
                        st       <= S_SGM_FWD;
                    end
                end

                // ---- 初始化右目最佳表 (W_H 拍) ----
                S_SGM_BWD_S: begin
                    min_cost_r[x_idx] <= 11'd2047;
                    best_d_r[x_idx]   <= 7'd0;
                    d_l_row[x_idx]    <= 7'd0;
                    if (x_idx == W_H - 1) begin
                        x_idx       <= W_H - 1;
                        d_idx       <= 7'd0;
                        row_addr    <= ROW_SIZE - D_CNT;
                        lhr_ping    <= 1'b0;
                        min_hr_prev <= 8'd0;
                        min_hr_next <= 8'd255;
                        best_c_l    <= 11'd2047;
                        sec_c_l     <= 11'd2047;
                        best_d_l    <= 7'd0;
                        st          <= S_SGM_BWD;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 第 5 路径 (R->L) + 左目 WTA + 单遍更新右目最佳表 ----
                S_SGM_BWD: begin
                    if (d_idx == 7'd0) begin
                        yl_c_r = cur_yl_row[x_idx];
                        p2_hr_r <= (x_idx < W_H - 1 && abs8_diff(yl_c_r, cur_yl_row[x_idx+1]) >= EDGE_THR) ? SGM_P2_EDGE : SGM_P2_FLAT;
                    end

                    ci_v = {1'b0, cost_row[row_addr + d_idx]};
                    if (x_idx == W_H - 1) begin
                        lhr_n = ci_v;
                    end else begin
                        p_l   = lhr_ping ? lhr_b[d_idx] : lhr_a[d_idx];
                        p_lm1 = (d_idx > 0) ? (lhr_ping ? lhr_b[d_idx-1] : lhr_a[d_idx-1]) : 8'd255;
                        p_lp1 = (d_idx < MAX_DISP_H) ? (lhr_ping ? lhr_b[d_idx+1] : lhr_a[d_idx+1]) : 8'd255;
                        lhr_n = sgm_update(ci_v, p_l, p_lm1, p_lp1, min_hr_prev, p2_hr_r);
                    end

                    if (lhr_ping) lhr_a[d_idx] <= lhr_n;
                    else          lhr_b[d_idx] <= lhr_n;
                    if (lhr_n < min_hr_next) min_hr_next <= lhr_n;

                    scost_v = {1'b0, s4_row[row_addr + d_idx]} + {3'b0, lhr_n};
                    scost_row_tmp[d_idx] <= scost_v;

                    if (d_idx <= x_idx) begin
                        if (scost_v < best_c_l) begin
                            best_c_l <= scost_v;
                            best_d_l <= d_idx;
                        end
                        xr_i = x_idx - d_idx;
                        if (scost_v < min_cost_r[xr_i]) begin
                            min_cost_r[xr_i] <= scost_v;
                            best_d_r[xr_i]   <= d_idx;
                        end
                    end

                    if (d_idx == MAX_DISP_H) begin
                        d_idx   <= 7'd0;
                        sec_c_l <= 11'd2047;
                        st      <= S_SGM_BWD_E;
                    end else begin
                        d_idx <= d_idx + 7'd1;
                    end
                end

                // ---- 第 2 遍短扫 scost_row_tmp (112 拍) 求次优代价与比值唯一性 ----
                S_SGM_BWD_E: begin
                    if (d_idx <= x_idx && (d_idx > best_d_l + 7'd1 || best_d_l > d_idx + 7'd1)) begin
                        if (scost_row_tmp[d_idx] < sec_c_l)
                            sec_c_l <= scost_row_tmp[d_idx];
                    end

                    if (d_idx == MAX_DISP_H) begin
                        uniq_thr = (best_c_l >> UNIQ_SHIFT);
                        if (uniq_thr < 11'd5) uniq_thr = 11'd5;
                        if (sec_c_l > best_c_l + uniq_thr)
                            d_l_row[x_idx] <= (best_d_l == 7'd0) ? 7'd1 : best_d_l;
                        else
                            d_l_row[x_idx] <= 7'd0;

                        min_hr_prev <= min_hr_next;
                        min_hr_next <= 8'd255;
                        lhr_ping    <= ~lhr_ping;
                        best_c_l    <= 11'd2047;
                        sec_c_l     <= 11'd2047;
                        best_d_l    <= 7'd0;
                        d_idx       <= 7'd0;

                        if (x_idx == 8'd0) begin
                            x_idx <= 8'd0;
                            st    <= S_LRC_CHK;
                        end else begin
                            x_idx    <= x_idx - 8'd1;
                            row_addr <= row_addr - D_CNT;
                            st       <= S_SGM_BWD;
                        end
                    end else begin
                        d_idx <= d_idx + 7'd1;
                    end
                end

                // ---- 行尾 W_H 拍真 LRC 左右一致性校验（零补洞） ----
                S_LRC_CHK: begin
                    prev_yl_row[x_idx] <= cur_yl_row[x_idx];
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
                        st    <= S_MED_STEP;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 1 像素/拍 非补洞 3x3 掩膜中值 + 5/9 同值门控 ----
                S_MED_STEP: begin
                    g0 = wrap3({1'b0, ymod3} + 3'd1);
                    g1 = wrap3({1'b0, ymod3} + 3'd2);
                    g2 = ymod3;
                    med_c = rd_dl(g1, x_idx);
                    if (med_c == 7'd0 || cur_y < 10'd2 || x_idx == 8'd0 || x_idx == W_H - 1) begin
                        out_row[x_idx] <= 7'd0;
                        invalid_cnt    <= invalid_cnt + 20'd1;
                    end else begin
                        mcnt = 4'd0;
                        for (dy = 0; dy < 3; dy = dy + 1) begin
                            for (dx = -1; dx <= 1; dx = dx + 1) begin
                                case (dy)
                                    0: med_n = rd_dl(g0, x_idx + dx);
                                    1: med_n = rd_dl(g1, x_idx + dx);
                                    default: med_n = rd_dl(g2, x_idx + dx);
                                endcase
                                if (med_n != 7'd0 &&
                                    ((med_n >= med_c ? med_n - med_c : med_c - med_n) <= AGREE_DIFF)) begin
                                    mvals[mcnt] = med_n;
                                    mcnt = mcnt + 4'd1;
                                end
                            end
                        end
                        if (mcnt >= MIN_AGREE) begin
                            for (k = 0; k < 9; k = k + 1) begin
                                if (k < mcnt) begin
                                    for (dx = k + 1; dx < 9; dx = dx + 1) begin
                                        if (dx < mcnt && mvals[dx] < mvals[k]) begin
                                            mtmp      = mvals[k];
                                            mvals[k]  = mvals[dx];
                                            mvals[dx] = mtmp;
                                        end
                                    end
                                end
                            end
                            out_row[x_idx] <= mvals[mcnt >> 1];
                            hist_bin[mvals[mcnt >> 1][6:2]] <= hist_bin[mvals[mcnt >> 1][6:2]] + 16'd1;
                            hist_tot <= hist_tot + 16'd1;
                        end else begin
                            out_row[x_idx] <= 7'd0;
                            invalid_cnt    <= invalid_cnt + 20'd1;
                        end
                    end

                    if (x_idx == W_H - 1) begin
                        w_beat <= 5'd0;
                        sub_i  <= 4'd0;
                        out_y  <= (cur_y >= 10'd1) ? (cur_y - 10'd1) : 10'd0;
                        st     <= S_WR_PACK;
                    end else begin
                        x_idx <= x_idx + 8'd1;
                    end
                end

                // ---- 1 像素/拍 打包 RGB565 (zero divider LUT bloat) ----
                S_WR_PACK: begin
                    pix_r = disp_to_rgb565(out_row[{w_beat, sub_i[2:0]}], str_lo, str_hi, str_inv_q8, cmap_sel);
                    wpack[sub_i[2:0]*32 +: 16]    <= pix_r;
                    wpack[sub_i[2:0]*32+16 +: 16] <= pix_r;
                    if (sub_i == 4'd7) begin
                        sub_i <= 4'd0;
                        st    <= S_WR_REQ;
                    end else begin
                        sub_i <= sub_i + 4'd1;
                    end
                end

                S_WR_REQ: begin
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
                        st     <= S_WR_PACK;
                    end
                end

                // ---- 帧尾 32 拍更新 P3..P97 拉伸区间 + 8-bit 定点倒数 (零除法器) ----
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
                        // 简单 16 级移位倒数估算 (255 / span)
                        if (next_span <= 7'd8)       str_inv_q8 <= 9'd255;
                        else if (next_span <= 7'd12) str_inv_q8 <= 9'd170;
                        else if (next_span <= 7'd16) str_inv_q8 <= 9'd128;
                        else if (next_span <= 7'd24) str_inv_q8 <= 9'd85;
                        else if (next_span <= 7'd32) str_inv_q8 <= 9'd64;
                        else if (next_span <= 7'd48) str_inv_q8 <= 9'd42;
                        else if (next_span <= 7'd64) str_inv_q8 <= 9'd32;
                        else                         str_inv_q8 <= 9'd20;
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
