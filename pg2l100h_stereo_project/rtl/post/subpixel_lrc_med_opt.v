// =============================================================================
// subpixel_lrc_med_opt.v — 成员 B: PG2L200H 冲冠版后处理全链路
//   1) 平衡二叉树 WTA + 非邻域次小独特性置信度检查 (second_non_adj - best >= UNIQ_MARGIN)
//   2) 无硬件除法器 1/16 抛物线亚像素插值 (U7.4)
//   3) 零额外 SGM 开销 8-bit 流式反向 LRC 左右一致性检查 (16'hFFFF 无效标记)
//   4) 5 级流水 25 元素奇偶排序 5x5 抗噪中值滤波 + 像素精确同步透传 out_luma 供 Guided 填洞
// =============================================================================
module subpixel_lrc_med_opt #(
    parameter IMG_W       = 640,
    parameter IMG_H       = 480,
    parameter DMAX        = 128,
    parameter LRC_THRESH  = 1,
    parameter UNIQ_MARGIN = 2
)(
    input  wire                   clk,
    input  wire                   rst_n,

    input  wire                   in_valid,
    input  wire                   in_sof,
    input  wire                   in_eol,
    input  wire [7:0]             in_luma,
    input  wire [DMAX*8-1:0]      in_s_vec,

    output reg                    out_valid,
    output reg                    out_sof,
    output reg                    out_eol,
    output reg  [7:0]             out_luma,
    output reg  [15:0]            out_raw_q4,
    output reg  [15:0]            out_disp_q4,
    output reg  [19:0]            out_invalid_cnt
);
    localparam [15:0] INVALID_Q4 = 16'hFFFF;

    reg [11:0] in_x, in_y;
    wire [11:0] cur_x = (in_valid && in_sof) ? 12'd0 : in_x;
    wire [11:0] cur_y = (in_valid && in_sof) ? 12'd0 : in_y;

    always @(posedge clk) begin
        if (!rst_n) begin
            in_x <= 12'd0; in_y <= 12'd0;
        end else if (in_valid) begin
            if (cur_x == IMG_W - 1) begin
                in_x <= 12'd0;
                in_y <= (cur_y == IMG_H - 1) ? 12'd0 : (cur_y + 12'd1);
            end else begin
                in_x <= cur_x + 12'd1;
                in_y <= cur_y;
            end
        end
    end

    // ---- 平衡二叉树 WTA 求 best_c, best_d (深度 log2(DMAX)) ----
    function [15:0] wta_min_tree;
        input [DMAX*8-1:0] vec;
        reg [7:0] c_lvl [0:127];
        reg [7:0] d_lvl [0:127];
        integer i, stride;
        begin
            for (i = 0; i < 128; i = i + 1) begin
                if (i < DMAX) begin
                    c_lvl[i] = vec[i*8 +: 8];
                    d_lvl[i] = i[7:0];
                end else begin
                    c_lvl[i] = 8'd255;
                    d_lvl[i] = 8'd255;
                end
            end
            for (stride = 64; stride >= 1; stride = stride >> 1) begin
                for (i = 0; i < stride; i = i + 1) begin
                    if (c_lvl[i + stride] < c_lvl[i]) begin
                        c_lvl[i] = c_lvl[i + stride];
                        d_lvl[i] = d_lvl[i + stride];
                    end
                end
            end
            wta_min_tree = {c_lvl[0], d_lvl[0]};
        end
    endfunction

    // 非邻域次小值平衡树 (屏蔽 [best_d-1, best_d, best_d+1])
    function [7:0] second_non_adj_min;
        input [DMAX*8-1:0] vec;
        input [7:0]        bd;
        reg [7:0] c_lvl [0:127];
        integer i, stride;
        begin
            for (i = 0; i < 128; i = i + 1) begin
                if (i < DMAX && !((i + 1 >= bd) && (i <= bd + 1)))
                    c_lvl[i] = vec[i*8 +: 8];
                else
                    c_lvl[i] = 8'd255;
            end
            for (stride = 64; stride >= 1; stride = stride >> 1) begin
                for (i = 0; i < stride; i = i + 1) begin
                    if (c_lvl[i + stride] < c_lvl[i])
                        c_lvl[i] = c_lvl[i + stride];
                end
            end
            second_non_adj_min = c_lvl[0];
        end
    endfunction

    wire [15:0] wta_res    = wta_min_tree(in_s_vec);
    wire [7:0]  wta_min_c  = wta_res[15:8];
    wire [7:0]  wta_best_d = wta_res[7:0];
    wire [7:0]  wta_sec_c  = second_non_adj_min(in_s_vec, wta_best_d);
    wire        wta_uniq_ok = (UNIQ_MARGIN == 0) ? 1'b1 :
                              ((wta_sec_c >= wta_min_c) && ((wta_sec_c - wta_min_c) >= UNIQ_MARGIN[7:0]));

    // ---- 无硬件除法器 1/16 抛物线亚像素 (8-bit S_total -> 精确移位比较) ----
    reg [7:0]         cm_w, c0_w, cp_w;
    reg signed [9:0]  num_s;
    reg [9:0]         abs_num_w, den_w;
    reg [13:0]        lhs_w;
    reg [3:0]         mag_w;
    reg signed [15:0] disp_q4_calc;

    always @(*) begin
        cm_w = (wta_best_d > 0)        ? in_s_vec[(wta_best_d - 1)*8 +: 8] : 8'd0;
        c0_w = in_s_vec[wta_best_d*8 +: 8];
        cp_w = (wta_best_d < DMAX - 1) ? in_s_vec[(wta_best_d + 1)*8 +: 8] : 8'd0;
        if (wta_best_d > 0 && wta_best_d < DMAX - 1) begin
            num_s     = $signed({2'b00, cm_w}) - $signed({2'b00, cp_w});
            abs_num_w = (num_s < 0) ? (-num_s) : num_s;
            den_w     = ({2'b00, cm_w} + {2'b00, cp_w} - ({1'b0, c0_w, 1'b0})) << 1;
            if (den_w == 10'd0) begin
                mag_w = 4'd0;
            end else begin
                lhs_w = {abs_num_w, 4'd0} + {5'd0, den_w[9:1]};
                if      (lhs_w >= ({1'b0, den_w, 3'b000}))                                        mag_w = 4'd8;
                else if (lhs_w >= ({2'b00, den_w, 2'b00} + {3'b0, den_w, 1'b0} + {4'b0, den_w})) mag_w = 4'd7;
                else if (lhs_w >= ({2'b00, den_w, 2'b00} + {3'b0, den_w, 1'b0}))                 mag_w = 4'd6;
                else if (lhs_w >= ({2'b00, den_w, 2'b00} + {4'b0, den_w}))                       mag_w = 4'd5;
                else if (lhs_w >= ({2'b00, den_w, 2'b00}))                                       mag_w = 4'd4;
                else if (lhs_w >= ({3'b0, den_w, 1'b0} + {4'b0, den_w}))                         mag_w = 4'd3;
                else if (lhs_w >= ({3'b0, den_w, 1'b0}))                                         mag_w = 4'd2;
                else if (lhs_w >= {4'b0, den_w})                                                 mag_w = 4'd1;
                else                                                                             mag_w = 4'd0;
            end
            if (num_s >= 0)
                disp_q4_calc = $signed({4'd0, wta_best_d, 4'd0}) + $signed({12'd0, mag_w});
            else
                disp_q4_calc = $signed({4'd0, wta_best_d, 4'd0}) - $signed({12'd0, mag_w});
            if (disp_q4_calc < 0)
                disp_q4_calc = 16'sd0;
            else if (disp_q4_calc > ((DMAX << 4) - 1))
                disp_q4_calc = ((DMAX << 4) - 1);
        end else begin
            disp_q4_calc = $signed({4'd0, wta_best_d, 4'd0});
        end
    end

    // ---- Stage 2: 8-bit 零开销反向对角线 LRC + 同步亮度缓冲 ----
    reg [7:0]  diag_cost [0:DMAX-1];
    reg [7:0]  diag_d    [0:DMAX-1];
    reg [11:0] diag_xr   [0:DMAX-1];
    reg [11:0] diag_yr   [0:DMAX-1];
    reg        diag_v    [0:DMAX-1];
    reg        r_row_bank [0:DMAX-1];

    reg        wr_bank;
    // 1D 扁平化双银行 BRAM (0..IMG_W-1 为 bank 0, IMG_W..2*IMG_W-1 为 bank 1), 确保 PDS ADS 100% 映射 36K BRAM
    (* syn_ramstyle = "block_ram" *) reg [7:0]  l_disp_buf [0:2*IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [15:0] l_q4_buf   [0:2*IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  l_luma_buf [0:2*IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg        l_uniq_buf [0:2*IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  r_disp_buf [0:2*IMG_W-1];

    wire [12:0] l_wr_addr = wr_bank ? ({1'b0, cur_x} + IMG_W[12:0]) : {1'b0, cur_x};
    wire [12:0] r_wr_addr = r_row_bank[DMAX - 1] ? ({1'b0, diag_xr[DMAX - 1]} + IMG_W[12:0]) : {1'b0, diag_xr[DMAX - 1]};

    reg [15:0] lrc_drain;
    wire diag_step = in_valid || (lrc_drain != 16'd0);

    integer k_i;
    reg [7:0] cand_c;
    reg       same_row_w;

    always @(posedge clk) begin
        if (!rst_n) begin
            wr_bank   <= 1'b0;
            lrc_drain <= 16'd0;
            for (k_i = 0; k_i < DMAX; k_i = k_i + 1) begin
                diag_cost[k_i]  <= 8'd255;
                diag_d[k_i]     <= 8'd0;
                diag_xr[k_i]    <= 12'd0;
                diag_yr[k_i]    <= 12'd0;
                diag_v[k_i]     <= 1'b0;
                r_row_bank[k_i] <= 1'b0;
            end
        end else begin
            if (in_valid) begin
                l_disp_buf[l_wr_addr] <= wta_best_d;
                l_q4_buf[l_wr_addr]   <= disp_q4_calc[15:0];
                l_luma_buf[l_wr_addr] <= in_luma;
                l_uniq_buf[l_wr_addr] <= wta_uniq_ok;
                if (cur_x == IMG_W - 1) begin
                    wr_bank <= ~wr_bank;
                    if (cur_y == IMG_H - 1)
                        lrc_drain <= DMAX[15:0] + IMG_W[15:0] + 16'd8;
                end else if (in_sof) begin
                    lrc_drain <= 16'd0;
                end
            end else if (lrc_drain != 16'd0) begin
                lrc_drain <= lrc_drain - 16'd1;
            end

            if (diag_step) begin
                diag_v[0]     <= in_valid;
                diag_xr[0]    <= cur_x;
                diag_yr[0]    <= cur_y;
                r_row_bank[0] <= wr_bank;
                diag_cost[0]  <= in_valid ? in_s_vec[7:0] : 8'd255;
                diag_d[0]     <= 8'd0;

                for (k_i = 1; k_i < DMAX; k_i = k_i + 1) begin
                    diag_v[k_i]     <= diag_v[k_i - 1];
                    diag_xr[k_i]    <= diag_xr[k_i - 1];
                    diag_yr[k_i]    <= diag_yr[k_i - 1];
                    r_row_bank[k_i] <= r_row_bank[k_i - 1];
                    same_row_w = in_valid && diag_v[k_i - 1] && (cur_y == diag_yr[k_i - 1]) && (cur_x >= diag_xr[k_i - 1]);
                    cand_c     = in_s_vec[k_i*8 +: 8];
                    if (same_row_w && (cand_c < diag_cost[k_i - 1])) begin
                        diag_cost[k_i] <= cand_c;
                        diag_d[k_i]    <= k_i[7:0];
                    end else begin
                        diag_cost[k_i] <= diag_cost[k_i - 1];
                        diag_d[k_i]    <= diag_d[k_i - 1];
                    end
                end

                if (diag_v[DMAX - 1])
                    r_disp_buf[r_wr_addr] <= diag_d[DMAX - 1];
            end
        end
    end

    // LRC 行完成队列
    reg        lrc_rd_act, lrc_rd_bank;
    reg [11:0] lrc_rd_x, lrc_rd_y;
    reg [1:0]  done_fifo_cnt, dq_wp, dq_rp;
    reg        done_bank_q [0:3];
    reg [11:0] done_y_q    [0:3];
    wire row_done_pulse = diag_step && diag_v[DMAX - 1] && (diag_xr[DMAX - 1] == IMG_W - 1);

    always @(posedge clk) begin
        if (!rst_n) begin
            done_fifo_cnt <= 2'd0; dq_wp <= 2'd0; dq_rp <= 2'd0;
            lrc_rd_act <= 1'b0; lrc_rd_bank <= 1'b0; lrc_rd_x <= 12'd0; lrc_rd_y <= 12'd0;
        end else begin
            if (row_done_pulse) begin
                done_bank_q[dq_wp] <= r_row_bank[DMAX - 1];
                done_y_q[dq_wp]    <= diag_yr[DMAX - 1];
                dq_wp              <= dq_wp + 2'd1;
            end
            if (!lrc_rd_act) begin
                if (done_fifo_cnt != 2'd0 || row_done_pulse) begin
                    lrc_rd_act <= 1'b1;
                    lrc_rd_x   <= 12'd0;
                    if (done_fifo_cnt != 2'd0) begin
                        lrc_rd_bank <= done_bank_q[dq_rp];
                        lrc_rd_y    <= done_y_q[dq_rp];
                        dq_rp       <= dq_rp + 2'd1;
                    end else begin
                        lrc_rd_bank <= r_row_bank[DMAX - 1];
                        lrc_rd_y    <= diag_yr[DMAX - 1];
                        dq_rp       <= dq_rp + 2'd1;
                    end
                end
            end else begin
                if (lrc_rd_x == IMG_W - 1) begin
                    if ((done_fifo_cnt + (row_done_pulse ? 2'd1 : 2'd0)) > 2'd0) begin
                        lrc_rd_x <= 12'd0;
                        if (done_fifo_cnt != 2'd0) begin
                            lrc_rd_bank <= done_bank_q[dq_rp];
                            lrc_rd_y    <= done_y_q[dq_rp];
                            dq_rp       <= dq_rp + 2'd1;
                        end else begin
                            lrc_rd_bank <= r_row_bank[DMAX - 1];
                            lrc_rd_y    <= diag_yr[DMAX - 1];
                            dq_rp       <= dq_rp + 2'd1;
                        end
                    end else begin
                        lrc_rd_act <= 1'b0;
                        lrc_rd_x   <= 12'd0;
                    end
                end else begin
                    lrc_rd_x <= lrc_rd_x + 12'd1;
                end
            end

            case ({row_done_pulse, (!lrc_rd_act && (done_fifo_cnt != 2'd0 || row_done_pulse)) ||
                                   (lrc_rd_act && lrc_rd_x == IMG_W - 1 && (done_fifo_cnt != 2'd0 || row_done_pulse))})
                2'b10: done_fifo_cnt <= done_fifo_cnt + 2'd1;
                2'b01: done_fifo_cnt <= done_fifo_cnt - 2'd1;
                default: ;
            endcase
        end
    end

    reg        raw_v_r;
    reg [11:0] raw_x_r, raw_y_r;
    reg [15:0] raw_q4_r;
    reg [7:0]  raw_luma_r;

    wire [12:0] l_rd_addr = lrc_rd_bank ? ({1'b0, lrc_rd_x} + IMG_W[12:0]) : {1'b0, lrc_rd_x};
    wire [7:0]  dl_cur    = l_disp_buf[l_rd_addr];
    wire [15:0] dq4_cur   = l_q4_buf[l_rd_addr];
    wire [7:0]  lum_cur   = l_luma_buf[l_rd_addr];
    wire        uniq_cur  = l_uniq_buf[l_rd_addr];
    wire [11:0] xr_lrc    = (lrc_rd_x >= {4'd0, dl_cur}) ? (lrc_rd_x - {4'd0, dl_cur}) : 12'd0;
    wire [12:0] r_rd_addr = lrc_rd_bank ? ({1'b0, xr_lrc} + IMG_W[12:0]) : {1'b0, xr_lrc};
    wire [7:0]  dr_cur    = r_disp_buf[r_rd_addr];
    wire [7:0]  lrc_diff = (dl_cur >= dr_cur) ? (dl_cur - dr_cur) : (dr_cur - dl_cur);
    wire        lrc_ok   = (lrc_rd_x >= {4'd0, dl_cur}) && (dl_cur > 8'd0) && uniq_cur && (lrc_diff <= LRC_THRESH[7:0]);

    always @(posedge clk) begin
        if (!rst_n) begin
            raw_v_r <= 1'b0; raw_x_r <= 12'd0; raw_y_r <= 12'd0;
            raw_q4_r <= INVALID_Q4; raw_luma_r <= 8'd0;
        end else begin
            raw_v_r    <= lrc_rd_act;
            raw_x_r    <= lrc_rd_x;
            raw_y_r    <= lrc_rd_y;
            raw_q4_r   <= lrc_ok ? dq4_cur : INVALID_Q4;
            raw_luma_r <= lum_cur;
        end
    end

    // ---- Stage 3: 5x5 抗噪中值滤波 + 2W+2 亮度同步延迟链 ----
    localparam MED_LAG = 2 * IMG_W + 2;
    reg [15:0] med_drain;
    wire med_step = raw_v_r || (med_drain != 16'd0);
    reg [31:0] med_cnt;
    reg [11:0] med_wr_x;
    reg [11:0] med_ox, med_oy;

    always @(posedge clk) begin
        if (!rst_n) begin
            med_drain <= 16'd0; med_cnt <= 32'd0; med_wr_x <= 12'd0;
            med_ox <= 12'd0; med_oy <= 12'd0;
        end else if (raw_v_r && (raw_x_r == 12'd0) && (raw_y_r == 12'd0)) begin
            med_cnt   <= 32'd1;
            med_wr_x  <= (IMG_W > 1) ? 12'd1 : 12'd0;
            med_drain <= 16'd0;
            med_ox    <= 12'd0;
            med_oy    <= 12'd0;
        end else if (med_step) begin
            med_cnt  <= med_cnt + 32'd1;
            med_wr_x <= (med_wr_x == IMG_W - 1) ? 12'd0 : (med_wr_x + 12'd1);
            if (med_cnt >= MED_LAG) begin
                if (med_ox == IMG_W - 1) begin
                    med_ox <= 12'd0;
                    med_oy <= med_oy + 12'd1;
                end else begin
                    med_ox <= med_ox + 12'd1;
                end
            end
            if (raw_v_r && (raw_x_r == IMG_W - 1) && (raw_y_r == IMG_H - 1))
                med_drain <= MED_LAG[15:0];
            else if (!raw_v_r && (med_drain != 16'd0))
                med_drain <= med_drain - 16'd1;
        end
    end

    wire        med_sof_rst = raw_v_r && (raw_x_r == 12'd0) && (raw_y_r == 12'd0);
    wire [31:0] mstep_cur   = med_sof_rst ? 32'd0 : med_cnt;
    wire [11:0] mwr_x_eff   = med_sof_rst ? 12'd0 : med_wr_x;
    wire        med_emit_pre = med_step && (mstep_cur >= MED_LAG);
    wire [11:0] med_cx_pre  = med_sof_rst ? 12'd0 : med_ox;
    wire [11:0] med_cy_pre  = med_sof_rst ? 12'd0 : med_oy;

    (* syn_ramstyle = "block_ram" *) reg [15:0] mlb0 [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [15:0] mlb1 [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [15:0] mlb2 [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [15:0] mlb3 [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  llb2 [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [7:0]  llb3 [0:IMG_W-1];

    reg [15:0] mw [0:4][0:4];
    reg [7:0]  lw_mid [0:2]; // 精确匹配 mw[2][2] 的 2W+2 延迟

    reg        mw_v_r;
    reg [11:0] mw_x_r, mw_y_r;
    integer mr_i, mc_i;
    wire [15:0] med_in_mux = raw_v_r ? raw_q4_r   : INVALID_Q4;
    wire [7:0]  lum_in_mux = raw_v_r ? raw_luma_r : 8'd0;

    always @(posedge clk) begin
        if (!rst_n) begin
            mw_v_r <= 1'b0; mw_x_r <= 12'd0; mw_y_r <= 12'd0;
            lw_mid[0] <= 8'd0; lw_mid[1] <= 8'd0; lw_mid[2] <= 8'd0;
            for (mr_i = 0; mr_i < 5; mr_i = mr_i + 1)
                for (mc_i = 0; mc_i < 5; mc_i = mc_i + 1)
                    mw[mr_i][mc_i] <= INVALID_Q4;
        end else if (med_step) begin
            mw_v_r <= med_emit_pre && (med_cy_pre < IMG_H);
            mw_x_r <= med_cx_pre;
            mw_y_r <= med_cy_pre;
            for (mr_i = 0; mr_i < 5; mr_i = mr_i + 1)
                for (mc_i = 0; mc_i < 4; mc_i = mc_i + 1)
                    mw[mr_i][mc_i] <= mw[mr_i][mc_i + 1];
            mw[4][4] <= med_in_mux;
            mw[3][4] <= mlb3[mwr_x_eff];
            mw[2][4] <= mlb2[mwr_x_eff];
            mw[1][4] <= mlb1[mwr_x_eff];
            mw[0][4] <= mlb0[mwr_x_eff];

            mlb0[mwr_x_eff] <= mlb1[mwr_x_eff];
            mlb1[mwr_x_eff] <= mlb2[mwr_x_eff];
            mlb2[mwr_x_eff] <= mlb3[mwr_x_eff];
            mlb3[mwr_x_eff] <= med_in_mux;

            // lw_mid[0] 精确同步 mw[2][2] (2 行 + 2 列滞后)
            lw_mid[0] <= lw_mid[1];
            lw_mid[1] <= lw_mid[2];
            lw_mid[2] <= llb2[mwr_x_eff];
            llb2[mwr_x_eff] <= llb3[mwr_x_eff];
            llb3[mwr_x_eff] <= lum_in_mux;
        end else begin
            mw_v_r <= 1'b0;
        end
    end

    // 5 级流水 25 元素奇偶排序网络
    reg [15:0] st_arr  [0:5][0:24];
    reg [4:0]  st_vcnt [0:5];
    reg        st_v    [0:5];
    reg [11:0] st_x    [0:5];
    reg [11:0] st_y    [0:5];
    reg [15:0] st_raw  [0:5];
    reg [7:0]  st_luma [0:5];

    integer m_dy, m_dx, m_ny, m_nx, m_idx;
    reg [15:0] tmp_arr [0:24];
    reg [4:0]  vc_init;

    always @(*) begin
        m_idx   = 0;
        vc_init = 5'd0;
        for (m_dy = -2; m_dy <= 2; m_dy = m_dy + 1) begin
            for (m_dx = -2; m_dx <= 2; m_dx = m_dx + 1) begin
                m_ny = $signed({1'b0, mw_y_r}) + m_dy;
                m_nx = $signed({1'b0, mw_x_r}) + m_dx;
                if (m_ny >= 0 && m_ny < IMG_H && m_nx >= 0 && m_nx < IMG_W)
                    tmp_arr[m_idx] = mw[m_dy + 2][m_dx + 2];
                else
                    tmp_arr[m_idx] = INVALID_Q4;
                if (tmp_arr[m_idx] != INVALID_Q4)
                    vc_init = vc_init + 5'd1;
                m_idx = m_idx + 1;
            end
        end
    end

    integer st_i, s_idx, s_ph, s_p;
    reg [15:0] work [0:24];
    reg [15:0] sw_tmp;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (st_i = 0; st_i < 6; st_i = st_i + 1) begin
                st_v[st_i] <= 1'b0; st_vcnt[st_i] <= 5'd0;
                st_x[st_i] <= 12'd0; st_y[st_i] <= 12'd0;
                st_raw[st_i] <= INVALID_Q4; st_luma[st_i] <= 8'd0;
                for (s_idx = 0; s_idx < 25; s_idx = s_idx + 1)
                    st_arr[st_i][s_idx] <= INVALID_Q4;
            end
        end else begin
            st_v[0]    <= mw_v_r;
            st_vcnt[0] <= vc_init;
            st_x[0]    <= mw_x_r;
            st_y[0]    <= mw_y_r;
            st_raw[0]  <= mw[2][2];
            st_luma[0] <= lw_mid[0];
            for (s_idx = 0; s_idx < 25; s_idx = s_idx + 1)
                st_arr[0][s_idx] <= tmp_arr[s_idx];

            for (st_i = 1; st_i <= 5; st_i = st_i + 1) begin
                st_v[st_i]    <= st_v[st_i - 1];
                st_vcnt[st_i] <= st_vcnt[st_i - 1];
                st_x[st_i]    <= st_x[st_i - 1];
                st_y[st_i]    <= st_y[st_i - 1];
                st_raw[st_i]  <= st_raw[st_i - 1];
                st_luma[st_i] <= st_luma[st_i - 1];
                for (s_idx = 0; s_idx < 25; s_idx = s_idx + 1)
                    work[s_idx] = st_arr[st_i - 1][s_idx];
                for (s_ph = 0; s_ph < 5; s_ph = s_ph + 1) begin
                    if (((st_i - 1) * 5 + s_ph) & 1) begin
                        for (s_p = 1; s_p < 24; s_p = s_p + 2) begin
                            if (work[s_p] > work[s_p + 1]) begin
                                sw_tmp = work[s_p]; work[s_p] = work[s_p + 1]; work[s_p + 1] = sw_tmp;
                            end
                        end
                    end else begin
                        for (s_p = 0; s_p < 24; s_p = s_p + 2) begin
                            if (work[s_p] > work[s_p + 1]) begin
                                sw_tmp = work[s_p]; work[s_p] = work[s_p + 1]; work[s_p + 1] = sw_tmp;
                            end
                        end
                    end
                end
                for (s_idx = 0; s_idx < 25; s_idx = s_idx + 1)
                    st_arr[st_i][s_idx] <= work[s_idx];
            end
        end
    end

    wire [15:0] final_med = (st_vcnt[5] >= 5'd5) ? st_arr[5][st_vcnt[5] >> 1] : INVALID_Q4;
    wire        final_sof = st_v[5] && (st_x[5] == 12'd0) && (st_y[5] == 12'd0);

    always @(posedge clk) begin
        if (!rst_n) begin
            out_valid <= 1'b0; out_sof <= 1'b0; out_eol <= 1'b0;
            out_luma <= 8'd0; out_raw_q4 <= INVALID_Q4; out_disp_q4 <= INVALID_Q4;
            out_invalid_cnt <= 20'd0;
        end else begin
            out_valid   <= st_v[5];
            out_sof     <= final_sof;
            out_eol     <= st_v[5] && (st_x[5] == IMG_W - 1);
            out_luma    <= st_luma[5];
            out_raw_q4  <= st_raw[5];
            out_disp_q4 <= final_med;
            if (st_v[5]) begin
                if (final_sof)
                    out_invalid_cnt <= (final_med == INVALID_Q4) ? 20'd1 : 20'd0;
                else if (final_med == INVALID_Q4)
                    out_invalid_cnt <= out_invalid_cnt + 20'd1;
            end
        end
    end
endmodule
