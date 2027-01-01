// =============================================================================
// sgm_4path_100k_p8.v — PG2L100H (100Pro+) 适配版: P 路视差折叠并行 4 路径 SGM
//
// 相对仓库原版 sgm_4path_opt.v (PG2L200H 全展开) 的两项核心改造:
//   1) 视差维折叠: 每拍仅算 P 路 (默认 P=8, DMAX=64 -> 8 拍/像素)
//      - 在 100MHz 下 640x480 理论帧率 = 100M / (640*480*8) ≈ 40.7 FPS (稳达 30 FPS!)
//      - 并行 SGM 更新单元从 4*64=256 个降至 4*8=32 个 (面积直降约 87.5%)
//   2) 修复原版第 94 行无饱和截断风险: upd > 63 时钳位至 6'd63, 防止改大 P2 时静默绕回
//
// 对外握手: in_ready=1 时接收一个新像素 (ad_census 输出端), 随后占用 GROUPS 拍完成计算并吐出 out_valid
// =============================================================================
module sgm_4path_100k_p8 #(
    parameter IMG_W   = 640,
    parameter IMG_H   = 480,
    parameter DMAX    = 64,
    parameter P       = 8,      // 并行视差通道数 (必须整除 DMAX)
    parameter P1      = 4,
    parameter P2_BASE = 24,
    parameter P2_MIN  = 6
)(
    input  wire                   clk,
    input  wire                   rst_n,

    output wire                   in_ready,
    input  wire                   in_valid,
    input  wire                   in_sof,
    input  wire                   in_eol,
    input  wire [7:0]             in_luma,
    input  wire [DMAX*5-1:0]      in_cost_vec,

    output reg                    out_valid,
    output reg                    out_sof,
    output reg                    out_eol,
    output reg  [7:0]             out_luma,
    output reg  [DMAX*8-1:0]      out_s_vec
);
    localparam PW     = 6;
    localparam GROUPS = DMAX / P;

    reg busy;
    reg [3:0] grp_idx;
    assign in_ready = !busy;

    // 当前像素寄存
    reg [11:0] cur_x, cur_y;
    reg [11:0] px_x, px_y;
    reg        px_sof, px_eol;
    reg [7:0]  px_luma;
    reg [DMAX*5-1:0] px_cost;

    // 上一行 6-bit 路径缓存 (100K 友好: DMAX=64, 640px 仅需约 737 Kbit)
    (* syn_ramstyle = "block_ram" *) reg [7:0]         prev_row_luma [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [DMAX*PW-1:0] ul_row        [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [DMAX*PW-1:0] u_row         [0:IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [DMAX*PW-1:0] ur_row        [0:IMG_W-1];

    // 前驱状态寄存器
    reg [7:0]         prev_pix_luma;
    reg [7:0]         ul_luma_hold;
    reg [DMAX*PW-1:0] l_prev_vec;
    reg [DMAX*PW-1:0] ul_prev_hold;

    // 单像素锁存的前驱向量与惩罚项
    reg [DMAX*PW-1:0] pvec_l, pvec_ul, pvec_u, pvec_ur;
    reg [PW-1:0]      min_l, min_ul, min_u, min_ur;
    reg [5:0]         p2_l_r, p2_ul_r, p2_u_r, p2_ur_r;
    reg [7:0]         u_luma_lat, ul_luma_lat;
    reg [DMAX*PW-1:0] ul_row_lat;

    // 正在逐组写入的新路径向量
    reg [DMAX*PW-1:0] nxt_l, nxt_ul, nxt_u, nxt_ur;
    reg [DMAX*8-1:0]  nxt_s;

    // 平衡归约树求最小值 (支持任意 DMAX <= 128)
    function [PW-1:0] min_vec_tree;
        input [DMAX*PW-1:0] vec;
        reg [PW-1:0] lvl [0:127];
        integer i, stride;
        begin
            for (i = 0; i < 128; i = i + 1)
                lvl[i] = (i < DMAX) ? vec[i*PW +: PW] : {PW{1'b1}};
            for (stride = 64; stride >= 1; stride = stride >> 1)
                for (i = 0; i < stride; i = i + 1)
                    if (lvl[i + stride] < lvl[i])
                        lvl[i] = lvl[i + stride];
            min_vec_tree = lvl[0];
        end
    endfunction

    function [5:0] calc_p2_6b;
        input [7:0] c_i;
        input [7:0] p_i;
        reg [7:0] grad;
        reg [6:0] grad_half;
        reg [6:0] diff;
        begin
            grad      = (c_i >= p_i) ? (c_i - p_i) : (p_i - c_i);
            grad_half = grad[7:1];
            if (grad_half >= P2_BASE[6:0])
                calc_p2_6b = P2_MIN[5:0];
            else begin
                diff = P2_BASE[6:0] - grad_half;
                calc_p2_6b = (diff < P2_MIN[6:0]) ? P2_MIN[5:0] : diff[5:0];
            end
        end
    endfunction

    // 单视差单路径更新 + 6-bit 安全饱和钳位 (修复原版静默溢出风险)
    function [PW-1:0] sgm_lane_sat6;
        input [4:0]         cv5;
        input [DMAX*PW-1:0] prev_v;
        input [PW-1:0]      p_min;
        input [5:0]         p2_eff;
        input integer       d_idx;
        input               is_border;
        reg [7:0] cand0, cand1, cand2, cand3, best, upd;
        begin
            if (is_border) begin
                sgm_lane_sat6 = {1'b0, cv5};
            end else begin
                cand0 = {2'b00, prev_v[d_idx*PW +: PW]};
                cand1 = (d_idx > 0)        ? ({2'b00, prev_v[(d_idx-1)*PW +: PW]} + P1[7:0]) : 8'd255;
                cand2 = (d_idx < DMAX - 1) ? ({2'b00, prev_v[(d_idx+1)*PW +: PW]} + P1[7:0]) : 8'd255;
                cand3 = {2'b00, p_min} + {2'b00, p2_eff};
                best  = (cand0 < cand1) ? cand0 : cand1;
                if (cand2 < best) best = cand2;
                if (cand3 < best) best = cand3;
                upd = {3'b000, cv5} + best - {2'b00, p_min};
                sgm_lane_sat6 = (upd > 8'd63) ? 6'd63 : upd[5:0];
            end
        end
    endfunction

    wire [11:0] x_eff = (in_valid && in_sof) ? 12'd0 : cur_x;
    wire [11:0] y_eff = (in_valid && in_sof) ? 12'd0 : cur_y;

    integer k, d_cur;
    reg [PW-1:0] ln_l, ln_ul, ln_u, ln_ur;
    reg [7:0]    s_sum;
    reg [DMAX*PW-1:0] ul_r_tmp, u_r_tmp, ur_r_tmp;
    reg [7:0] ul_l_tmp, u_l_tmp, ur_l_tmp;

    always @(posedge clk) begin
        if (!rst_n) begin
            busy <= 1'b0;
            grp_idx <= 4'd0;
            cur_x <= 12'd0; cur_y <= 12'd0;
            px_x <= 12'd0; px_y <= 12'd0;
            px_sof <= 1'b0; px_eol <= 1'b0; px_luma <= 8'd0;
            px_cost <= {DMAX*5{1'b0}};
            prev_pix_luma <= 8'd0; ul_luma_hold <= 8'd0;
            l_prev_vec <= {DMAX*PW{1'b0}};
            ul_prev_hold <= {DMAX*PW{1'b0}};
            out_valid <= 1'b0; out_sof <= 1'b0; out_eol <= 1'b0;
            out_luma <= 8'd0; out_s_vec <= {DMAX*8{1'b0}};
        end else begin
            out_valid <= 1'b0;
            out_sof   <= 1'b0;
            out_eol   <= 1'b0;

            if (!busy) begin
                if (in_valid) begin
                    // 锁存输入像素 + 读取上一行前驱 (每像素仅读 1 次 BRAM)
                    busy    <= 1'b1;
                    grp_idx <= 4'd0;
                    px_x    <= x_eff;
                    px_y    <= y_eff;
                    px_sof  <= in_sof;
                    px_eol  <= in_eol;
                    px_luma <= in_luma;
                    px_cost <= in_cost_vec;

                    ul_r_tmp = (x_eff > 0)         ? ul_prev_hold : {DMAX*PW{1'b0}};
                    u_r_tmp  = u_row[x_eff];
                    ur_r_tmp = (x_eff < IMG_W - 1) ? ur_row[x_eff + 1] : {DMAX*PW{1'b0}};
                    ul_l_tmp = (x_eff > 0)         ? ul_luma_hold : 8'd0;
                    u_l_tmp  = prev_row_luma[x_eff];
                    ur_l_tmp = (x_eff < IMG_W - 1) ? prev_row_luma[x_eff + 1] : 8'd0;

                    pvec_l  <= l_prev_vec;
                    pvec_ul <= ul_r_tmp;
                    pvec_u  <= u_r_tmp;
                    pvec_ur <= ur_r_tmp;

                    min_l   <= min_vec_tree(l_prev_vec);
                    min_ul  <= min_vec_tree(ul_r_tmp);
                    min_u   <= min_vec_tree(u_r_tmp);
                    min_ur  <= min_vec_tree(ur_r_tmp);

                    p2_l_r  <= calc_p2_6b(in_luma, prev_pix_luma);
                    p2_ul_r <= calc_p2_6b(in_luma, ul_l_tmp);
                    p2_u_r  <= calc_p2_6b(in_luma, u_l_tmp);
                    p2_ur_r <= calc_p2_6b(in_luma, ur_l_tmp);

                    u_luma_lat  <= u_l_tmp;
                    ul_row_lat  <= ul_row[x_eff];

                    if (x_eff == IMG_W - 1) begin
                        cur_x <= 12'd0;
                        cur_y <= (y_eff == IMG_H - 1) ? 12'd0 : (y_eff + 12'd1);
                    end else begin
                        cur_x <= x_eff + 12'd1;
                        cur_y <= y_eff;
                    end
                end
            end else begin
                // 仅并行算 P=8 路视差 (比全展开版省掉 ~87.5% SGM 逻辑)
                for (k = 0; k < P; k = k + 1) begin
                    d_cur = grp_idx * P + k;
                    ln_l  = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_l,  min_l,  p2_l_r,  d_cur, (px_x == 12'd0));
                    ln_ul = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_ul, min_ul, p2_ul_r, d_cur, (px_y == 12'd0 || px_x == 12'd0));
                    ln_u  = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_u,  min_u,  p2_u_r,  d_cur, (px_y == 12'd0));
                    ln_ur = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_ur, min_ur, p2_ur_r, d_cur, (px_y == 12'd0 || px_x == IMG_W - 1));

                    nxt_l[d_cur*PW +: PW]  <= ln_l;
                    nxt_ul[d_cur*PW +: PW] <= ln_ul;
                    nxt_u[d_cur*PW +: PW]  <= ln_u;
                    nxt_ur[d_cur*PW +: PW] <= ln_ur;

                    s_sum = ({2'd0, ln_l} + {2'd0, ln_ul}) + ({2'd0, ln_u} + {2'd0, ln_ur});
                    nxt_s[d_cur*8 +: 8] <= s_sum;
                end

                if (grp_idx == GROUPS - 1) begin
                    busy <= 1'b0;
                    // 提交完整像素结果 (使用阻塞变量合成最终一拍 lane)
                    ul_luma_hold         <= u_luma_lat;
                    ul_prev_hold         <= ul_row_lat;
                    prev_pix_luma        <= px_luma;
                    prev_row_luma[px_x]  <= px_luma;

                    l_prev_vec           <= nxt_l;
                    ul_row[px_x]         <= nxt_ul;
                    u_row[px_x]          <= nxt_u;
                    ur_row[px_x]         <= nxt_ur;
                    out_s_vec            <= nxt_s;

                    // 覆盖最后一组 P 路的最新值
                    for (k = 0; k < P; k = k + 1) begin
                        d_cur = grp_idx * P + k;
                        ln_l  = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_l,  min_l,  p2_l_r,  d_cur, (px_x == 12'd0));
                        ln_ul = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_ul, min_ul, p2_ul_r, d_cur, (px_y == 12'd0 || px_x == 12'd0));
                        ln_u  = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_u,  min_u,  p2_u_r,  d_cur, (px_y == 12'd0));
                        ln_ur = sgm_lane_sat6(px_cost[d_cur*5 +: 5], pvec_ur, min_ur, p2_ur_r, d_cur, (px_y == 12'd0 || px_x == IMG_W - 1));
                        l_prev_vec[d_cur*PW +: PW] <= ln_l;
                        ul_row[px_x][d_cur*PW +: PW] <= ln_ul;
                        u_row[px_x][d_cur*PW +: PW]  <= ln_u;
                        ur_row[px_x][d_cur*PW +: PW] <= ln_ur;
                        s_sum = ({2'd0, ln_l} + {2'd0, ln_ul}) + ({2'd0, ln_u} + {2'd0, ln_ur});
                        out_s_vec[d_cur*8 +: 8] <= s_sum;
                    end

                    out_valid <= 1'b1;
                    out_sof   <= px_sof;
                    out_eol   <= px_eol;
                    out_luma  <= px_luma;
                end else begin
                    grp_idx <= grp_idx + 4'd1;
                end
            end
        end
    end
endmodule
