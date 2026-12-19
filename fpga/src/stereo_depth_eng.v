// =====================================================================
// stereo_depth_eng —— 近距离 (10-50cm) 2D 3x5 Census (120-bit) 立体匹配 + 伪热力图
//   物理双目基线 T_x > 0（B 在 A 左侧），同一点满足 x_B = x_A + d
//   近距离优化架构（13 块严格单写单同步读 BSRAM + 4 级 100MHz 流水）：
//     1) 2x 水平盒式降采样 (400->200 列)，等效 3x10 物理聚合感受野，显著去噪；
//     2) 视差搜索 d_half = 0..111（对应全分辨率 0..222 px，覆盖 ~10-50cm 近景）；
//     3) S_M_SCAN 4 级流水：
//          Stage1: 15x popcnt8 -> Stage2: 3x 5路行和 -> Stage3: 3行总和 -> Stage4: 7-bit 比较
//     4) 近景色彩拉伸（14-50cm 满铺蓝->青->绿->黄->红）+ 1px 填洞 + 3-tap 中值滤波 + 2x 水平写回。
// =====================================================================
`timescale 1ns / 1ps

module stereo_depth_eng #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [6:0] MAX_DISP_H = 7'd111,   // 半分辨最大视差 = 111 -> 全分辨 222 px
    parameter [6:0] COST_MAX   = 7'd48,    // 120-bit 汉明距上限 (40%)
    parameter [6:0] UNIQ_MIN   = 7'd3      // 次优-最优唯一性裕度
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

    // ---------------- 严格单口同步读 BSRAM 阵列 (13 块) ----------------
    (* syn_ramstyle = "block_ram" *) reg [7:0] la0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb2 [0:255];

    (* syn_ramstyle = "block_ram" *) reg [7:0] ca0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] ca1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] ca2 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] cb0 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] cb1 [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] cb2 [0:255];

    (* syn_ramstyle = "block_ram" *) reg [6:0] disp_line [0:255];

    reg [7:0] line_rd_addr;
    reg [7:0] la0_q, la1_q, la2_q, lb0_q, lb1_q, lb2_q;
    reg [7:0] ca_rd_addr, cb_rd_addr, dl_rd_addr;
    reg [7:0] ca0_q, ca1_q, ca2_q, cb0_q, cb1_q, cb2_q;
    reg [6:0] dl_q;

    reg       line_we_a0, line_we_a1, line_we_a2;
    reg       line_we_b0, line_we_b1, line_we_b2;
    reg [7:0] line_wr_addr;
    reg [7:0] line_wr_data;

    reg       cen_we0, cen_we1, cen_we2;
    reg [7:0] cen_wr_addr;
    reg [7:0] cen_wr_a, cen_wr_b;

    reg       dl_we;
    reg [7:0] dl_wr_addr;
    reg [6:0] dl_wr_data;

    always @(posedge clk) begin
        if (line_we_a0) la0[line_wr_addr] <= line_wr_data;
        if (line_we_a1) la1[line_wr_addr] <= line_wr_data;
        if (line_we_a2) la2[line_wr_addr] <= line_wr_data;
        if (line_we_b0) lb0[line_wr_addr] <= line_wr_data;
        if (line_we_b1) lb1[line_wr_addr] <= line_wr_data;
        if (line_we_b2) lb2[line_wr_addr] <= line_wr_data;

        la0_q <= la0[line_rd_addr];
        la1_q <= la1[line_rd_addr];
        la2_q <= la2[line_rd_addr];
        lb0_q <= lb0[line_rd_addr];
        lb1_q <= lb1[line_rd_addr];
        lb2_q <= lb2[line_rd_addr];

        if (cen_we0) begin ca0[cen_wr_addr] <= cen_wr_a; cb0[cen_wr_addr] <= cen_wr_b; end
        if (cen_we1) begin ca1[cen_wr_addr] <= cen_wr_a; cb1[cen_wr_addr] <= cen_wr_b; end
        if (cen_we2) begin ca2[cen_wr_addr] <= cen_wr_a; cb2[cen_wr_addr] <= cen_wr_b; end
        ca0_q <= ca0[ca_rd_addr];
        ca1_q <= ca1[ca_rd_addr];
        ca2_q <= ca2[ca_rd_addr];
        cb0_q <= cb0[cb_rd_addr];
        cb1_q <= cb1[cb_rd_addr];
        cb2_q <= cb2[cb_rd_addr];

        if (dl_we) disp_line[dl_wr_addr] <= dl_wr_data;
        dl_q <= disp_line[dl_rd_addr];
    end

    // ---------------- 状态机 (16 states, 4-bit) ----------------
    localparam [3:0] S_IDLE        = 4'd0,
                     S_RD_REQ      = 4'd1,
                     S_RD_WAIT     = 4'd2,
                     S_UNPACK      = 4'd3,
                     S_CEN_PRIME   = 4'd4,
                     S_CEN_RUN     = 4'd5,
                     S_M_LA_INIT   = 4'd6,
                     S_M_LB_INIT   = 4'd7,
                     S_M_SCAN      = 4'd8,
                     S_M_SCAN_END1 = 4'd9,
                     S_M_SCAN_END2 = 4'd10,
                     S_M_SCAN_END3 = 4'd11,
                     S_M_FIN       = 4'd12,
                     S_WR_PRIME    = 4'd13,
                     S_WR_PX       = 4'd14,
                     S_WR_DDR      = 4'd15;

    reg [3:0]   st;
    reg [9:0]   y_out, y_load;
    reg [1:0]   load_slot, init_rows, cen_wr_slot;
    reg         load_side;
    reg [4:0]   beat;
    reg [3:0]   upix;
    reg [255:0] beat_cap;
    reg [7:0]   lum_even;
    reg [1:0]   slot_top, slot_mid, slot_bot;

    reg [7:0] at0, at1, am0, am1, ab0, ab1;
    reg [7:0] bt0, bt1, bm0, bm1, bb0, bb1;
    reg [8:0] cx;
    reg [1:0] prime_cnt;

    // 2D 3x5 Census 匹配窗口寄存器（3 行 x 5 列）
    reg [7:0] win_a0_0, win_a0_1, win_a0_2, win_a0_3, win_a0_4;
    reg [7:0] win_a1_0, win_a1_1, win_a1_2, win_a1_3, win_a1_4;
    reg [7:0] win_a2_0, win_a2_1, win_a2_2, win_a2_3, win_a2_4;

    reg [7:0] win_b0_0, win_b0_1, win_b0_2, win_b0_3, win_b0_4;
    reg [7:0] win_b1_0, win_b1_1, win_b1_2, win_b1_3, win_b1_4;
    reg [7:0] win_b2_0, win_b2_1, win_b2_2, win_b2_3, win_b2_4;

    reg [8:0] mx;
    reg [2:0] sub_cnt;
    reg [6:0] d_cur;

    // 4 级汉明距匹配流水线寄存器
    reg       p1_v, p2_v, p3_v;
    reg [6:0] p1_d, p2_d, p3_d;
    reg [3:0] pc0_0_r, pc0_1_r, pc0_2_r, pc0_3_r, pc0_4_r;
    reg [3:0] pc1_0_r, pc1_1_r, pc1_2_r, pc1_3_r, pc1_4_r;
    reg [3:0] pc2_0_r, pc2_1_r, pc2_2_r, pc2_3_r, pc2_4_r;
    reg [5:0] row_sum0_r, row_sum1_r, row_sum2_r;
    reg [6:0] cur_cost_r;
    reg [6:0] best_cost, second_cost, best_d;

    // 3-tap 中值滤波 + 近景色彩拉伸流水线寄存器
    reg [6:0] dm0, dm1;
    reg [6:0] filt_disp_r;
    reg [8:0] wx;
    reg [255:0] out_shift;
    localparam [11:0] PCT_STEP = (IMG_W_H * IMG_H) / 100;
    reg [11:0] inv_sub_cnt;
    reg [7:0]  inv_pct_acc;

    // 固定取 beat_cap[15:0]，零 256:16 动态 MUX
    wire [15:0] cur_rgb = beat_cap[15:0];
    wire [7:0]  cur_lum = {2'b00, cur_rgb[15:11], 1'b0}
                        + {1'b0,  cur_rgb[10:5],  1'b0}
                        + {3'b000, cur_rgb[4:0]};
    wire [8:0]  pair_sum = {1'b0, lum_even} + {1'b0, cur_lum};

    // 行地址 * 25 移位相加（零乘法器）
    wire [28:0] yload_mul = (LINE_BEATS == 10'd25)
                            ? ({15'd0, y_load, 4'd0} + {16'd0, y_load, 3'd0} + {19'd0, y_load})
                            : ({19'd0, y_load} * {19'd0, LINE_BEATS});
    wire [28:0] yout_mul  = (LINE_BEATS == 10'd25)
                            ? ({15'd0, y_out, 4'd0} + {16'd0, y_out, 3'd0} + {19'd0, y_out})
                            : ({19'd0, y_out} * {19'd0, LINE_BEATS});
    wire [28:0] rd_base   = load_side ? rect_b_base : rect_a_base;
    wire [28:0] rd_beat   = rd_base + yload_mul + {24'd0, beat};
    // 每拍 16 个输出像素 = 8 个半分辨率像素，所以写拍号为 wx[8:3]
    wire [28:0] wr_beat   = depth_base + yout_mul + {23'd0, wx[8:3]};

    wire [7:0] at2 = (slot_top == 2'd0) ? la0_q : (slot_top == 2'd1) ? la1_q : la2_q;
    wire [7:0] am2 = (slot_mid == 2'd0) ? la0_q : (slot_mid == 2'd1) ? la1_q : la2_q;
    wire [7:0] ab2 = (slot_bot == 2'd0) ? la0_q : (slot_bot == 2'd1) ? la1_q : la2_q;

    wire [7:0] bt2 = (slot_top == 2'd0) ? lb0_q : (slot_top == 2'd1) ? lb1_q : lb2_q;
    wire [7:0] bm2 = (slot_mid == 2'd0) ? lb0_q : (slot_mid == 2'd1) ? lb1_q : lb2_q;
    wire [7:0] bb2 = (slot_bot == 2'd0) ? lb0_q : (slot_bot == 2'd1) ? lb1_q : lb2_q;

    wire [7:0] census_a_w = {
        (at0 >= am1), (at1 >= am1), (at2 >= am1),
        (am0 >= am1),               (am2 >= am1),
        (ab0 >= am1), (ab1 >= am1), (ab2 >= am1)
    };
    wire [7:0] census_b_w = {
        (bt0 >= bm1), (bt1 >= bm1), (bt2 >= bm1),
        (bm0 >= bm1),               (bm2 >= bm1),
        (bb0 >= bm1), (bb1 >= bm1), (bb2 >= bm1)
    };

    function [3:0] popcnt8;
        input [7:0] v;
        reg [1:0] s0, s1, s2, s3;
        begin
            s0 = {1'b0, v[0]} + {1'b0, v[1]};
            s1 = {1'b0, v[2]} + {1'b0, v[3]};
            s2 = {1'b0, v[4]} + {1'b0, v[5]};
            s3 = {1'b0, v[6]} + {1'b0, v[7]};
            popcnt8 = ({2'b00, s0} + {2'b00, s1}) + ({2'b00, s2} + {2'b00, s3});
        end
    endfunction

    // Stage 1 组合：15 路并行 8-bit XOR + popcnt8
    wire [3:0] pc0_0_w = popcnt8(win_a0_0 ^ win_b0_0);
    wire [3:0] pc0_1_w = popcnt8(win_a0_1 ^ win_b0_1);
    wire [3:0] pc0_2_w = popcnt8(win_a0_2 ^ win_b0_2);
    wire [3:0] pc0_3_w = popcnt8(win_a0_3 ^ win_b0_3);
    wire [3:0] pc0_4_w = popcnt8(win_a0_4 ^ win_b0_4);

    wire [3:0] pc1_0_w = popcnt8(win_a1_0 ^ win_b1_0);
    wire [3:0] pc1_1_w = popcnt8(win_a1_1 ^ win_b1_1);
    wire [3:0] pc1_2_w = popcnt8(win_a1_2 ^ win_b1_2);
    wire [3:0] pc1_3_w = popcnt8(win_a1_3 ^ win_b1_3);
    wire [3:0] pc1_4_w = popcnt8(win_a1_4 ^ win_b1_4);

    wire [3:0] pc2_0_w = popcnt8(win_a2_0 ^ win_b2_0);
    wire [3:0] pc2_1_w = popcnt8(win_a2_1 ^ win_b2_1);
    wire [3:0] pc2_2_w = popcnt8(win_a2_2 ^ win_b2_2);
    wire [3:0] pc2_3_w = popcnt8(win_a2_3 ^ win_b2_3);
    wire [3:0] pc2_4_w = popcnt8(win_a2_4 ^ win_b2_4);

    // Stage 2 组合：3 行各自 5 路平衡加法树 (0..40)
    wire [5:0] rsum0_w = ({2'b00, pc0_0_r} + {2'b00, pc0_1_r})
                       + ({2'b00, pc0_2_r} + {2'b00, pc0_3_r})
                       + {2'b00, pc0_4_r};
    wire [5:0] rsum1_w = ({2'b00, pc1_0_r} + {2'b00, pc1_1_r})
                       + ({2'b00, pc1_2_r} + {2'b00, pc1_3_r})
                       + {2'b00, pc1_4_r};
    wire [5:0] rsum2_w = ({2'b00, pc2_0_r} + {2'b00, pc2_1_r})
                       + ({2'b00, pc2_2_r} + {2'b00, pc2_3_r})
                       + {2'b00, pc2_4_r};

    // Stage 3 组合：3 行总和 (0..120)
    wire [6:0] sum_total_w = {1'b0, row_sum0_r} + {1'b0, row_sum1_r} + {1'b0, row_sum2_r};

    function [6:0] median3_7;
        input [6:0] a, b, c;
        begin
            if ((a >= b && a <= c) || (a >= c && a <= b))      median3_7 = a;
            else if ((b >= a && b <= c) || (b >= c && b <= a)) median3_7 = b;
            else                                               median3_7 = c;
        end
    endfunction

    wire [7:0]  avg_lr      = {1'b0, dm0} + {1'b0, dl_q};
    wire [6:0]  filt_disp_w = (dm1 == 7'd0 && dm0 != 7'd0 && dl_q != 7'd0) ? avg_lr[7:1] : median3_7(dm0, dm1, dl_q);

    // 将 7-bit 半分辨率视差 (0..111 -> 0..222 px) 拉伸映射到 6-bit 热力图索引 (0..63)
    wire [6:0]  scaled_d    = {1'b0, filt_disp_r[6:1]} + {3'b000, filt_disp_r[6:3]};
    wire [5:0]  cmap_disp   = (filt_disp_r == 7'd0) ? 6'd0 :
                              (scaled_d >= 7'd63)   ? 6'd63 :
                              (scaled_d == 7'd0)    ? 6'd1 : scaled_d[5:0];

    wire [15:0] heat_rgb565;
    depth_colormap u_cmap (
        .disp     (cmap_disp),
        .cmap_sel (cmap_sel),
        .rgb565   (heat_rgb565)
    );

    function [1:0] next_slot3;
        input [1:0] s;
        begin
            next_slot3 = (s == 2'd2) ? 2'd0 : (s + 2'd1);
        end
    endfunction

    // ---------------- 主状态机 ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE;
            busy <= 1'b0; done <= 1'b0; invalid_pct <= 8'd0;
            inv_sub_cnt <= 12'd0; inv_pct_acc <= 8'd0;
            rd_req <= 1'b0; rd_addr <= 29'd0;
            wr_req <= 1'b0; wr_addr <= 29'd0; wr_data <= 256'd0;
            y_out <= 10'd0; y_load <= 10'd0;
            load_slot <= 2'd0; init_rows <= 2'd0; cen_wr_slot <= 2'd0; load_side <= 1'b0;
            beat <= 5'd0; upix <= 4'd0; beat_cap <= 256'd0; lum_even <= 8'd0;
            slot_top <= 2'd0; slot_mid <= 2'd0; slot_bot <= 2'd1;
            line_rd_addr <= 8'd0; ca_rd_addr <= 8'd0; cb_rd_addr <= 8'd0; dl_rd_addr <= 8'd0;
            line_we_a0 <= 1'b0; line_we_a1 <= 1'b0; line_we_a2 <= 1'b0;
            line_we_b0 <= 1'b0; line_we_b1 <= 1'b0; line_we_b2 <= 1'b0;
            line_wr_addr <= 8'd0; line_wr_data <= 8'd0;
            cen_we0 <= 1'b0; cen_we1 <= 1'b0; cen_we2 <= 1'b0;
            cen_wr_addr <= 8'd0; cen_wr_a <= 8'd0; cen_wr_b <= 8'd0;
            dl_we <= 1'b0; dl_wr_addr <= 8'd0; dl_wr_data <= 7'd0;
            at0 <= 8'd0; at1 <= 8'd0; am0 <= 8'd0; am1 <= 8'd0; ab0 <= 8'd0; ab1 <= 8'd0;
            bt0 <= 8'd0; bt1 <= 8'd0; bm0 <= 8'd0; bm1 <= 8'd0; bb0 <= 8'd0; bb1 <= 8'd0;
            cx <= 9'd0; prime_cnt <= 2'd0;
            win_a0_0 <= 8'd0; win_a0_1 <= 8'd0; win_a0_2 <= 8'd0; win_a0_3 <= 8'd0; win_a0_4 <= 8'd0;
            win_a1_0 <= 8'd0; win_a1_1 <= 8'd0; win_a1_2 <= 8'd0; win_a1_3 <= 8'd0; win_a1_4 <= 8'd0;
            win_a2_0 <= 8'd0; win_a2_1 <= 8'd0; win_a2_2 <= 8'd0; win_a2_3 <= 8'd0; win_a2_4 <= 8'd0;
            win_b0_0 <= 8'd0; win_b0_1 <= 8'd0; win_b0_2 <= 8'd0; win_b0_3 <= 8'd0; win_b0_4 <= 8'd0;
            win_b1_0 <= 8'd0; win_b1_1 <= 8'd0; win_b1_2 <= 8'd0; win_b1_3 <= 8'd0; win_b1_4 <= 8'd0;
            win_b2_0 <= 8'd0; win_b2_1 <= 8'd0; win_b2_2 <= 8'd0; win_b2_3 <= 8'd0; win_b2_4 <= 8'd0;
            mx <= 9'd0; sub_cnt <= 3'd0; d_cur <= 7'd0;
            p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0;
            p1_d <= 7'd0; p2_d <= 7'd0; p3_d <= 7'd0;
            pc0_0_r <= 4'd0; pc0_1_r <= 4'd0; pc0_2_r <= 4'd0; pc0_3_r <= 4'd0; pc0_4_r <= 4'd0;
            pc1_0_r <= 4'd0; pc1_1_r <= 4'd0; pc1_2_r <= 4'd0; pc1_3_r <= 4'd0; pc1_4_r <= 4'd0;
            pc2_0_r <= 4'd0; pc2_1_r <= 4'd0; pc2_2_r <= 4'd0; pc2_3_r <= 4'd0; pc2_4_r <= 4'd0;
            row_sum0_r <= 6'd0; row_sum1_r <= 6'd0; row_sum2_r <= 6'd0;
            cur_cost_r <= 7'd127;
            best_cost <= 7'd127; second_cost <= 7'd127; best_d <= 7'd0;
            dm0 <= 7'd0; dm1 <= 7'd0; filt_disp_r <= 7'd0;
            wx <= 9'd0; out_shift <= 256'd0;
        end else begin
            done       <= 1'b0;
            line_we_a0 <= 1'b0; line_we_a1 <= 1'b0; line_we_a2 <= 1'b0;
            line_we_b0 <= 1'b0; line_we_b1 <= 1'b0; line_we_b2 <= 1'b0;
            cen_we0    <= 1'b0; cen_we1    <= 1'b0; cen_we2    <= 1'b0;
            dl_we      <= 1'b0;

            case (st)
                S_IDLE: begin
                    rd_req <= 1'b0;
                    wr_req <= 1'b0;
                    if (start) begin
                        busy        <= 1'b1;
                        inv_sub_cnt <= 12'd0;
                        inv_pct_acc <= 8'd0;
                        y_out       <= 10'd0;
                        y_load      <= 10'd0;
                        load_slot   <= 2'd0;
                        init_rows   <= 2'd0;
                        cen_wr_slot <= 2'd0;
                        load_side   <= 1'b0;
                        beat        <= 5'd0;
                        slot_top    <= 2'd0;
                        slot_mid    <= 2'd0;
                        slot_bot    <= 2'd1;
                        st          <= S_RD_REQ;
                    end
                end

                S_RD_REQ: begin
                    rd_req  <= 1'b1;
                    rd_addr <= {rd_beat[25:0], 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_WAIT;
                    end
                end

                S_RD_WAIT: begin
                    rd_req <= 1'b0;
                    if (rd_valid) begin
                        beat_cap <= rd_data;
                        upix     <= 4'd0;
                        st       <= S_UNPACK;
                    end
                end

                // 2x 水平盒式均值降采样（每 2 个像素求平均写入半分辨率行缓冲）
                S_UNPACK: begin
                    beat_cap <= {16'd0, beat_cap[255:16]};
                    if (!upix[0]) begin
                        lum_even <= cur_lum;
                    end else begin
                        line_wr_addr <= {beat, upix[3:1]};
                        line_wr_data <= pair_sum[8:1];
                        if (!load_side) begin
                            line_we_a0 <= (load_slot == 2'd0);
                            line_we_a1 <= (load_slot == 2'd1);
                            line_we_a2 <= (load_slot == 2'd2);
                        end else begin
                            line_we_b0 <= (load_slot == 2'd0);
                            line_we_b1 <= (load_slot == 2'd1);
                            line_we_b2 <= (load_slot == 2'd2);
                        end
                    end

                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS - 1'b1) begin
                            beat <= 5'd0;
                            if (!load_side) begin
                                load_side <= 1'b1;
                                st        <= S_RD_REQ;
                            end else begin
                                load_side <= 1'b0;
                                if (init_rows == 2'd0) begin
                                    init_rows <= 2'd1;
                                    y_load    <= 10'd1;
                                    load_slot <= 2'd1;
                                    st        <= S_RD_REQ;
                                end else begin
                                    init_rows    <= 2'd2;
                                    line_rd_addr <= 8'd0;
                                    prime_cnt    <= 2'd0;
                                    cx           <= 9'd0;
                                    st           <= S_CEN_PRIME;
                                end
                            end
                        end else begin
                            beat <= beat + 1'b1;
                            st   <= S_RD_REQ;
                        end
                    end else begin
                        upix <= upix + 1'b1;
                    end
                end

                S_CEN_PRIME: begin
                    if (prime_cnt == 2'd0) begin
                        line_rd_addr <= 8'd1;
                        prime_cnt    <= 2'd1;
                    end else begin
                        at0 <= at2; at1 <= at2;
                        am0 <= am2; am1 <= am2;
                        ab0 <= ab2; ab1 <= ab2;
                        bt0 <= bt2; bt1 <= bt2;
                        bm0 <= bm2; bm1 <= bm2;
                        bb0 <= bb2; bb1 <= bb2;
                        line_rd_addr <= 8'd2;
                        cx           <= 9'd0;
                        st           <= S_CEN_RUN;
                    end
                end

                S_CEN_RUN: begin
                    cen_we0     <= (y_out == 10'd0) || (cen_wr_slot == 2'd0);
                    cen_we1     <= (y_out == 10'd0) || (cen_wr_slot == 2'd1);
                    cen_we2     <= (y_out == 10'd0) || (cen_wr_slot == 2'd2);
                    cen_wr_addr <= cx[7:0];
                    cen_wr_a    <= census_a_w;
                    cen_wr_b    <= census_b_w;

                    at0 <= at1; at1 <= at2;
                    am0 <= am1; am1 <= am2;
                    ab0 <= ab1; ab1 <= ab2;
                    bt0 <= bt1; bt1 <= bt2;
                    bm0 <= bm1; bm1 <= bm2;
                    bb0 <= bb1; bb1 <= bb2;

                    if (cx == IMG_W_H - 1'b1) begin
                        cen_wr_slot <= next_slot3(cen_wr_slot);
                        mx          <= 9'd0;
                        sub_cnt     <= 3'd0;
                        st          <= S_M_LA_INIT;
                    end else begin
                        cx <= cx + 1'b1;
                        line_rd_addr <= (cx + 9'd3 >= IMG_W_H) ? (IMG_W_H[7:0] - 8'd1) : (cx[7:0] + 8'd3);
                    end
                end

                // 精确对齐 1 拍 BSRAM 同步读延迟，装载 3x5 左目窗口 win_a{0..2}_{0..4}
                S_M_LA_INIT: begin
                    if (mx < 9'd2 || mx >= IMG_W_H - 9'd2) begin
                        dl_we      <= 1'b1;
                        dl_wr_addr <= mx[7:0];
                        dl_wr_data <= 7'd0;
                        if (mx == IMG_W_H - 1'b1) begin
                            dl_rd_addr <= 8'd0;
                            prime_cnt  <= 2'd0;
                            st         <= S_WR_PRIME;
                        end else begin
                            mx <= mx + 1'b1;
                        end
                    end else begin
                        case (sub_cnt)
                            3'd0: begin
                                ca_rd_addr <= mx[7:0] - 8'd2;
                                sub_cnt    <= 3'd1;
                            end
                            3'd1: begin
                                ca_rd_addr <= mx[7:0] - 8'd1;
                                sub_cnt    <= 3'd2;
                            end
                            3'd2: begin
                                ca_rd_addr <= mx[7:0];
                                win_a0_0 <= ca0_q; win_a1_0 <= ca1_q; win_a2_0 <= ca2_q;
                                sub_cnt    <= 3'd3;
                            end
                            3'd3: begin
                                ca_rd_addr <= mx[7:0] + 8'd1;
                                win_a0_1 <= ca0_q; win_a1_1 <= ca1_q; win_a2_1 <= ca2_q;
                                sub_cnt    <= 3'd4;
                            end
                            3'd4: begin
                                ca_rd_addr <= mx[7:0] + 8'd2;
                                win_a0_2 <= ca0_q; win_a1_2 <= ca1_q; win_a2_2 <= ca2_q;
                                sub_cnt    <= 3'd5;
                            end
                            3'd5: begin
                                cb_rd_addr <= mx[7:0] - 8'd2;
                                win_a0_3 <= ca0_q; win_a1_3 <= ca1_q; win_a2_3 <= ca2_q;
                                sub_cnt    <= 3'd6;
                            end
                            default: begin
                                cb_rd_addr  <= mx[7:0] - 8'd1;
                                win_a0_4 <= ca0_q; win_a1_4 <= ca1_q; win_a2_4 <= ca2_q;
                                sub_cnt     <= 3'd0;
                                best_cost   <= 7'd127;
                                second_cost <= 7'd127;
                                best_d      <= 7'd0;
                                d_cur       <= 7'd0;
                                p1_v        <= 1'b0;
                                p2_v        <= 1'b0;
                                p3_v        <= 1'b0;
                                st          <= S_M_LB_INIT;
                            end
                        endcase
                    end
                end

                // 正视差方向 x_B = mx + d：装载初始窗口 [mx-2..mx+2] 并预取 mx+3, mx+4
                S_M_LB_INIT: begin
                    case (sub_cnt)
                        3'd0: begin
                            win_b0_0 <= cb0_q; win_b1_0 <= cb1_q; win_b2_0 <= cb2_q;
                            cb_rd_addr <= mx[7:0];
                            sub_cnt    <= 3'd1;
                        end
                        3'd1: begin
                            win_b0_1 <= cb0_q; win_b1_1 <= cb1_q; win_b2_1 <= cb2_q;
                            cb_rd_addr <= mx[7:0] + 8'd1;
                            sub_cnt    <= 3'd2;
                        end
                        3'd2: begin
                            win_b0_2 <= cb0_q; win_b1_2 <= cb1_q; win_b2_2 <= cb2_q;
                            cb_rd_addr <= mx[7:0] + 8'd2;
                            sub_cnt    <= 3'd3;
                        end
                        3'd3: begin
                            win_b0_3 <= cb0_q; win_b1_3 <= cb1_q; win_b2_3 <= cb2_q;
                            cb_rd_addr <= (mx + 9'd3 < IMG_W_H) ? (mx[7:0] + 8'd3) : (IMG_W_H[7:0] - 8'd1);
                            sub_cnt    <= 3'd4;
                        end
                        default: begin
                            win_b0_4 <= cb0_q; win_b1_4 <= cb1_q; win_b2_4 <= cb2_q;
                            cb_rd_addr <= (mx + 9'd4 < IMG_W_H) ? (mx[7:0] + 8'd4) : (IMG_W_H[7:0] - 8'd1);
                            d_cur      <= 7'd0;
                            p1_v       <= 1'b0;
                            p2_v       <= 1'b0;
                            p3_v       <= 1'b0;
                            st         <= S_M_SCAN;
                        end
                    endcase
                end

                // 4 级流水：d_cur = 0..MAX_DISP_H (0..111 -> 全分辨 0..222 px)
                S_M_SCAN: begin
                    // Stage 1
                    pc0_0_r <= pc0_0_w; pc0_1_r <= pc0_1_w; pc0_2_r <= pc0_2_w; pc0_3_r <= pc0_3_w; pc0_4_r <= pc0_4_w;
                    pc1_0_r <= pc1_0_w; pc1_1_r <= pc1_1_w; pc1_2_r <= pc1_2_w; pc1_3_r <= pc1_3_w; pc1_4_r <= pc1_4_w;
                    pc2_0_r <= pc2_0_w; pc2_1_r <= pc2_1_w; pc2_2_r <= pc2_2_w; pc2_3_r <= pc2_3_w; pc2_4_r <= pc2_4_w;
                    p1_d    <= d_cur;
                    p1_v    <= (mx + {2'd0, d_cur} + 9'd2 < IMG_W_H);

                    // Stage 2
                    row_sum0_r <= rsum0_w;
                    row_sum1_r <= rsum1_w;
                    row_sum2_r <= rsum2_w;
                    p2_d       <= p1_d;
                    p2_v       <= p1_v;

                    // Stage 3
                    cur_cost_r <= sum_total_w;
                    p3_d       <= p2_d;
                    p3_v       <= p2_v;

                    // Stage 4
                    if (p3_v) begin
                        if (cur_cost_r < best_cost) begin
                            second_cost <= best_cost;
                            best_cost   <= cur_cost_r;
                            best_d      <= p3_d;
                        end else if (cur_cost_r < second_cost) begin
                            second_cost <= cur_cost_r;
                        end
                    end

                    // 窗口向右滑动（x_B = mx + d + 1）
                    win_b0_0 <= win_b0_1; win_b0_1 <= win_b0_2; win_b0_2 <= win_b0_3; win_b0_3 <= win_b0_4; win_b0_4 <= cb0_q;
                    win_b1_0 <= win_b1_1; win_b1_1 <= win_b1_2; win_b1_2 <= win_b1_3; win_b1_3 <= win_b1_4; win_b1_4 <= cb1_q;
                    win_b2_0 <= win_b2_1; win_b2_1 <= win_b2_2; win_b2_2 <= win_b2_3; win_b2_3 <= win_b2_4; win_b2_4 <= cb2_q;

                    if (d_cur == MAX_DISP_H || (mx + {2'd0, d_cur} + 9'd3 >= IMG_W_H)) begin
                        st <= S_M_SCAN_END1;
                    end else begin
                        d_cur <= d_cur + 1'b1;
                        cb_rd_addr <= (mx + {2'd0, d_cur} + 9'd5 < IMG_W_H)
                                      ? (mx[7:0] + {1'b0, d_cur} + 8'd5)
                                      : (IMG_W_H[7:0] - 8'd1);
                    end
                end

                S_M_SCAN_END1: begin
                    row_sum0_r <= rsum0_w;
                    row_sum1_r <= rsum1_w;
                    row_sum2_r <= rsum2_w;
                    p2_d       <= p1_d;
                    p2_v       <= p1_v;
                    p1_v       <= 1'b0;

                    cur_cost_r <= sum_total_w;
                    p3_d       <= p2_d;
                    p3_v       <= p2_v;

                    if (p3_v) begin
                        if (cur_cost_r < best_cost) begin
                            second_cost <= best_cost;
                            best_cost   <= cur_cost_r;
                            best_d      <= p3_d;
                        end else if (cur_cost_r < second_cost) begin
                            second_cost <= cur_cost_r;
                        end
                    end
                    st <= S_M_SCAN_END2;
                end

                S_M_SCAN_END2: begin
                    cur_cost_r <= sum_total_w;
                    p3_d       <= p2_d;
                    p3_v       <= p2_v;
                    p2_v       <= 1'b0;

                    if (p3_v) begin
                        if (cur_cost_r < best_cost) begin
                            second_cost <= best_cost;
                            best_cost   <= cur_cost_r;
                            best_d      <= p3_d;
                        end else if (cur_cost_r < second_cost) begin
                            second_cost <= cur_cost_r;
                        end
                    end
                    st <= S_M_SCAN_END3;
                end

                S_M_SCAN_END3: begin
                    if (p3_v) begin
                        if (cur_cost_r < best_cost) begin
                            second_cost <= best_cost;
                            best_cost   <= cur_cost_r;
                            best_d      <= p3_d;
                        end else if (cur_cost_r < second_cost) begin
                            second_cost <= cur_cost_r;
                        end
                    end
                    p3_v <= 1'b0;
                    st   <= S_M_FIN;
                end

                S_M_FIN: begin
                    dl_we      <= 1'b1;
                    dl_wr_addr <= mx[7:0];
                    if ((best_cost <= COST_MAX) && (second_cost >= best_cost + UNIQ_MIN))
                        dl_wr_data <= best_d;
                    else
                        dl_wr_data <= 7'd0;

                    if (mx == IMG_W_H - 1'b1) begin
                        dl_rd_addr <= 8'd0;
                        prime_cnt  <= 2'd0;
                        st         <= S_WR_PRIME;
                    end else begin
                        mx      <= mx + 1'b1;
                        sub_cnt <= 3'd0;
                        st      <= S_M_LA_INIT;
                    end
                end

                S_WR_PRIME: begin
                    if (prime_cnt == 2'd0) begin
                        dl_rd_addr <= 8'd1;
                        prime_cnt  <= 2'd1;
                    end else if (prime_cnt == 2'd1) begin
                        dm0        <= dl_q;
                        dm1        <= dl_q;
                        dl_rd_addr <= 8'd2;
                        prime_cnt  <= 2'd2;
                    end else begin
                        filt_disp_r <= filt_disp_w;
                        dm0         <= dm1;
                        dm1         <= dl_q;
                        dl_rd_addr  <= 8'd3;
                        wx          <= 9'd0;
                        out_shift   <= 256'd0;
                        st          <= S_WR_PX;
                    end
                end

                // 每个半分辨率深度像素复制 2 次写回（8 个 wx 凑满 16 像素 = 256-bit 写拍）
                S_WR_PX: begin
                    out_shift <= {heat_rgb565, heat_rgb565, out_shift[255:32]};
                    if (filt_disp_r == 7'd0) begin
                        if (inv_sub_cnt + 12'd1 >= PCT_STEP) begin
                            inv_sub_cnt <= 12'd0;
                            if (inv_pct_acc < 8'd100) inv_pct_acc <= inv_pct_acc + 8'd1;
                        end else begin
                            inv_sub_cnt <= inv_sub_cnt + 12'd1;
                        end
                    end

                    if (wx[2:0] == 3'd7) begin
                        wr_req  <= 1'b1;
                        wr_addr <= {wr_beat[25:0], 3'b000};
                        wr_data <= {heat_rgb565, heat_rgb565, out_shift[255:32]};
                        st      <= S_WR_DDR;
                    end else begin
                        filt_disp_r <= filt_disp_w;
                        dm0         <= dm1;
                        dm1         <= dl_q;
                        wx          <= wx + 1'b1;
                        dl_rd_addr  <= (wx + 9'd4 >= IMG_W_H) ? (IMG_W_H[7:0] - 8'd1) : (wx[7:0] + 8'd4);
                    end
                end

                S_WR_DDR: begin
                    if (wr_ack) begin
                        wr_req <= 1'b0;
                        if (wx == IMG_W_H - 1'b1) begin
                            if (y_out == IMG_H - 1'b1) begin
                                invalid_pct <= inv_pct_acc;
                                busy <= 1'b0;
                                done <= 1'b1;
                                st   <= S_IDLE;
                            end else begin
                                y_out    <= y_out + 1'b1;
                                slot_top <= slot_mid;
                                slot_mid <= slot_bot;
                                if (y_out + 10'd2 < IMG_H) begin
                                    slot_bot  <= next_slot3(slot_bot);
                                    load_slot <= next_slot3(slot_bot);
                                    y_load    <= y_out + 10'd2;
                                    load_side <= 1'b0;
                                    beat      <= 5'd0;
                                    st        <= S_RD_REQ;
                                end else begin
                                    slot_bot     <= slot_bot;
                                    line_rd_addr <= 8'd0;
                                    prime_cnt    <= 2'd0;
                                    cx           <= 9'd0;
                                    st           <= S_CEN_PRIME;
                                end
                            end
                        end else begin
                            filt_disp_r <= filt_disp_w;
                            dm0         <= dm1;
                            dm1         <= dl_q;
                            wx          <= wx + 1'b1;
                            dl_rd_addr  <= (wx + 9'd4 >= IMG_W_H) ? (IMG_W_H[7:0] - 8'd1) : (wx[7:0] + 8'd4);
                            st          <= S_WR_PX;
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
