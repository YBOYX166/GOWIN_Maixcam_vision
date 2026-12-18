// =====================================================================
// stereo_depth_eng —— 全 FPGA 端 Census 立体匹配 + 深度伪热力图引擎
//
// 算法流水：
//   1) 逐行从 DDR3 读取校正后的 Rect A（左）和 Rect B（右），转 8-bit 亮度，
//      维护 3 行环形行缓冲（y-1, y, y+1）；
//   2) 对当前中心行 y 计算 3x3 Census 变换（8-bit 描述符），免疫两块 MaixCAM2
//      自动曝光/白平衡差异；
//   3) 在 64 级视差（d = 0..63，4 路并行每像素仅 16 拍）上计算水平 5-tap
//      Census 汉明距离聚合代价（结合 3x3 Census 覆盖 3x7 有效感受野）；
//   4) Winner-Takes-All + 唯一性/弱纹理过滤（抑制无纹理区域噪点）；
//   5) 3-tap 水平中值滤波去除孤立椒盐噪点；
//   6) 通过 depth_colormap 查表转 RGB565 伪热力图，每 16 像素拼 256-bit 写回 DDR3。
//
// 性能估算（400x480 @ 100 MHz）：
//   每行读 50 拍 + Census 400 拍 + 匹配 400*16=6400 拍 + 写 25 拍 ≈ 8000 拍/行，
//   480 行 ≈ 3.84M 拍 ≈ 38 ms/帧（远小于 3 fps 的 333 ms 周期）。
// =====================================================================
`timescale 1ns / 1ps

module stereo_depth_eng #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [5:0] COST_MAX   = 6'd18,   // 最大接受代价（满值 5*8=40）
    parameter [5:0] UNIQ_MIN   = 6'd1     // 次优与最优最小差值（唯一性阈值）
)(
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [28:0]  rect_a_base,   // 左目校正图拍地址
    input  wire [28:0]  rect_b_base,   // 右目校正图拍地址
    input  wire [28:0]  depth_base,    // 深度伪热力图目标拍地址

    output reg          busy,
    output reg          done,

    output reg          rd_req,
    output reg  [28:0]  rd_addr,       // DDR 字地址
    input  wire [255:0] rd_data,
    input  wire         rd_valid,
    input  wire         rd_ack,

    output reg          wr_req,
    output reg  [28:0]  wr_addr,       // DDR 字地址
    output reg  [255:0] wr_data,
    input  wire         wr_ack
);
    // ---------------- 3 行灰度缓冲（左/右各 3 行 × 512 字节） ----------------
    reg [7:0] la0 [0:511];
    reg [7:0] la1 [0:511];
    reg [7:0] la2 [0:511];
    reg [7:0] lb0 [0:511];
    reg [7:0] lb1 [0:511];
    reg [7:0] lb2 [0:511];

    // 当前中心行的 8-bit Census 描述符
    reg [7:0] cen_a [0:511];
    reg [7:0] cen_b [0:511];

    // 原始视差行缓冲（用于 3-tap 中值滤波后输出）
    reg [5:0] disp_line [0:511];

    // ---------------- 状态机 ----------------
    localparam [3:0] S_IDLE     = 4'd0,
                     S_RD_REQ   = 4'd1,
                     S_RD_WAIT  = 4'd2,
                     S_UNPACK   = 4'd3,
                     S_CENSUS   = 4'd4,
                     S_MATCH_ST = 4'd5,
                     S_MATCH_D  = 4'd6,
                     S_MATCH_FIN= 4'd7,
                     S_WRITE_PX = 4'd8,
                     S_WR_DDR   = 4'd9;

    reg [3:0]   st;
    reg [9:0]   y_out;        // 当前正在输出的图像行 0..IMG_H-1
    reg [9:0]   y_load;       // 当前要从 DDR 读入的行号
    reg [1:0]   load_slot;    // 0, 1, 2 写入三行缓冲的哪一槽
    reg [1:0]   init_rows;    // 首行需要预读 2 行（y=0, y=1）
    reg         load_side;    // 0 = A, 1 = B
    reg [4:0]   beat;
    reg [3:0]   upix;
    reg [255:0] beat_cap;

    reg [9:0]   cx;           // Census 计算列 0..IMG_W-1
    reg [9:0]   mx;           // 匹配列 0..IMG_W-1
    reg [3:0]   d_grp;        // 0..15（每组 4 个视差，覆盖 d=0..63）
    reg [5:0]   best_cost, second_cost;
    reg [5:0]   best_d;

    reg [9:0]   wx;           // 写输出列 0..IMG_W-1
    reg [255:0] out_shift;

    // 行槽映射：根据 y_out % 3 确定 top / mid / bot 槽
    // 当读入第 k 行时存入 slot = k % 3
    reg [1:0]   slot_top, slot_mid, slot_bot;

    // RGB565 -> 8-bit 亮度
    wire [15:0] cur_rgb = beat_cap[{upix, 4'd0} +: 16];
    wire [7:0]  cur_lum = {2'b00, cur_rgb[15:11], 1'b0}
                        + {1'b0,  cur_rgb[10:5],  1'b0}
                        + {3'b000, cur_rgb[4:0]};

    wire [28:0] rd_base = load_side ? rect_b_base : rect_a_base;
    wire [28:0] rd_beat = rd_base + ({19'd0, y_load} * {19'd0, LINE_BEATS}) + {24'd0, beat};
    wire [28:0] wr_beat = depth_base + ({19'd0, y_out} * {19'd0, LINE_BEATS}) + {23'd0, wx[9:4]};

    // ---------------- 3x3 Census 组合逻辑（给定 cx） ----------------
    function [7:0] get_row_a;
        input [1:0] sl;
        input [8:0] xx;
        begin
            case (sl)
                2'd0:    get_row_a = la0[xx];
                2'd1:    get_row_a = la1[xx];
                default: get_row_a = la2[xx];
            endcase
        end
    endfunction

    function [7:0] get_row_b;
        input [1:0] sl;
        input [8:0] xx;
        begin
            case (sl)
                2'd0:    get_row_b = lb0[xx];
                2'd1:    get_row_b = lb1[xx];
                default: get_row_b = lb2[xx];
            endcase
        end
    endfunction

    wire [8:0] cx_m1 = (cx == 10'd0) ? 9'd0 : (cx[8:0] - 9'd1);
    wire [8:0] cx_0  = cx[8:0];
    wire [8:0] cx_p1 = (cx >= IMG_W - 1'b1) ? (IMG_W[8:0] - 9'd1) : (cx[8:0] + 9'd1);

    wire [7:0] a_tl = get_row_a(slot_top, cx_m1);
    wire [7:0] a_tc = get_row_a(slot_top, cx_0);
    wire [7:0] a_tr = get_row_a(slot_top, cx_p1);
    wire [7:0] a_ml = get_row_a(slot_mid, cx_m1);
    wire [7:0] a_mc = get_row_a(slot_mid, cx_0);
    wire [7:0] a_mr = get_row_a(slot_mid, cx_p1);
    wire [7:0] a_bl = get_row_a(slot_bot, cx_m1);
    wire [7:0] a_bc = get_row_a(slot_bot, cx_0);
    wire [7:0] a_br = get_row_a(slot_bot, cx_p1);

    wire [7:0] census_a_val = {
        (a_tl >= a_mc), (a_tc >= a_mc), (a_tr >= a_mc),
        (a_ml >= a_mc),                 (a_mr >= a_mc),
        (a_bl >= a_mc), (a_bc >= a_mc), (a_br >= a_mc)
    };

    wire [7:0] b_tl = get_row_b(slot_top, cx_m1);
    wire [7:0] b_tc = get_row_b(slot_top, cx_0);
    wire [7:0] b_tr = get_row_b(slot_top, cx_p1);
    wire [7:0] b_ml = get_row_b(slot_mid, cx_m1);
    wire [7:0] b_mc = get_row_b(slot_mid, cx_0);
    wire [7:0] b_mr = get_row_b(slot_mid, cx_p1);
    wire [7:0] b_bl = get_row_b(slot_bot, cx_m1);
    wire [7:0] b_bc = get_row_b(slot_bot, cx_0);
    wire [7:0] b_br = get_row_b(slot_bot, cx_p1);

    wire [7:0] census_b_val = {
        (b_tl >= b_mc), (b_tc >= b_mc), (b_tr >= b_mc),
        (b_ml >= b_mc),                 (b_mr >= b_mc),
        (b_bl >= b_mc), (b_bc >= b_mc), (b_br >= b_mc)
    };

    // ---------------- 8-bit 汉明距离函数 ----------------
    function [3:0] popcnt8;
        input [7:0] v;
        begin
            popcnt8 = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
        end
    endfunction

    // 5-tap 水平窗口 Census 汉明距离聚合 (范围 0..40, 6-bit)
    function [5:0] calc_cost5;
        input [9:0] x_l;
        input [5:0] d_val;
        reg [9:0] xl0, xl1, xl2, xl3, xl4;
        reg [9:0] xr0, xr1, xr2, xr3, xr4;
        begin
            if (x_l < {4'd0, d_val} + 10'd2 || x_l >= IMG_W - 10'd2) begin
                calc_cost5 = 6'd63;
            end else begin
                xl0 = x_l - 10'd2; xl1 = x_l - 10'd1; xl2 = x_l; xl3 = x_l + 10'd1; xl4 = x_l + 10'd2;
                xr0 = xl0 - {4'd0, d_val};
                xr1 = xl1 - {4'd0, d_val};
                xr2 = xl2 - {4'd0, d_val};
                xr3 = xl3 - {4'd0, d_val};
                xr4 = xl4 - {4'd0, d_val};
                calc_cost5 = {2'b00, popcnt8(cen_a[xl0[8:0]] ^ cen_b[xr0[8:0]])}
                           + {2'b00, popcnt8(cen_a[xl1[8:0]] ^ cen_b[xr1[8:0]])}
                           + {2'b00, popcnt8(cen_a[xl2[8:0]] ^ cen_b[xr2[8:0]])}
                           + {2'b00, popcnt8(cen_a[xl3[8:0]] ^ cen_b[xr3[8:0]])}
                           + {2'b00, popcnt8(cen_a[xl4[8:0]] ^ cen_b[xr4[8:0]])};
            end
        end
    endfunction

    // 4 路并行视差代价
    wire [5:0] d0 = {d_grp, 2'd0};
    wire [5:0] d1 = {d_grp, 2'd1};
    wire [5:0] d2 = {d_grp, 2'd2};
    wire [5:0] d3 = {d_grp, 2'd3};

    wire [5:0] c0 = calc_cost5(mx, d0);
    wire [5:0] c1 = calc_cost5(mx, d1);
    wire [5:0] c2 = calc_cost5(mx, d2);
    wire [5:0] c3 = calc_cost5(mx, d3);

    // 4 路归约：找本组最优与次优
    wire [5:0] m01_c = (c0 <= c1) ? c0 : c1;
    wire [5:0] m01_d = (c0 <= c1) ? d0 : d1;
    wire [5:0] s01_c = (c0 <= c1) ? c1 : c0;

    wire [5:0] m23_c = (c2 <= c3) ? c2 : c3;
    wire [5:0] m23_d = (c2 <= c3) ? d2 : d3;
    wire [5:0] s23_c = (c2 <= c3) ? c3 : c2;

    wire [5:0] grp_best_c = (m01_c <= m23_c) ? m01_c : m23_c;
    wire [5:0] grp_best_d = (m01_c <= m23_c) ? m01_d : m23_d;
    wire [5:0] grp_cand_s = (m01_c <= m23_c) ? ((s01_c <= m23_c) ? s01_c : m23_c)
                                             : ((s23_c <= m01_c) ? s23_c : m01_c);

    // ---------------- 3-tap 水平中值滤波 + 伪热力图查表 ----------------
    function [5:0] median3;
        input [5:0] a, b, c;
        begin
            if ((a >= b && a <= c) || (a >= c && a <= b))      median3 = a;
            else if ((b >= a && b <= c) || (b >= c && b <= a)) median3 = b;
            else                                               median3 = c;
        end
    endfunction

    wire [8:0] wx_m1 = (wx == 10'd0) ? 9'd0 : (wx[8:0] - 9'd1);
    wire [8:0] wx_0  = wx[8:0];
    wire [8:0] wx_p1 = (wx >= IMG_W - 1'b1) ? (IMG_W[8:0] - 9'd1) : (wx[8:0] + 9'd1);
    wire [5:0] filt_disp = median3(disp_line[wx_m1], disp_line[wx_0], disp_line[wx_p1]);

    wire [15:0] heat_rgb565;
    depth_colormap u_cmap (
        .disp   (filt_disp),
        .rgb565 (heat_rgb565)
    );

    // 下一个环形槽号 (0->1->2->0)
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
            busy <= 1'b0; done <= 1'b0;
            rd_req <= 1'b0; rd_addr <= 29'd0;
            wr_req <= 1'b0; wr_addr <= 29'd0; wr_data <= 256'd0;
            y_out <= 10'd0; y_load <= 10'd0;
            load_slot <= 2'd0; init_rows <= 2'd0; load_side <= 1'b0;
            beat <= 5'd0; upix <= 4'd0; beat_cap <= 256'd0;
            slot_top <= 2'd0; slot_mid <= 2'd0; slot_bot <= 2'd1;
            cx <= 10'd0; mx <= 10'd0; d_grp <= 4'd0;
            best_cost <= 6'd63; second_cost <= 6'd63; best_d <= 6'd0;
            wx <= 10'd0; out_shift <= 256'd0;
        end else begin
            done <= 1'b0;

            case (st)
                S_IDLE: begin
                    rd_req <= 1'b0;
                    wr_req <= 1'b0;
                    if (start) begin
                        busy      <= 1'b1;
                        y_out     <= 10'd0;
                        y_load    <= 10'd0;
                        load_slot <= 2'd0;
                        init_rows <= 2'd0;
                        load_side <= 1'b0;
                        beat      <= 5'd0;
                        slot_top  <= 2'd0;
                        slot_mid  <= 2'd0;
                        slot_bot  <= 2'd1;
                        st        <= S_RD_REQ;
                    end
                end

                // ---- 从 DDR 读入 y_load 行的 A 和 B ----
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

                S_UNPACK: begin
                    if (!load_side) begin
                        case (load_slot)
                            2'd0:    la0[{beat, upix}] <= cur_lum;
                            2'd1:    la1[{beat, upix}] <= cur_lum;
                            default: la2[{beat, upix}] <= cur_lum;
                        endcase
                    end else begin
                        case (load_slot)
                            2'd0:    lb0[{beat, upix}] <= cur_lum;
                            2'd1:    lb1[{beat, upix}] <= cur_lum;
                            default: lb2[{beat, upix}] <= cur_lum;
                        endcase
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
                                    // 刚读完 y=0，接着预读 y=1 到 slot 1
                                    init_rows <= 2'd1;
                                    y_load    <= 10'd1;
                                    load_slot <= 2'd1;
                                    st        <= S_RD_REQ;
                                end else begin
                                    init_rows <= 2'd2;
                                    cx        <= 10'd0;
                                    st        <= S_CENSUS;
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

                // ---- 计算当前 y_out 行的 3x3 Census ----
                S_CENSUS: begin
                    cen_a[cx[8:0]] <= census_a_val;
                    cen_b[cx[8:0]] <= census_b_val;
                    if (cx == IMG_W - 1'b1) begin
                        mx <= 10'd0;
                        st <= S_MATCH_ST;
                    end else begin
                        cx <= cx + 1'b1;
                    end
                end

                // ---- 逐像素 64 级视差匹配（4 路并行 × 16 拍） ----
                S_MATCH_ST: begin
                    d_grp       <= 4'd0;
                    best_cost   <= 6'd63;
                    second_cost <= 6'd63;
                    best_d      <= 6'd0;
                    st          <= S_MATCH_D;
                end

                S_MATCH_D: begin
                    if (grp_best_c < best_cost) begin
                        second_cost <= (grp_cand_s < best_cost) ? grp_cand_s : best_cost;
                        best_cost   <= grp_best_c;
                        best_d      <= grp_best_d;
                    end else if (grp_best_c < second_cost) begin
                        second_cost <= grp_best_c;
                    end

                    if (d_grp == 4'd15) begin
                        st <= S_MATCH_FIN;
                    end else begin
                        d_grp <= d_grp + 1'b1;
                    end
                end

                S_MATCH_FIN: begin
                    // 置信度与唯一性过滤
                    if ((best_cost <= COST_MAX) && (second_cost >= best_cost + UNIQ_MIN))
                        disp_line[mx[8:0]] <= best_d;
                    else
                        disp_line[mx[8:0]] <= 6'd0;

                    if (mx == IMG_W - 1'b1) begin
                        wx        <= 10'd0;
                        out_shift <= 256'd0;
                        st        <= S_WRITE_PX;
                    end else begin
                        mx <= mx + 1'b1;
                        st <= S_MATCH_ST;
                    end
                end

                // ---- 中值滤波 + 伪热力图查表 + 拼 256-bit 写 DDR ----
                S_WRITE_PX: begin
                    out_shift <= {heat_rgb565, out_shift[255:16]};
                    if (wx[3:0] == 4'd15) begin
                        wr_req  <= 1'b1;
                        wr_addr <= {wr_beat[25:0], 3'b000};
                        wr_data <= {heat_rgb565, out_shift[255:16]};
                        st      <= S_WR_DDR;
                    end else begin
                        wx <= wx + 1'b1;
                    end
                end

                S_WR_DDR: begin
                    if (wr_ack) begin
                        wr_req <= 1'b0;
                        if (wx == IMG_W - 1'b1) begin
                            if (y_out == IMG_H - 1'b1) begin
                                busy <= 1'b0;
                                done <= 1'b1;
                                st   <= S_IDLE;
                            end else begin
                                y_out <= y_out + 1'b1;
                                // 滚动三行窗口：top <- mid, mid <- bot
                                slot_top <= slot_mid;
                                slot_mid <= slot_bot;
                                if (y_out + 10'd2 < IMG_H) begin
                                    // 还需要预读 y_out + 2 到下一个槽
                                    slot_bot  <= next_slot3(slot_bot);
                                    load_slot <= next_slot3(slot_bot);
                                    y_load    <= y_out + 10'd2;
                                    load_side <= 1'b0;
                                    beat      <= 5'd0;
                                    st        <= S_RD_REQ;
                                end else begin
                                    // 最后一行（y_out+1 == IMG_H-1）：bot 复用当前 bot（边界重复）
                                    slot_bot <= slot_bot;
                                    cx       <= 10'd0;
                                    st       <= S_CENSUS;
                                end
                            end
                        end else begin
                            wx <= wx + 1'b1;
                            st <= S_WRITE_PX;
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
