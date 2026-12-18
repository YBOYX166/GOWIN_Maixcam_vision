// =====================================================================
// stereo_depth_eng —— 全 FPGA 端 Census 立体匹配 + 深度伪热力图引擎
//   【低资源/快布线架构】：
//     - 所有 512 深度行缓冲（la0..2, lb0..2, cen_a, cen_b, disp_line）均严格采用
//       单写口 + 单同步读口，100% 推理为 BSRAM（共 ~9 块），彻底消除巨型 MUX；
//     - 3x3 Census 与 3-tap 中值滤波均用 2 级寄存器滑窗完成；
//     - 5-tap 水平 Census 汉明聚合利用“相邻视差共享 4 像素”特性，每拍仅从 cen_b
//       同步读 1 字节移入 5 字节滑窗寄存器，单路流水线扫完 64 级视差，
//       LUT 极省、100 MHz 轻松收敛、PnR 几十秒完成。
// =====================================================================
`timescale 1ns / 1ps

module stereo_depth_eng #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [5:0] COST_MAX   = 6'd18,
    parameter [5:0] UNIQ_MIN   = 6'd1
)(
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [28:0]  rect_a_base,
    input  wire [28:0]  rect_b_base,
    input  wire [28:0]  depth_base,

    output reg          busy,
    output reg          done,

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
    // ---------------- 严格单口同步读 BSRAM 阵列 ----------------
    (* syn_ramstyle = "block_ram" *) reg [7:0] la0 [0:511];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la1 [0:511];
    (* syn_ramstyle = "block_ram" *) reg [7:0] la2 [0:511];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb0 [0:511];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb1 [0:511];
    (* syn_ramstyle = "block_ram" *) reg [7:0] lb2 [0:511];

    (* syn_ramstyle = "block_ram" *) reg [7:0] cen_a [0:511];
    (* syn_ramstyle = "block_ram" *) reg [7:0] cen_b [0:511];
    (* syn_ramstyle = "block_ram" *) reg [5:0] disp_line [0:511];

    // 同步读输出寄存器
    reg [8:0] line_rd_addr;
    reg [7:0] la0_q, la1_q, la2_q, lb0_q, lb1_q, lb2_q;
    reg [8:0] ca_rd_addr, cb_rd_addr, dl_rd_addr;
    reg [7:0] ca_q, cb_q;
    reg [5:0] dl_q;

    // 写使能与写数据
    reg       line_we_a0, line_we_a1, line_we_a2;
    reg       line_we_b0, line_we_b1, line_we_b2;
    reg [8:0] line_wr_addr;
    reg [7:0] line_wr_data;

    reg       cen_we;
    reg [8:0] cen_wr_addr;
    reg [7:0] cen_wr_a, cen_wr_b;

    reg       dl_we;
    reg [8:0] dl_wr_addr;
    reg [5:0] dl_wr_data;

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

        if (cen_we) begin
            cen_a[cen_wr_addr] <= cen_wr_a;
            cen_b[cen_wr_addr] <= cen_wr_b;
        end
        ca_q <= cen_a[ca_rd_addr];
        cb_q <= cen_b[cb_rd_addr];

        if (dl_we) disp_line[dl_wr_addr] <= dl_wr_data;
        dl_q <= disp_line[dl_rd_addr];
    end

    // ---------------- 状态机 ----------------
    localparam [3:0] S_IDLE      = 4'd0,
                     S_RD_REQ    = 4'd1,
                     S_RD_WAIT   = 4'd2,
                     S_UNPACK    = 4'd3,
                     S_CEN_PRIME = 4'd4,
                     S_CEN_RUN   = 4'd5,
                     S_M_LA_INIT = 4'd6,
                     S_M_LB_INIT = 4'd7,
                     S_M_SCAN    = 4'd8,
                     S_M_FIN     = 4'd9,
                     S_WR_PRIME  = 4'd10,
                     S_WR_PX     = 4'd11,
                     S_WR_DDR    = 4'd12;

    reg [3:0]   st;
    reg [9:0]   y_out, y_load;
    reg [1:0]   load_slot, init_rows;
    reg         load_side;
    reg [4:0]   beat;
    reg [3:0]   upix;
    reg [255:0] beat_cap;
    reg [1:0]   slot_top, slot_mid, slot_bot;

    // 3x3 滑窗寄存器（t=top, m=mid, b=bot; 0=left, 1=center, 2=right）
    reg [7:0] at0, at1, am0, am1, ab0, ab1;
    reg [7:0] bt0, bt1, bm0, bm1, bb0, bb1;
    reg [9:0] cx;
    reg [1:0] prime_cnt;

    // 5-tap 水平 Census 滑窗寄存器（win_a 存 [mx-2..mx+2]，win_b 随 d 递增左移滑入）
    reg [7:0] win_a0, win_a1, win_a2, win_a3, win_a4;
    reg [7:0] win_b0, win_b1, win_b2, win_b3, win_b4;
    reg [9:0] mx;
    reg [2:0] sub_cnt;
    reg [6:0] d_cur;         // 当前视差 0..63
    reg [5:0] best_cost, second_cost, best_d;

    // 3-tap 中值滤波滑窗寄存器
    reg [5:0] dm0, dm1;
    reg [9:0] wx;
    reg [255:0] out_shift;

    // RGB565 -> 8-bit 亮度
    wire [15:0] cur_rgb = beat_cap[{upix, 4'd0} +: 16];
    wire [7:0]  cur_lum = {2'b00, cur_rgb[15:11], 1'b0}
                        + {1'b0,  cur_rgb[10:5],  1'b0}
                        + {3'b000, cur_rgb[4:0]};

    wire [28:0] rd_base = load_side ? rect_b_base : rect_a_base;
    wire [28:0] rd_beat = rd_base + ({19'd0, y_load} * {19'd0, LINE_BEATS}) + {24'd0, beat};
    wire [28:0] wr_beat = depth_base + ({19'd0, y_out} * {19'd0, LINE_BEATS}) + {23'd0, wx[9:4]};

    // 当前同步读出的三行像素（top/mid/bot）
    wire [7:0] at2 = (slot_top == 2'd0) ? la0_q : (slot_top == 2'd1) ? la1_q : la2_q;
    wire [7:0] am2 = (slot_mid == 2'd0) ? la0_q : (slot_mid == 2'd1) ? la1_q : la2_q;
    wire [7:0] ab2 = (slot_bot == 2'd0) ? la0_q : (slot_bot == 2'd1) ? la1_q : la2_q;

    wire [7:0] bt2 = (slot_top == 2'd0) ? lb0_q : (slot_top == 2'd1) ? lb1_q : lb2_q;
    wire [7:0] bm2 = (slot_mid == 2'd0) ? lb0_q : (slot_mid == 2'd1) ? lb1_q : lb2_q;
    wire [7:0] bb2 = (slot_bot == 2'd0) ? lb0_q : (slot_bot == 2'd1) ? lb1_q : lb2_q;

    // 3x3 Census 组合计算（基于滑窗中心 am1 / bm1）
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

    // 8-bit 汉明距离
    function [3:0] popcnt8;
        input [7:0] v;
        begin
            popcnt8 = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
        end
    endfunction

    // 唯一一套 5-tap 汉明加法树（极省 LUT！）
    wire [5:0] cur_cost =
          {2'b00, popcnt8(win_a0 ^ win_b0)}
        + {2'b00, popcnt8(win_a1 ^ win_b1)}
        + {2'b00, popcnt8(win_a2 ^ win_b2)}
        + {2'b00, popcnt8(win_a3 ^ win_b3)}
        + {2'b00, popcnt8(win_a4 ^ win_b4)};

    // 3-tap 中值滤波（基于 dm0, dm1, dl_q）
    function [5:0] median3;
        input [5:0] a, b, c;
        begin
            if ((a >= b && a <= c) || (a >= c && a <= b))      median3 = a;
            else if ((b >= a && b <= c) || (b >= c && b <= a)) median3 = b;
            else                                               median3 = c;
        end
    endfunction

    wire [5:0]  filt_disp = median3(dm0, dm1, dl_q);
    wire [15:0] heat_rgb565;
    depth_colormap u_cmap (
        .disp   (filt_disp),
        .rgb565 (heat_rgb565)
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
            busy <= 1'b0; done <= 1'b0;
            rd_req <= 1'b0; rd_addr <= 29'd0;
            wr_req <= 1'b0; wr_addr <= 29'd0; wr_data <= 256'd0;
            y_out <= 10'd0; y_load <= 10'd0;
            load_slot <= 2'd0; init_rows <= 2'd0; load_side <= 1'b0;
            beat <= 5'd0; upix <= 4'd0; beat_cap <= 256'd0;
            slot_top <= 2'd0; slot_mid <= 2'd0; slot_bot <= 2'd1;
            line_rd_addr <= 9'd0; ca_rd_addr <= 9'd0; cb_rd_addr <= 9'd0; dl_rd_addr <= 9'd0;
            line_we_a0 <= 1'b0; line_we_a1 <= 1'b0; line_we_a2 <= 1'b0;
            line_we_b0 <= 1'b0; line_we_b1 <= 1'b0; line_we_b2 <= 1'b0;
            line_wr_addr <= 9'd0; line_wr_data <= 8'd0;
            cen_we <= 1'b0; cen_wr_addr <= 9'd0; cen_wr_a <= 8'd0; cen_wr_b <= 8'd0;
            dl_we <= 1'b0; dl_wr_addr <= 9'd0; dl_wr_data <= 6'd0;
            at0 <= 8'd0; at1 <= 8'd0; am0 <= 8'd0; am1 <= 8'd0; ab0 <= 8'd0; ab1 <= 8'd0;
            bt0 <= 8'd0; bt1 <= 8'd0; bm0 <= 8'd0; bm1 <= 8'd0; bb0 <= 8'd0; bb1 <= 8'd0;
            cx <= 10'd0; prime_cnt <= 2'd0;
            win_a0 <= 8'd0; win_a1 <= 8'd0; win_a2 <= 8'd0; win_a3 <= 8'd0; win_a4 <= 8'd0;
            win_b0 <= 8'd0; win_b1 <= 8'd0; win_b2 <= 8'd0; win_b3 <= 8'd0; win_b4 <= 8'd0;
            mx <= 10'd0; sub_cnt <= 3'd0; d_cur <= 7'd0;
            best_cost <= 6'd63; second_cost <= 6'd63; best_d <= 6'd0;
            dm0 <= 6'd0; dm1 <= 6'd0; wx <= 10'd0; out_shift <= 256'd0;
        end else begin
            done       <= 1'b0;
            line_we_a0 <= 1'b0; line_we_a1 <= 1'b0; line_we_a2 <= 1'b0;
            line_we_b0 <= 1'b0; line_we_b1 <= 1'b0; line_we_b2 <= 1'b0;
            cen_we     <= 1'b0;
            dl_we      <= 1'b0;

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
                    line_wr_addr <= {beat, upix};
                    line_wr_data <= cur_lum;
                    if (!load_side) begin
                        line_we_a0 <= (load_slot == 2'd0);
                        line_we_a1 <= (load_slot == 2'd1);
                        line_we_a2 <= (load_slot == 2'd2);
                    end else begin
                        line_we_b0 <= (load_slot == 2'd0);
                        line_we_b1 <= (load_slot == 2'd1);
                        line_we_b2 <= (load_slot == 2'd2);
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
                                    line_rd_addr <= 9'd0;
                                    prime_cnt    <= 2'd0;
                                    cx           <= 10'd0;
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

                // ---- 预填 3x3 Census 滑窗（同步读 2 拍） ----
                S_CEN_PRIME: begin
                    if (prime_cnt == 2'd0) begin
                        // 第 0 拍：等待 addr=0 的读数据，同时发出 addr=1
                        line_rd_addr <= 9'd1;
                        prime_cnt    <= 2'd1;
                    end else begin
                        // 第 1 拍：addr=0 的数据已在 la*_q，复制给左边界和中心；发 addr=2
                        at0 <= at2; at1 <= at2;
                        am0 <= am2; am1 <= am2;
                        ab0 <= ab2; ab1 <= ab2;
                        bt0 <= bt2; bt1 <= bt2;
                        bm0 <= bm2; bm1 <= bm2;
                        bb0 <= bb2; bb1 <= bb2;
                        line_rd_addr <= 9'd2;
                        cx           <= 10'd0;
                        st           <= S_CEN_RUN;
                    end
                end

                // ---- 流水线计算整行 3x3 Census（每拍 1 像素） ----
                S_CEN_RUN: begin
                    cen_we      <= 1'b1;
                    cen_wr_addr <= cx[8:0];
                    cen_wr_a    <= census_a_w;
                    cen_wr_b    <= census_b_w;

                    // 滑窗推进
                    at0 <= at1; at1 <= at2;
                    am0 <= am1; am1 <= am2;
                    ab0 <= ab1; ab1 <= ab2;
                    bt0 <= bt1; bt1 <= bt2;
                    bm0 <= bm1; bm1 <= bm2;
                    bb0 <= bb1; bb1 <= bb2;

                    if (cx == IMG_W - 1'b1) begin
                        mx      <= 10'd0;
                        sub_cnt <= 3'd0;
                        st      <= S_M_LA_INIT;
                    end else begin
                        cx <= cx + 1'b1;
                        // 下一拍需要读取 cx + 3（夹在 IMG_W-1）
                        line_rd_addr <= (cx + 10'd3 >= IMG_W) ? (IMG_W[8:0] - 9'd1) : (cx[8:0] + 9'd3);
                    end
                end

                // ---- 加载左图 5-tap 窗口 win_a[0..4] = cen_a[mx-2..mx+2] ----
                S_M_LA_INIT: begin
                    if (mx < 10'd2 || mx >= IMG_W - 10'd2) begin
                        // 边界 2 列直接写 0
                        dl_we      <= 1'b1;
                        dl_wr_addr <= mx[8:0];
                        dl_wr_data <= 6'd0;
                        if (mx == IMG_W - 1'b1) begin
                            dl_rd_addr <= 9'd0;
                            prime_cnt  <= 2'd0;
                            st         <= S_WR_PRIME;
                        end else begin
                            mx <= mx + 1'b1;
                        end
                    end else begin
                        // 用 6 拍顺序同步读 cen_a[mx-2 .. mx+2] 进 win_a0..4
                        case (sub_cnt)
                            3'd0: begin ca_rd_addr <= mx[8:0] - 9'd2; sub_cnt <= 3'd1; end
                            3'd1: begin ca_rd_addr <= mx[8:0] - 9'd1; win_a0 <= ca_q; sub_cnt <= 3'd2; end
                            3'd2: begin ca_rd_addr <= mx[8:0];        win_a1 <= ca_q; sub_cnt <= 3'd3; end
                            3'd3: begin ca_rd_addr <= mx[8:0] + 9'd1; win_a2 <= ca_q; sub_cnt <= 3'd4; end
                            3'd4: begin ca_rd_addr <= mx[8:0] + 9'd2; win_a3 <= ca_q; sub_cnt <= 3'd5; end
                            default: begin
                                win_a4      <= ca_q;
                                sub_cnt     <= 3'd0;
                                best_cost   <= 6'd63;
                                second_cost <= 6'd63;
                                best_d      <= 6'd0;
                                d_cur       <= 7'd0;
                                // 预载右图初始窗口 d=0: cen_b[mx+2 .. mx-2]（倒序滑入，方便 d++ 时直接左移）
                                cb_rd_addr  <= mx[8:0] + 9'd2;
                                st          <= S_M_LB_INIT;
                            end
                        endcase
                    end
                end

                // ---- 预载 d=0 对应的右图 5-tap 窗口 win_b[0..4] = cen_b[mx-2..mx+2] ----
                S_M_LB_INIT: begin
                    case (sub_cnt)
                        3'd0: begin cb_rd_addr <= mx[8:0] + 9'd1; sub_cnt <= 3'd1; end
                        3'd1: begin cb_rd_addr <= mx[8:0];        win_b4 <= cb_q; sub_cnt <= 3'd2; end
                        3'd2: begin cb_rd_addr <= mx[8:0] - 9'd1; win_b3 <= cb_q; sub_cnt <= 3'd3; end
                        3'd3: begin cb_rd_addr <= mx[8:0] - 9'd2; win_b2 <= cb_q; sub_cnt <= 3'd4; end
                        3'd4: begin
                            // 同时提前发起 d=1 所需的新字节 cen_b[mx - 3]
                            cb_rd_addr <= (mx >= 10'd3) ? (mx[8:0] - 9'd3) : 9'd0;
                            win_b1     <= cb_q;
                            sub_cnt    <= 3'd5;
                        end
                        default: begin
                            win_b0  <= cb_q;
                            d_cur   <= 7'd0;
                            // 提前发起 d=2 所需的新字节 cen_b[mx - 4]
                            cb_rd_addr <= (mx >= 10'd4) ? (mx[8:0] - 9'd4) : 9'd0;
                            st      <= S_M_SCAN;
                        end
                    endcase
                end

                // ---- 每拍评估 1 个视差 d，同时右移滑入 d+1 的新字节（仅 1 个 BSRAM 读口！） ----
                S_M_SCAN: begin
                    // 仅当 mx - d_cur >= 2 时有效
                    if (mx >= {3'd0, d_cur} + 10'd2) begin
                        if (cur_cost < best_cost) begin
                            second_cost <= best_cost;
                            best_cost   <= cur_cost;
                            best_d      <= d_cur[5:0];
                        end else if (cur_cost < second_cost) begin
                            second_cost <= cur_cost;
                        end
                    end

                    // 滑窗推进到 d_cur + 1：win_b4<-win_b3<-win_b2<-win_b1<-win_b0<-cb_q
                    win_b4 <= win_b3;
                    win_b3 <= win_b2;
                    win_b2 <= win_b1;
                    win_b1 <= win_b0;
                    win_b0 <= cb_q;

                    if (d_cur == 7'd63 || mx <= {3'd0, d_cur} + 10'd2) begin
                        st <= S_M_FIN;
                    end else begin
                        d_cur <= d_cur + 1'b1;
                        // 预取 d_cur + 3 所需像素 cen_b[mx - 2 - (d_cur + 2)] = cen_b[mx - d_cur - 4]
                        cb_rd_addr <= (mx >= {3'd0, d_cur} + 10'd5) ? (mx[8:0] - {2'd0, d_cur} - 9'd5) : 9'd0;
                    end
                end

                // ---- 写入当前像素视差，转下一个 mx ----
                S_M_FIN: begin
                    dl_we      <= 1'b1;
                    dl_wr_addr <= mx[8:0];
                    if ((best_cost <= COST_MAX) && (second_cost >= best_cost + UNIQ_MIN))
                        dl_wr_data <= best_d;
                    else
                        dl_wr_data <= 6'd0;

                    if (mx == IMG_W - 1'b1) begin
                        dl_rd_addr <= 9'd0;
                        prime_cnt  <= 2'd0;
                        st         <= S_WR_PRIME;
                    end else begin
                        mx      <= mx + 1'b1;
                        sub_cnt <= 3'd0;
                        st      <= S_M_LA_INIT;
                    end
                end

                // ---- 预填 3-tap 中值滤波滑窗 ----
                S_WR_PRIME: begin
                    if (prime_cnt == 2'd0) begin
                        dl_rd_addr <= 9'd1;
                        prime_cnt  <= 2'd1;
                    end else begin
                        dm0        <= dl_q;
                        dm1        <= dl_q;
                        dl_rd_addr <= 9'd2;
                        wx         <= 10'd0;
                        out_shift  <= 256'd0;
                        st         <= S_WR_PX;
                    end
                end

                // ---- 中值滤波 + 伪热力图查表 + 拼 256-bit 写 DDR ----
                S_WR_PX: begin
                    out_shift <= {heat_rgb565, out_shift[255:16]};
                    dm0       <= dm1;
                    dm1       <= dl_q;

                    if (wx[3:0] == 4'd15) begin
                        wr_req  <= 1'b1;
                        wr_addr <= {wr_beat[25:0], 3'b000};
                        wr_data <= {heat_rgb565, out_shift[255:16]};
                        st      <= S_WR_DDR;
                    end else begin
                        wx         <= wx + 1'b1;
                        dl_rd_addr <= (wx + 10'd3 >= IMG_W) ? (IMG_W[8:0] - 9'd1) : (wx[8:0] + 9'd3);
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
                                    line_rd_addr <= 9'd0;
                                    prime_cnt    <= 2'd0;
                                    cx           <= 10'd0;
                                    st           <= S_CEN_PRIME;
                                end
                            end
                        end else begin
                            wx         <= wx + 1'b1;
                            dl_rd_addr <= (wx + 10'd3 >= IMG_W) ? (IMG_W[8:0] - 9'd1) : (wx[8:0] + 9'd3);
                            st         <= S_WR_PX;
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
