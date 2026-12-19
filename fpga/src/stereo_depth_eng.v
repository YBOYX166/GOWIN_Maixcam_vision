// =====================================================================
// stereo_depth_eng —— 全 FPGA Census 3x3 + 5-tap 立体匹配 + 深度伪热力图
//   严格单写单同步读 BSRAM (9 块 512x8/6 BSRAM) + 100MHz 流水线优化：
//     1) S_M_SCAN: 5-tap 汉明距加法树与最小代价比较拆成 2 级流水（cur_cost_r）
//     2) S_WR_PX : BSRAM -> median3 -> filt_disp_r -> depth_colormap 拆成 2 级流水
//     3) 行地址 *25 改用移位相加，零乘法器
// =====================================================================
`timescale 1ns / 1ps

module stereo_depth_eng #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [5:0] COST_MAX   = 6'd16,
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

    reg [8:0] line_rd_addr;
    reg [7:0] la0_q, la1_q, la2_q, lb0_q, lb1_q, lb2_q;
    reg [8:0] ca_rd_addr, cb_rd_addr, dl_rd_addr;
    reg [7:0] ca_q, cb_q;
    reg [5:0] dl_q;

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
    localparam [3:0] S_IDLE       = 4'd0,
                     S_RD_REQ     = 4'd1,
                     S_RD_WAIT    = 4'd2,
                     S_UNPACK     = 4'd3,
                     S_CEN_PRIME  = 4'd4,
                     S_CEN_RUN    = 4'd5,
                     S_M_LA_INIT  = 4'd6,
                     S_M_LB_INIT  = 4'd7,
                     S_M_SCAN     = 4'd8,
                     S_M_SCAN_END = 4'd9,
                     S_M_FIN      = 4'd10,
                     S_WR_PRIME   = 4'd11,
                     S_WR_PX      = 4'd12,
                     S_WR_DDR     = 4'd13;

    reg [3:0]   st;
    reg [9:0]   y_out, y_load;
    reg [1:0]   load_slot, init_rows;
    reg         load_side;
    reg [4:0]   beat;
    reg [3:0]   upix;
    reg [255:0] beat_cap;
    reg [1:0]   slot_top, slot_mid, slot_bot;

    reg [7:0] at0, at1, am0, am1, ab0, ab1;
    reg [7:0] bt0, bt1, bm0, bm1, bb0, bb1;
    reg [9:0] cx;
    reg [1:0] prime_cnt;

    reg [7:0] win_a0, win_a1, win_a2, win_a3, win_a4;
    reg [7:0] win_b0, win_b1, win_b2, win_b3, win_b4;
    reg [9:0] mx;
    reg [2:0] sub_cnt;
    reg [6:0] d_cur;
    reg       pipe_v;
    reg [5:0] pipe_d;
    reg [5:0] cur_cost_r;
    reg [5:0] best_cost, second_cost, best_d;

    // 3-tap 中值滤波 + 查表流水线寄存器
    reg [5:0] dm0, dm1;
    reg [5:0] filt_disp_r;
    reg [9:0] wx;
    reg [255:0] out_shift;

    // RGB565 -> 8-bit 亮度
    wire [15:0] cur_rgb = beat_cap[{upix, 4'd0} +: 16];
    wire [7:0]  cur_lum = {2'b00, cur_rgb[15:11], 1'b0}
                        + {1'b0,  cur_rgb[10:5],  1'b0}
                        + {3'b000, cur_rgb[4:0]};

    // 行地址 * 25 移位相加（零乘法器）
    wire [28:0] yload_mul = (LINE_BEATS == 10'd25)
                            ? ({15'd0, y_load, 4'd0} + {16'd0, y_load, 3'd0} + {19'd0, y_load})
                            : ({19'd0, y_load} * {19'd0, LINE_BEATS});
    wire [28:0] yout_mul  = (LINE_BEATS == 10'd25)
                            ? ({15'd0, y_out, 4'd0} + {16'd0, y_out, 3'd0} + {19'd0, y_out})
                            : ({19'd0, y_out} * {19'd0, LINE_BEATS});
    wire [28:0] rd_base   = load_side ? rect_b_base : rect_a_base;
    wire [28:0] rd_beat   = rd_base + yload_mul + {24'd0, beat};
    wire [28:0] wr_beat   = depth_base + yout_mul + {23'd0, wx[9:4]};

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
        begin
            popcnt8 = v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
        end
    endfunction

    wire [5:0] cur_cost_w =
          {2'b00, popcnt8(win_a0 ^ win_b0)}
        + {2'b00, popcnt8(win_a1 ^ win_b1)}
        + {2'b00, popcnt8(win_a2 ^ win_b2)}
        + {2'b00, popcnt8(win_a3 ^ win_b3)}
        + {2'b00, popcnt8(win_a4 ^ win_b4)};

    function [5:0] median3;
        input [5:0] a, b, c;
        begin
            if ((a >= b && a <= c) || (a >= c && a <= b))      median3 = a;
            else if ((b >= a && b <= c) || (b >= c && b <= a)) median3 = b;
            else                                               median3 = c;
        end
    endfunction

    wire [5:0]  filt_disp_w = median3(dm0, dm1, dl_q);
    wire [15:0] heat_rgb565;
    depth_colormap u_cmap (
        .disp   (filt_disp_r),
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
            pipe_v <= 1'b0; pipe_d <= 6'd0; cur_cost_r <= 6'd63;
            best_cost <= 6'd63; second_cost <= 6'd63; best_d <= 6'd0;
            dm0 <= 6'd0; dm1 <= 6'd0; filt_disp_r <= 6'd0;
            wx <= 10'd0; out_shift <= 256'd0;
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

                S_CEN_PRIME: begin
                    if (prime_cnt == 2'd0) begin
                        line_rd_addr <= 9'd1;
                        prime_cnt    <= 2'd1;
                    end else begin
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

                S_CEN_RUN: begin
                    cen_we      <= 1'b1;
                    cen_wr_addr <= cx[8:0];
                    cen_wr_a    <= census_a_w;
                    cen_wr_b    <= census_b_w;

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
                        line_rd_addr <= (cx + 10'd3 >= IMG_W) ? (IMG_W[8:0] - 9'd1) : (cx[8:0] + 9'd3);
                    end
                end

                S_M_LA_INIT: begin
                    if (mx < 10'd2 || mx >= IMG_W - 10'd2) begin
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
                                pipe_v      <= 1'b0;
                                cb_rd_addr  <= mx[8:0] + 9'd2;
                                st          <= S_M_LB_INIT;
                            end
                        endcase
                    end
                end

                S_M_LB_INIT: begin
                    case (sub_cnt)
                        3'd0: begin cb_rd_addr <= mx[8:0] + 9'd1; sub_cnt <= 3'd1; end
                        3'd1: begin cb_rd_addr <= mx[8:0];        win_b4 <= cb_q; sub_cnt <= 3'd2; end
                        3'd2: begin cb_rd_addr <= mx[8:0] - 9'd1; win_b3 <= cb_q; sub_cnt <= 3'd3; end
                        3'd3: begin cb_rd_addr <= mx[8:0] - 9'd2; win_b2 <= cb_q; sub_cnt <= 3'd4; end
                        3'd4: begin
                            cb_rd_addr <= (mx >= 10'd3) ? (mx[8:0] - 9'd3) : 9'd0;
                            win_b1     <= cb_q;
                            sub_cnt    <= 3'd5;
                        end
                        default: begin
                            win_b0     <= cb_q;
                            d_cur      <= 7'd0;
                            pipe_v     <= 1'b0;
                            cb_rd_addr <= (mx >= 10'd4) ? (mx[8:0] - 9'd4) : 9'd0;
                            st         <= S_M_SCAN;
                        end
                    endcase
                end

                // Stage 1: 打拍保存 cur_cost_w；Stage 2: 用上一拍的 cur_cost_r 更新 best/second
                S_M_SCAN: begin
                    cur_cost_r <= cur_cost_w;
                    pipe_d     <= d_cur[5:0];
                    pipe_v     <= (mx >= {3'd0, d_cur} + 10'd2);

                    if (pipe_v) begin
                        if (cur_cost_r < best_cost) begin
                            second_cost <= best_cost;
                            best_cost   <= cur_cost_r;
                            best_d      <= pipe_d;
                        end else if (cur_cost_r < second_cost) begin
                            second_cost <= cur_cost_r;
                        end
                    end

                    win_b4 <= win_b3;
                    win_b3 <= win_b2;
                    win_b2 <= win_b1;
                    win_b1 <= win_b0;
                    win_b0 <= cb_q;

                    if (d_cur == 7'd63 || mx <= {3'd0, d_cur} + 10'd2) begin
                        st <= S_M_SCAN_END;
                    end else begin
                        d_cur <= d_cur + 1'b1;
                        cb_rd_addr <= (mx >= {3'd0, d_cur} + 10'd5) ? (mx[8:0] - {2'd0, d_cur} - 9'd5) : 9'd0;
                    end
                end

                // 排空最后 1 拍流水线
                S_M_SCAN_END: begin
                    if (pipe_v) begin
                        if (cur_cost_r < best_cost) begin
                            second_cost <= best_cost;
                            best_cost   <= cur_cost_r;
                            best_d      <= pipe_d;
                        end else if (cur_cost_r < second_cost) begin
                            second_cost <= cur_cost_r;
                        end
                    end
                    pipe_v <= 1'b0;
                    st     <= S_M_FIN;
                end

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

                // 预填 3-tap 中值滤波 + 1 拍 filt_disp_r 流水
                S_WR_PRIME: begin
                    if (prime_cnt == 2'd0) begin
                        dl_rd_addr <= 9'd1;
                        prime_cnt  <= 2'd1;
                    end else if (prime_cnt == 2'd1) begin
                        dm0        <= dl_q;
                        dm1        <= dl_q;
                        dl_rd_addr <= 9'd2;
                        prime_cnt  <= 2'd2;
                    end else begin
                        // 此时 dl_q = disp_line[1], dm0=dm1=disp_line[0]，打拍得到 wx=0 的 filt_disp_r
                        filt_disp_r <= filt_disp_w;
                        dm0         <= dm1;
                        dm1         <= dl_q;
                        dl_rd_addr  <= 9'd3;
                        wx          <= 10'd0;
                        out_shift   <= 256'd0;
                        st          <= S_WR_PX;
                    end
                end

                // filt_disp_r -> depth_colormap -> out_shift 与下一像素 median3 并行流水
                S_WR_PX: begin
                    out_shift <= {heat_rgb565, out_shift[255:16]};

                    if (wx[3:0] == 4'd15) begin
                        wr_req  <= 1'b1;
                        wr_addr <= {wr_beat[25:0], 3'b000};
                        wr_data <= {heat_rgb565, out_shift[255:16]};
                        st      <= S_WR_DDR;
                    end else begin
                        filt_disp_r <= filt_disp_w;
                        dm0         <= dm1;
                        dm1         <= dl_q;
                        wx          <= wx + 1'b1;
                        dl_rd_addr  <= (wx + 10'd4 >= IMG_W) ? (IMG_W[8:0] - 9'd1) : (wx[8:0] + 9'd4);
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
                            filt_disp_r <= filt_disp_w;
                            dm0         <= dm1;
                            dm1         <= dl_q;
                            wx          <= wx + 1'b1;
                            dl_rd_addr  <= (wx + 10'd4 >= IMG_W) ? (IMG_W[8:0] - 9'd1) : (wx[8:0] + 9'd4);
                            st          <= S_WR_PX;
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
