// =====================================================================
// auto_epipolar_cal —— 全 FPGA 自动基线/极线垂直偏移与滚转微调引擎
//   针对 10-50cm 近距离 + 双相机自动曝光差异全面重构：
//     1) 2x 水平盒式降采样 (200 列) + 水平梯度 (lum[x] - lum[x-1])，彻底免疫曝光/亮度差；
//     2) 宽视差搜索 dx_half = 8..104（对应全分辨 16..208 px，覆盖 14cm..1.9m）；
//     3) 宽竖直搜索 dy = -16..+16 px（单帧可捕获 ±16 行错位，累计 ±32 行）；
//     4) 左右双采样带均位于左半视场 (x_full = 24..183)，确保近距大视差下仍在 B 画面内；
//     5) 严格单写单同步读 BSRAM + 零乘法器，100MHz 零违例。
// =====================================================================
`timescale 1ns / 1ps

module auto_epipolar_cal #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [9:0] Y_START    = 10'd120,
    parameter [9:0] Y_STEP     = 10'd60,
    parameter [3:0] NUM_ROWS   = 4'd5,
    // 以下水平参数均以 2x 降采样半分辨率列为单位 (0..199)
    parameter [8:0] LEFT_X0_H  = 9'd12,   // x_full = 24..103
    parameter [8:0] RIGHT_X0_H = 9'd52,   // x_full = 104..183
    parameter [7:0] PATCH_W_H  = 8'd40,   // 40 half-px = 80 full-px
    parameter [7:0] DX_MIN_H   = 8'd8,    // dx_full = 16 px
    parameter [7:0] DX_MAX_H   = 8'd104,  // dx_full = 208 px (14cm @ B=61mm, 9.5cm @ B=39mm)
    parameter signed [5:0] MAX_DY = 6'sd16
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               recal_req,
    input  wire [28:0]        rect_a_base,
    input  wire [28:0]        rect_b_base,

    output reg                rd_req,
    output reg  [28:0]        rd_addr,
    input  wire [255:0]       rd_data,
    input  wire               rd_valid,
    input  wire               rd_ack,

    output reg                busy,
    output reg                done,
    output reg  signed [19:0] cal_dy_q12,
    output reg  signed [15:0] cal_droll_q12,
    output reg  signed [4:0]  last_dy_left,
    output reg  signed [4:0]  last_dy_right,
    output reg                cal_locked
);
    localparam signed [19:0] DY_LIMIT    = 20'sd131072; // ±32 px
    localparam signed [15:0] DROLL_LIMIT = 16'sd400;    // ±5.6 deg
    localparam [5:0]         DY_LAST_IDX = 6'd32;       // 2 * 16

    // 严格单口同步读 BSRAM（存有符号 8-bit 水平梯度）
    (* syn_ramstyle = "block_ram" *) reg [7:0] grad_a [0:255];
    (* syn_ramstyle = "block_ram" *) reg [7:0] grad_b [0:255];

    reg       we_a, we_b;
    reg [7:0] waddr_ab;
    reg [7:0] wdata_ab;
    reg [7:0] raddr_a, raddr_b;
    reg [7:0] ga_q, gb_q;

    always @(posedge clk) begin
        if (we_a) grad_a[waddr_ab] <= wdata_ab;
        if (we_b) grad_b[waddr_ab] <= wdata_ab;
        ga_q <= grad_a[raddr_a];
        gb_q <= grad_b[raddr_b];
    end

    reg [23:0] score_l [0:32];
    reg [23:0] score_r [0:32];

    localparam [3:0] S_IDLE      = 4'd0,
                     S_CLR       = 4'd1,
                     S_RD_A      = 4'd2,
                     S_RD_A_W    = 4'd3,
                     S_UNP_A     = 4'd4,
                     S_PREP_B    = 4'd5,
                     S_RD_B      = 4'd6,
                     S_RD_B_W    = 4'd7,
                     S_UNP_B     = 4'd8,
                     S_EVAL_INIT = 4'd9,
                     S_EVAL_PIPE = 4'd10,
                     S_EVAL_ACC  = 4'd11,
                     S_EVAL_UPD  = 4'd12,
                     S_FIND_BEST = 4'd13,
                     S_APPLY     = 4'd14;

    reg [3:0]   st;
    reg [3:0]   row_idx;
    reg [5:0]   dy_idx;
    reg [9:0]   cur_y_a_r, cur_y_b_r;
    reg [4:0]   beat;
    reg [3:0]   upix;
    reg [255:0] beat_cap;
    reg [7:0]   lum_even, prev_avg;

    reg        zone;
    reg [7:0]  dx, px;
    reg [15:0] cur_sad, best_dx_sad;

    reg [5:0]  best_idx_l, best_idx_r;
    reg [23:0] best_val_l, best_val_r;
    reg [1:0]  lock_cnt;

    wire signed [10:0] dy_signed = $signed({5'd0, dy_idx}) - $signed({5'd0, MAX_DY});
    wire signed [10:0] cur_y_b_s = $signed({1'b0, cur_y_a_r}) + dy_signed;
    wire [9:0] cur_y_b_w = (cur_y_b_s < 11'sd0) ? 10'd0 :
                           (cur_y_b_s >= $signed({1'b0, IMG_H})) ? (IMG_H - 1'b1) :
                           cur_y_b_s[9:0];

    wire [28:0] ya_mul = (LINE_BEATS == 10'd25)
                         ? ({15'd0, cur_y_a_r, 4'd0} + {16'd0, cur_y_a_r, 3'd0} + {19'd0, cur_y_a_r})
                         : ({19'd0, cur_y_a_r} * {19'd0, LINE_BEATS});
    wire [28:0] yb_mul = (LINE_BEATS == 10'd25)
                         ? ({15'd0, cur_y_b_r, 4'd0} + {16'd0, cur_y_b_r, 3'd0} + {19'd0, cur_y_b_r})
                         : ({19'd0, cur_y_b_r} * {19'd0, LINE_BEATS});
    wire [28:0] beat_addr_a = rect_a_base + ya_mul + {24'd0, beat};
    wire [28:0] beat_addr_b = rect_b_base + yb_mul + {24'd0, beat};

    wire [15:0] cur_rgb = beat_cap[15:0];
    wire [7:0]  cur_lum = {2'b00, cur_rgb[15:11], 1'b0}
                        + {1'b0,  cur_rgb[10:5],  1'b0}
                        + {3'b000, cur_rgb[4:0]};
    wire [8:0]  pair_sum = {1'b0, lum_even} + {1'b0, cur_lum};
    wire [7:0]  cur_avg  = pair_sum[8:1];
    // 水平梯度编码为无符号偏移码 128 + (cur_avg - prev_avg)/2，0..255，完全免疫直流亮度差
    wire signed [8:0] grad_diff = $signed({1'b0, cur_avg}) - $signed({1'b0, prev_avg});
    wire [7:0]        grad_u8   = 8'd128 + grad_diff[8:1];

    wire [7:0] base_x   = zone ? RIGHT_X0_H[7:0] : LEFT_X0_H[7:0];
    wire [7:0] abs_diff = (ga_q >= gb_q) ? (ga_q - gb_q) : (gb_q - ga_q);

    wire signed [5:0] dy_l_s     = $signed({1'b0, best_idx_l}) - MAX_DY;
    wire signed [5:0] dy_r_s     = $signed({1'b0, best_idx_r}) - MAX_DY;
    wire signed [6:0] err_dy_sum = $signed(dy_l_s) + $signed(dy_r_s);
    wire signed [6:0] err_slope  = $signed(dy_r_s) - $signed(dy_l_s);

    // 0.5x 阻尼步长：err_dy_sum = dy_l + dy_r -> avg_dy * 0.5 = err_dy_sum * 1024 (Q12)
    wire signed [19:0] step_dy =
        (err_dy_sum >= 7'sd2 || err_dy_sum <= -7'sd2) ? $signed({{3{err_dy_sum[6]}}, err_dy_sum, 10'd0}) :
        (err_dy_sum == 7'sd1)                         ? 20'sd2048 :
        (err_dy_sum == -7'sd1)                        ? -20'sd2048 : 20'sd0;

    // 仅在粗竖直偏移收敛到 ±4px 内后才微调滚转，阻尼系数 8 Q12/px，防止单帧异常引入伪倾角
    wire               roll_en     = (dy_l_s >= -6'sd4 && dy_l_s <= 6'sd4 &&
                                      dy_r_s >= -6'sd4 && dy_r_s <= 6'sd4);
    wire signed [15:0] err_slope16 = {{9{err_slope[6]}}, err_slope};
    wire signed [15:0] step_droll  = roll_en ? (err_slope16 <<< 3) : 16'sd0;

    wire signed [20:0] next_dy_raw    = $signed(cal_dy_q12) + $signed(step_dy);
    wire signed [16:0] next_droll_raw = $signed(cal_droll_q12) + $signed(step_droll);

    // 限幅输出到 5-bit 有符号端口供 OSD/调试
    wire signed [4:0] dy_l_clamp = (dy_l_s > 6'sd15) ? 5'sd15 : (dy_l_s < -6'sd15) ? -5'sd15 : dy_l_s[4:0];
    wire signed [4:0] dy_r_clamp = (dy_r_s > 6'sd15) ? 5'sd15 : (dy_r_s < -6'sd15) ? -5'sd15 : dy_r_s[4:0];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE;
            rd_req <= 1'b0; rd_addr <= 29'd0;
            busy <= 1'b0; done <= 1'b0;
            we_a <= 1'b0; we_b <= 1'b0; waddr_ab <= 8'd0; wdata_ab <= 8'd128;
            raddr_a <= 8'd0; raddr_b <= 8'd0;
            cal_dy_q12 <= 20'sd0; cal_droll_q12 <= 16'sd0;
            last_dy_left <= 5'sd0; last_dy_right <= 5'sd0;
            cal_locked <= 1'b0; lock_cnt <= 2'd0;
            row_idx <= 4'd0; dy_idx <= 6'd0;
            cur_y_a_r <= Y_START; cur_y_b_r <= Y_START;
            beat <= 5'd0; upix <= 4'd0;
            beat_cap <= 256'd0;
            lum_even <= 8'd0; prev_avg <= 8'd0;
            zone <= 1'b0; dx <= DX_MIN_H; px <= 8'd0;
            cur_sad <= 16'd0; best_dx_sad <= 16'hFFFF;
            best_idx_l <= 6'd16; best_idx_r <= 6'd16;
            best_val_l <= 24'hFFFFFF; best_val_r <= 24'hFFFFFF;
        end else begin
            done <= 1'b0;
            we_a <= 1'b0;
            we_b <= 1'b0;

            if (recal_req) begin
                cal_locked <= 1'b0;
                lock_cnt   <= 2'd0;
            end

            case (st)
                S_IDLE: begin
                    rd_req <= 1'b0;
                    if (start) begin
                        busy      <= 1'b1;
                        dy_idx    <= 6'd0;
                        row_idx   <= 4'd0;
                        cur_y_a_r <= Y_START;
                        st        <= S_CLR;
                    end
                end

                S_CLR: begin
                    score_l[dy_idx] <= 24'd0;
                    score_r[dy_idx] <= 24'd0;
                    if (dy_idx == DY_LAST_IDX) begin
                        dy_idx    <= 6'd0;
                        row_idx   <= 4'd0;
                        cur_y_a_r <= Y_START;
                        beat      <= 5'd0;
                        prev_avg  <= 8'd0;
                        st        <= S_RD_A;
                    end else dy_idx <= dy_idx + 1'b1;
                end

                S_RD_A: begin
                    rd_req  <= 1'b1;
                    rd_addr <= {beat_addr_a[25:0], 3'b000};
                    if (rd_ack) begin rd_req <= 1'b0; st <= S_RD_A_W; end
                end

                S_RD_A_W: begin
                    rd_req <= 1'b0;
                    if (rd_valid) begin beat_cap <= rd_data; upix <= 4'd0; st <= S_UNP_A; end
                end

                S_UNP_A: begin
                    beat_cap <= {16'd0, beat_cap[255:16]};
                    if (!upix[0]) begin
                        lum_even <= cur_lum;
                    end else begin
                        we_a     <= 1'b1;
                        waddr_ab <= {beat, upix[3:1]};
                        wdata_ab <= (beat == 5'd0 && upix == 4'd1) ? 8'd128 : grad_u8;
                        prev_avg <= cur_avg;
                    end
                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS - 1'b1) begin
                            beat <= 5'd0; dy_idx <= 6'd0; st <= S_PREP_B;
                        end else begin
                            beat <= beat + 1'b1; st <= S_RD_A;
                        end
                    end else upix <= upix + 1'b1;
                end

                S_PREP_B: begin
                    cur_y_b_r <= cur_y_b_w;
                    beat      <= 5'd0;
                    prev_avg  <= 8'd0;
                    st        <= S_RD_B;
                end

                S_RD_B: begin
                    rd_req  <= 1'b1;
                    rd_addr <= {beat_addr_b[25:0], 3'b000};
                    if (rd_ack) begin rd_req <= 1'b0; st <= S_RD_B_W; end
                end

                S_RD_B_W: begin
                    rd_req <= 1'b0;
                    if (rd_valid) begin beat_cap <= rd_data; upix <= 4'd0; st <= S_UNP_B; end
                end

                S_UNP_B: begin
                    beat_cap <= {16'd0, beat_cap[255:16]};
                    if (!upix[0]) begin
                        lum_even <= cur_lum;
                    end else begin
                        we_b     <= 1'b1;
                        waddr_ab <= {beat, upix[3:1]};
                        wdata_ab <= (beat == 5'd0 && upix == 4'd1) ? 8'd128 : grad_u8;
                        prev_avg <= cur_avg;
                    end
                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS - 1'b1) begin
                            zone <= 1'b0; st <= S_EVAL_INIT;
                        end else begin
                            beat <= beat + 1'b1; st <= S_RD_B;
                        end
                    end else upix <= upix + 1'b1;
                end

                // 正视差方向：x_B = x_A + dx（半分辨率列，覆盖 dx_full = 16..208 px）
                S_EVAL_INIT: begin
                    dx          <= DX_MIN_H;
                    px          <= 8'd0;
                    cur_sad     <= 16'd0;
                    best_dx_sad <= 16'hFFFF;
                    raddr_a     <= base_x;
                    raddr_b     <= base_x + DX_MIN_H;
                    st          <= S_EVAL_PIPE;
                end

                S_EVAL_PIPE: begin
                    raddr_a <= base_x + 8'd1;
                    raddr_b <= base_x + 8'd1 + dx;
                    px      <= 8'd0;
                    cur_sad <= 16'd0;
                    st      <= S_EVAL_ACC;
                end

                S_EVAL_ACC: begin
                    cur_sad <= cur_sad + {8'd0, abs_diff};
                    if (px == PATCH_W_H - 1'b1) begin
                        st <= S_EVAL_UPD;
                    end else begin
                        px      <= px + 1'b1;
                        raddr_a <= base_x + px + 8'd2;
                        raddr_b <= base_x + px + 8'd2 + dx;
                    end
                end

                S_EVAL_UPD: begin
                    if (cur_sad < best_dx_sad)
                        best_dx_sad <= cur_sad;

                    if (dx >= DX_MAX_H) begin
                        if (!zone) begin
                            score_l[dy_idx] <= score_l[dy_idx] + {8'd0, (cur_sad < best_dx_sad ? cur_sad : best_dx_sad)};
                            zone <= 1'b1;
                            st   <= S_EVAL_INIT;
                        end else begin
                            score_r[dy_idx] <= score_r[dy_idx] + {8'd0, (cur_sad < best_dx_sad ? cur_sad : best_dx_sad)};
                            if (dy_idx == DY_LAST_IDX) begin
                                if (row_idx == NUM_ROWS - 1'b1) begin
                                    dy_idx     <= 6'd0;
                                    best_idx_l <= 6'd16;
                                    best_idx_r <= 6'd16;
                                    best_val_l <= 24'hFFFFFF;
                                    best_val_r <= 24'hFFFFFF;
                                    st         <= S_FIND_BEST;
                                end else begin
                                    row_idx   <= row_idx + 1'b1;
                                    cur_y_a_r <= cur_y_a_r + Y_STEP;
                                    beat      <= 5'd0;
                                    prev_avg  <= 8'd0;
                                    st        <= S_RD_A;
                                end
                            end else begin
                                dy_idx <= dy_idx + 1'b1;
                                beat   <= 5'd0;
                                st     <= S_PREP_B;
                            end
                        end
                    end else begin
                        dx      <= dx + 8'd1;
                        raddr_a <= base_x;
                        raddr_b <= base_x + dx + 8'd1;
                        st      <= S_EVAL_PIPE;
                    end
                end

                S_FIND_BEST: begin
                    if (score_l[dy_idx] < best_val_l) begin
                        best_val_l <= score_l[dy_idx];
                        best_idx_l <= dy_idx;
                    end
                    if (score_r[dy_idx] < best_val_r) begin
                        best_val_r <= score_r[dy_idx];
                        best_idx_r <= dy_idx;
                    end
                    if (dy_idx == DY_LAST_IDX) st <= S_APPLY;
                    else dy_idx <= dy_idx + 1'b1;
                end

                S_APPLY: begin
                    last_dy_left  <= dy_l_clamp;
                    last_dy_right <= dy_r_clamp;

                    // 残差 <= 1 px 连续 2 帧即稳定锁定（仍微调残余 1 px 误差）
                    if ((dy_l_s >= -6'sd1 && dy_l_s <= 6'sd1) &&
                        (dy_r_s >= -6'sd1 && dy_r_s <= 6'sd1)) begin
                        if (lock_cnt >= 2'd1) cal_locked <= 1'b1;
                        else lock_cnt <= lock_cnt + 1'b1;
                    end else begin
                        lock_cnt   <= 2'd0;
                        cal_locked <= 1'b0;
                    end

                    if (!(dy_l_s == 6'sd0 && dy_r_s == 6'sd0)) begin
                        if (next_dy_raw > DY_LIMIT)        cal_dy_q12 <= DY_LIMIT;
                        else if (next_dy_raw < -DY_LIMIT)  cal_dy_q12 <= -DY_LIMIT;
                        else                               cal_dy_q12 <= next_dy_raw[19:0];

                        if (next_droll_raw > DROLL_LIMIT)       cal_droll_q12 <= DROLL_LIMIT;
                        else if (next_droll_raw < -DROLL_LIMIT) cal_droll_q12 <= -DROLL_LIMIT;
                        else                                    cal_droll_q12 <= next_droll_raw[15:0];
                    end

                    busy <= 1'b0;
                    done <= 1'b1;
                    st   <= S_IDLE;
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
