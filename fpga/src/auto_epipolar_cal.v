// =====================================================================
// auto_epipolar_cal —— 全 FPGA 端自动基线/极线校准引擎
//
// 原理：
//   在已经经过当前单应校正的 Rect A / Rect B 图像上，采样多条水平带：
//   对每个采样行 y_ref，在左半区 (x_L) 和右半区 (x_R) 分别测试候选垂直偏移
//   dy in [-MAX_DY .. +MAX_DY] 与粗水平视差 dx in [DX_MIN .. DX_MAX]（步长 2），
//   计算梯度/亮度 SAD 代价，分别找出左半区最优垂直偏移 dy_left 和右半区最优
//   垂直偏移 dy_right：
//     - 平均残差 err_dy    = (dy_left + dy_right) / 2   -> 更新 cal_dy_q12
//     - 左右高差 err_slope = (dy_right - dy_left)       -> 更新 cal_droll_q12
//   使用带限幅的步进阻尼迭代，当 |dy_left|<=1 且 |dy_right|<=1 连续满足时
//   置位 cal_locked。
//
// 特点：
//   - 100% 纯 FPGA 硬件实现，MaixCAM2 无需运行任何算法；
//   - 只扫描少量采样行（默认 8 行），单轮耗时 < 10 ms @ 100 MHz；
//   - 支持 recal_req（如 KEY1）清零锁定状态并重新收敛。
// =====================================================================
`timescale 1ns / 1ps

module auto_epipolar_cal #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [9:0] Y_START    = 10'd120,
    parameter [9:0] Y_STEP     = 10'd32,
    parameter [3:0] NUM_ROWS   = 4'd8,
    parameter [9:0] LEFT_X0    = 10'd80,    // 左半区起点
    parameter [9:0] RIGHT_X0   = 10'd224,   // 右半区起点（与左区中心间距 144px）
    parameter [7:0] PATCH_W    = 8'd64,     // 每区比较宽度
    parameter [7:0] DX_MIN     = 8'd4,
    parameter [7:0] DX_MAX     = 8'd56,
    parameter signed [4:0] MAX_DY = 5'sd6   // 搜索 dy in [-6..+6] (13 档)
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire               recal_req,     // 手动重校准脉冲（清锁，可不归零初始值或归零）
    input  wire [28:0]        rect_a_base,   // Rect A 拍地址
    input  wire [28:0]        rect_b_base,   // Rect B 拍地址

    output reg                rd_req,
    output reg  [28:0]        rd_addr,       // DDR 字地址
    input  wire [255:0]       rd_data,
    input  wire               rd_valid,
    input  wire               rd_ack,

    output reg                busy,
    output reg                done,
    output reg  signed [19:0] cal_dy_q12,    // 输出给 Rect B 的动态垂直偏移 (Q12)
    output reg  signed [15:0] cal_droll_q12, // 输出给 Rect B 的动态滚转斜率 (Q12/px)
    output reg  signed [4:0]  last_dy_left,
    output reg  signed [4:0]  last_dy_right,
    output reg                cal_locked
);
    // 限幅：±16 px（Q12 = ±65536），滚转斜率 ±3 deg（Q12 ≈ ±214）
    localparam signed [19:0] DY_LIMIT    = 20'sd65536;
    localparam signed [15:0] DROLL_LIMIT = 16'sd220;

    // 行缓冲：存一条 400 像素的 8-bit 灰度（A 行和当前候选 B 行）
    reg [7:0] line_a [0:511];
    reg [7:0] line_b [0:511];

    // 13 个 dy 档位 (-6..+6) 的左右两区累计最小代价
    reg [23:0] score_l [0:12];
    reg [23:0] score_r [0:12];

    localparam [3:0] S_IDLE     = 4'd0,
                     S_CLR      = 4'd1,
                     S_RD_A     = 4'd2,
                     S_RD_A_W   = 4'd3,
                     S_UNP_A    = 4'd4,
                     S_RD_B     = 4'd5,
                     S_RD_B_W   = 4'd6,
                     S_UNP_B    = 4'd7,
                     S_EVAL_INIT= 4'd8,
                     S_EVAL_ACC = 4'd9,
                     S_EVAL_UPD = 4'd10,
                     S_FIND_BEST= 4'd11,
                     S_APPLY    = 4'd12;

    reg [3:0]  st;
    reg [3:0]  row_idx;
    reg [3:0]  dy_idx;          // 0..12 对应 dy = -6..+6
    reg [4:0]  beat;
    reg [3:0]  upix;
    reg [255:0] beat_cap;

    reg        zone;            // 0 = 左半区，1 = 右半区
    reg [7:0]  dx;
    reg [7:0]  px;
    reg [15:0] cur_sad;
    reg [15:0] best_dx_sad;

    reg [3:0]  best_idx_l, best_idx_r;
    reg [23:0] best_val_l, best_val_r;
    reg [1:0]  lock_cnt;

    wire [9:0] cur_y_a = Y_START + ({6'd0, row_idx} * Y_STEP);
    wire signed [10:0] dy_signed = $signed({7'd0, dy_idx}) - $signed({6'd0, MAX_DY});
    wire signed [10:0] cur_y_b_s = $signed({1'b0, cur_y_a}) + dy_signed;
    wire [9:0] cur_y_b = (cur_y_b_s < 11'sd0) ? 10'd0 :
                         (cur_y_b_s >= $signed({1'b0, IMG_H})) ? (IMG_H - 1'b1) :
                         cur_y_b_s[9:0];

    wire [28:0] beat_addr_a = rect_a_base + ({19'd0, cur_y_a} * {19'd0, LINE_BEATS}) + {24'd0, beat};
    wire [28:0] beat_addr_b = rect_b_base + ({19'd0, cur_y_b} * {19'd0, LINE_BEATS}) + {24'd0, beat};

    // RGB565 -> 8-bit 亮度近似 Y = (R5<<1) + (G6<<1) + B5 (0..223)
    wire [15:0] cur_rgb = beat_cap[{upix, 4'd0} +: 16];
    wire [7:0]  cur_lum = {2'b00, cur_rgb[15:11], 1'b0}
                        + {1'b0,  cur_rgb[10:5],  1'b0}
                        + {3'b000, cur_rgb[4:0]};

    wire [9:0]  x_a = (zone ? RIGHT_X0 : LEFT_X0) + {2'd0, px};
    wire [9:0]  x_b = x_a - {2'd0, dx};
    wire [7:0]  la_val = line_a[x_a[8:0]];
    wire [7:0]  lb_val = line_b[x_b[8:0]];
    wire [7:0]  abs_diff = (la_val >= lb_val) ? (la_val - lb_val) : (lb_val - la_val);

    // 符号换算
    wire signed [4:0] dy_l_s = $signed({1'b0, best_idx_l}) - MAX_DY;
    wire signed [4:0] dy_r_s = $signed({1'b0, best_idx_r}) - MAX_DY;
    wire signed [5:0] err_dy_sum = $signed(dy_l_s) + $signed(dy_r_s); // 2 * err_dy
    wire signed [5:0] err_slope  = $signed(dy_r_s) - $signed(dy_l_s); // 高差 over 144px

    // 步进更新：大误差时修正一半残差（阻尼 0.5 防振荡），±1 px 细调时直接给满 1 px 步进避免截断停滞
    wire signed [19:0] step_dy =
        (err_dy_sum >= 6'sd4 || err_dy_sum <= -6'sd4) ? $signed({{4{err_dy_sum[5]}}, err_dy_sum, 10'd0}) :
        (err_dy_sum >= 6'sd1)                         ? 20'sd4096 :
        (err_dy_sum <= -6'sd1)                        ? -20'sd4096 : 20'sd0;
    // err_slope over 144px -> Q12 斜率 = err_slope * 4096 / 144 ≈ err_slope * 28；阻尼 0.5 -> * 14
    wire signed [15:0] step_droll = $signed(err_slope) * 16'sd14;

    wire signed [20:0] next_dy_raw    = $signed(cal_dy_q12) + $signed(step_dy);
    wire signed [16:0] next_droll_raw = $signed(cal_droll_q12) + $signed(step_droll);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE;
            rd_req <= 1'b0; rd_addr <= 29'd0;
            busy <= 1'b0; done <= 1'b0;
            cal_dy_q12 <= 20'sd0;
            cal_droll_q12 <= 16'sd0;
            last_dy_left <= 5'sd0;
            last_dy_right <= 5'sd0;
            cal_locked <= 1'b0;
            lock_cnt <= 2'd0;
            row_idx <= 4'd0; dy_idx <= 4'd0; beat <= 5'd0; upix <= 4'd0;
            beat_cap <= 256'd0;
            zone <= 1'b0; dx <= DX_MIN; px <= 8'd0;
            cur_sad <= 16'd0; best_dx_sad <= 16'hFFFF;
            best_idx_l <= 4'd6; best_idx_r <= 4'd6;
            best_val_l <= 24'hFFFFFF; best_val_r <= 24'hFFFFFF;
        end else begin
            done <= 1'b0;

            if (recal_req) begin
                cal_locked <= 1'b0;
                lock_cnt   <= 2'd0;
            end

            case (st)
                S_IDLE: begin
                    rd_req <= 1'b0;
                    if (start) begin
                        busy    <= 1'b1;
                        dy_idx  <= 4'd0;
                        row_idx <= 4'd0;
                        st      <= S_CLR;
                    end
                end

                S_CLR: begin
                    score_l[dy_idx] <= 24'd0;
                    score_r[dy_idx] <= 24'd0;
                    if (dy_idx == 4'd12) begin
                        dy_idx  <= 4'd0;
                        row_idx <= 4'd0;
                        beat    <= 5'd0;
                        st      <= S_RD_A;
                    end else begin
                        dy_idx <= dy_idx + 1'b1;
                    end
                end

                // ---- 读入整行 Rect A 到 line_a ----
                S_RD_A: begin
                    rd_req  <= 1'b1;
                    rd_addr <= {beat_addr_a[25:0], 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_A_W;
                    end
                end

                S_RD_A_W: begin
                    rd_req <= 1'b0;
                    if (rd_valid) begin
                        beat_cap <= rd_data;
                        upix     <= 4'd0;
                        st       <= S_UNP_A;
                    end
                end

                S_UNP_A: begin
                    line_a[{beat, upix}] <= cur_lum;
                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS - 1'b1) begin
                            beat   <= 5'd0;
                            dy_idx <= 4'd0;
                            st     <= S_RD_B;
                        end else begin
                            beat <= beat + 1'b1;
                            st   <= S_RD_A;
                        end
                    end else begin
                        upix <= upix + 1'b1;
                    end
                end

                // ---- 读入候选行 Rect B(y + dy) 到 line_b ----
                S_RD_B: begin
                    rd_req  <= 1'b1;
                    rd_addr <= {beat_addr_b[25:0], 3'b000};
                    if (rd_ack) begin
                        rd_req <= 1'b0;
                        st     <= S_RD_B_W;
                    end
                end

                S_RD_B_W: begin
                    rd_req <= 1'b0;
                    if (rd_valid) begin
                        beat_cap <= rd_data;
                        upix     <= 4'd0;
                        st       <= S_UNP_B;
                    end
                end

                S_UNP_B: begin
                    line_b[{beat, upix}] <= cur_lum;
                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS - 1'b1) begin
                            zone <= 1'b0;
                            st   <= S_EVAL_INIT;
                        end else begin
                            beat <= beat + 1'b1;
                            st   <= S_RD_B;
                        end
                    end else begin
                        upix <= upix + 1'b1;
                    end
                end

                // ---- 在当前 (row_idx, dy_idx) 上对左/右半区搜最佳 dx ----
                S_EVAL_INIT: begin
                    dx          <= DX_MIN;
                    px          <= 8'd0;
                    cur_sad     <= 16'd0;
                    best_dx_sad <= 16'hFFFF;
                    st          <= S_EVAL_ACC;
                end

                S_EVAL_ACC: begin
                    cur_sad <= cur_sad + {8'd0, abs_diff};
                    if (px == PATCH_W - 1'b1) begin
                        st <= S_EVAL_UPD;
                    end else begin
                        px <= px + 1'b1;
                    end
                end

                S_EVAL_UPD: begin
                    if (cur_sad < best_dx_sad)
                        best_dx_sad <= cur_sad;

                    if (dx >= DX_MAX) begin
                        // 累加本行本区的最佳 SAD
                        if (!zone) begin
                            score_l[dy_idx] <= score_l[dy_idx] + {8'd0, (cur_sad < best_dx_sad ? cur_sad : best_dx_sad)};
                            zone <= 1'b1;
                            st   <= S_EVAL_INIT;
                        end else begin
                            score_r[dy_idx] <= score_r[dy_idx] + {8'd0, (cur_sad < best_dx_sad ? cur_sad : best_dx_sad)};
                            if (dy_idx == 4'd12) begin
                                if (row_idx == NUM_ROWS - 1'b1) begin
                                    dy_idx     <= 4'd0;
                                    best_idx_l <= 4'd6;
                                    best_idx_r <= 4'd6;
                                    best_val_l <= 24'hFFFFFF;
                                    best_val_r <= 24'hFFFFFF;
                                    st         <= S_FIND_BEST;
                                end else begin
                                    row_idx <= row_idx + 1'b1;
                                    beat    <= 5'd0;
                                    st      <= S_RD_A;
                                end
                            end else begin
                                dy_idx <= dy_idx + 1'b1;
                                beat   <= 5'd0;
                                st     <= S_RD_B;
                            end
                        end
                    end else begin
                        dx      <= dx + 8'd2;
                        px      <= 8'd0;
                        cur_sad <= 16'd0;
                        st      <= S_EVAL_ACC;
                    end
                end

                // ---- 找出左右半区各自代价最小的 dy ----
                S_FIND_BEST: begin
                    if (score_l[dy_idx] < best_val_l) begin
                        best_val_l <= score_l[dy_idx];
                        best_idx_l <= dy_idx;
                    end
                    if (score_r[dy_idx] < best_val_r) begin
                        best_val_r <= score_r[dy_idx];
                        best_idx_r <= dy_idx;
                    end
                    if (dy_idx == 4'd12) begin
                        st <= S_APPLY;
                    end else begin
                        dy_idx <= dy_idx + 1'b1;
                    end
                end

                // ---- 应用阻尼更新并判断锁定 ----
                S_APPLY: begin
                    last_dy_left  <= dy_l_s;
                    last_dy_right <= dy_r_s;

                    // 精确锁定判定：左右半区垂直残差均为 0 像素
                    if ((dy_l_s == 5'sd0) && (dy_r_s == 5'sd0)) begin
                        if (lock_cnt >= 2'd1)
                            cal_locked <= 1'b1;
                        else
                            lock_cnt <= lock_cnt + 1'b1;
                    end else begin
                        lock_cnt   <= 2'd0;
                        cal_locked <= 1'b0;

                        // 限幅更新 cal_dy_q12
                        if (next_dy_raw > DY_LIMIT)
                            cal_dy_q12 <= DY_LIMIT;
                        else if (next_dy_raw < -DY_LIMIT)
                            cal_dy_q12 <= -DY_LIMIT;
                        else
                            cal_dy_q12 <= next_dy_raw[19:0];

                        // 限幅更新 cal_droll_q12
                        if (next_droll_raw > DROLL_LIMIT)
                            cal_droll_q12 <= DROLL_LIMIT;
                        else if (next_droll_raw < -DROLL_LIMIT)
                            cal_droll_q12 <= -DROLL_LIMIT;
                        else
                            cal_droll_q12 <= next_droll_raw[15:0];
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
