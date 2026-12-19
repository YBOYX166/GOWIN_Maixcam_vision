// =====================================================================
// auto_epipolar_cal —— 全 FPGA 自动基线/极线垂直偏移与滚转微调引擎
//   严格单写单同步读 BSRAM + 100MHz 时序优化（零乘法器，全移位相加）
//   物理双目基线 T_x = +60.7 mm（B 在 A 左侧），同一点满足 x_B = x_A + dx (dx >= 0)
// =====================================================================
`timescale 1ns / 1ps

module auto_epipolar_cal #(
    parameter [9:0] IMG_W      = 10'd400,
    parameter [9:0] IMG_H      = 10'd480,
    parameter [9:0] LINE_BEATS = 10'd25,
    parameter [9:0] Y_START    = 10'd120,
    parameter [9:0] Y_STEP     = 10'd40,
    parameter [3:0] NUM_ROWS   = 4'd6,
    parameter [9:0] LEFT_X0    = 10'd60,
    parameter [9:0] RIGHT_X0   = 10'd180,
    parameter [7:0] PATCH_W    = 8'd64,
    parameter [7:0] DX_MIN     = 8'd0,
    parameter [7:0] DX_MAX     = 8'd60,
    parameter signed [4:0] MAX_DY = 5'sd6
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
    localparam signed [19:0] DY_LIMIT    = 20'sd65536;
    localparam signed [15:0] DROLL_LIMIT = 16'sd220;

    // 严格单口同步读 BSRAM
    (* syn_ramstyle = "block_ram" *) reg [7:0] line_a [0:511];
    (* syn_ramstyle = "block_ram" *) reg [7:0] line_b [0:511];

    reg       we_a, we_b;
    reg [8:0] waddr_ab;
    reg [7:0] wdata_ab;
    reg [8:0] raddr_a, raddr_b;
    reg [7:0] la_q, lb_q;

    always @(posedge clk) begin
        if (we_a) line_a[waddr_ab] <= wdata_ab;
        if (we_b) line_b[waddr_ab] <= wdata_ab;
        la_q <= line_a[raddr_a];
        lb_q <= line_b[raddr_b];
    end

    reg [23:0] score_l [0:12];
    reg [23:0] score_r [0:12];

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
    reg [3:0]   row_idx, dy_idx;
    reg [9:0]   cur_y_a_r, cur_y_b_r;
    reg [4:0]   beat;
    reg [3:0]   upix;
    reg [255:0] beat_cap;

    reg        zone;
    reg [7:0]  dx, px;
    reg [15:0] cur_sad, best_dx_sad;

    reg [3:0]  best_idx_l, best_idx_r;
    reg [23:0] best_val_l, best_val_r;
    reg [1:0]  lock_cnt;

    wire signed [10:0] dy_signed = $signed({7'd0, dy_idx}) - $signed({6'd0, MAX_DY});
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

    wire [9:0] base_x = zone ? RIGHT_X0 : LEFT_X0;
    wire [7:0] abs_diff = (la_q >= lb_q) ? (la_q - lb_q) : (lb_q - la_q);

    wire signed [4:0] dy_l_s = $signed({1'b0, best_idx_l}) - MAX_DY;
    wire signed [4:0] dy_r_s = $signed({1'b0, best_idx_r}) - MAX_DY;
    wire signed [5:0] err_dy_sum = $signed(dy_l_s) + $signed(dy_r_s);
    wire signed [5:0] err_slope  = $signed(dy_r_s) - $signed(dy_l_s);

    wire signed [19:0] step_dy =
        (err_dy_sum >= 6'sd4 || err_dy_sum <= -6'sd4) ? $signed({{4{err_dy_sum[5]}}, err_dy_sum, 10'd0}) :
        (err_dy_sum >= 6'sd1)                         ? 20'sd4096 :
        (err_dy_sum <= -6'sd1)                        ? -20'sd4096 : 20'sd0;
    // err_slope * 14 = (err_slope << 4) - (err_slope << 1)
    wire signed [15:0] err_slope16 = {{10{err_slope[5]}}, err_slope};
    wire signed [15:0] step_droll  = (err_slope16 <<< 4) - (err_slope16 <<< 1);

    wire signed [20:0] next_dy_raw    = $signed(cal_dy_q12) + $signed(step_dy);
    wire signed [16:0] next_droll_raw = $signed(cal_droll_q12) + $signed(step_droll);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE;
            rd_req <= 1'b0; rd_addr <= 29'd0;
            busy <= 1'b0; done <= 1'b0;
            we_a <= 1'b0; we_b <= 1'b0; waddr_ab <= 9'd0; wdata_ab <= 8'd0;
            raddr_a <= 9'd0; raddr_b <= 9'd0;
            cal_dy_q12 <= 20'sd0; cal_droll_q12 <= 16'sd0;
            last_dy_left <= 5'sd0; last_dy_right <= 5'sd0;
            cal_locked <= 1'b0; lock_cnt <= 2'd0;
            row_idx <= 4'd0; dy_idx <= 4'd0;
            cur_y_a_r <= Y_START; cur_y_b_r <= Y_START;
            beat <= 5'd0; upix <= 4'd0;
            beat_cap <= 256'd0;
            zone <= 1'b0; dx <= DX_MIN; px <= 8'd0;
            cur_sad <= 16'd0; best_dx_sad <= 16'hFFFF;
            best_idx_l <= 4'd6; best_idx_r <= 4'd6;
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
                        dy_idx    <= 4'd0;
                        row_idx   <= 4'd0;
                        cur_y_a_r <= Y_START;
                        st        <= S_CLR;
                    end
                end

                S_CLR: begin
                    score_l[dy_idx] <= 24'd0;
                    score_r[dy_idx] <= 24'd0;
                    if (dy_idx == 4'd12) begin
                        dy_idx    <= 4'd0;
                        row_idx   <= 4'd0;
                        cur_y_a_r <= Y_START;
                        beat      <= 5'd0;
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
                    we_a     <= 1'b1;
                    waddr_ab <= {beat, upix};
                    wdata_ab <= cur_lum;
                    beat_cap <= {16'd0, beat_cap[255:16]};
                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS - 1'b1) begin
                            beat <= 5'd0; dy_idx <= 4'd0; st <= S_PREP_B;
                        end else begin
                            beat <= beat + 1'b1; st <= S_RD_A;
                        end
                    end else upix <= upix + 1'b1;
                end

                // 单独打拍计算 cur_y_b_r，切开 cur_y_b -> *25 -> rd_addr 路径
                S_PREP_B: begin
                    cur_y_b_r <= cur_y_b_w;
                    beat      <= 5'd0;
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
                    we_b     <= 1'b1;
                    waddr_ab <= {beat, upix};
                    wdata_ab <= cur_lum;
                    beat_cap <= {16'd0, beat_cap[255:16]};
                    if (upix == 4'd15) begin
                        if (beat == LINE_BEATS - 1'b1) begin
                            zone <= 1'b0; st <= S_EVAL_INIT;
                        end else begin
                            beat <= beat + 1'b1; st <= S_RD_B;
                        end
                    end else upix <= upix + 1'b1;
                end

                // 正视差方向：x_B = x_A + dx (T_x > 0)
                S_EVAL_INIT: begin
                    dx          <= DX_MIN;
                    px          <= 8'd0;
                    cur_sad     <= 16'd0;
                    best_dx_sad <= 16'hFFFF;
                    raddr_a     <= base_x[8:0];
                    raddr_b     <= base_x[8:0] + {1'b0, DX_MIN};
                    st          <= S_EVAL_PIPE;
                end

                S_EVAL_PIPE: begin
                    raddr_a <= base_x[8:0] + 9'd1;
                    raddr_b <= base_x[8:0] + 9'd1 + {1'b0, dx};
                    px      <= 8'd0;
                    cur_sad <= 16'd0;
                    st      <= S_EVAL_ACC;
                end

                S_EVAL_ACC: begin
                    cur_sad <= cur_sad + {8'd0, abs_diff};
                    if (px == PATCH_W - 1'b1) begin
                        st <= S_EVAL_UPD;
                    end else begin
                        px      <= px + 1'b1;
                        raddr_a <= base_x[8:0] + {1'b0, px} + 9'd2;
                        raddr_b <= base_x[8:0] + {1'b0, px} + 9'd2 + {1'b0, dx};
                    end
                end

                S_EVAL_UPD: begin
                    if (cur_sad < best_dx_sad)
                        best_dx_sad <= cur_sad;

                    if (dx >= DX_MAX) begin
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
                                    row_idx   <= row_idx + 1'b1;
                                    cur_y_a_r <= cur_y_a_r + Y_STEP;
                                    beat      <= 5'd0;
                                    st        <= S_RD_A;
                                end
                            end else begin
                                dy_idx <= dy_idx + 1'b1;
                                beat   <= 5'd0;
                                st     <= S_PREP_B;
                            end
                        end
                    end else begin
                        dx      <= dx + 8'd2;
                        raddr_a <= base_x[8:0];
                        raddr_b <= base_x[8:0] + {1'b0, dx + 8'd2};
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
                    if (dy_idx == 4'd12) st <= S_APPLY;
                    else dy_idx <= dy_idx + 1'b1;
                end

                S_APPLY: begin
                    last_dy_left  <= dy_l_s;
                    last_dy_right <= dy_r_s;

                    if ((dy_l_s == 5'sd0) && (dy_r_s == 5'sd0)) begin
                        if (lock_cnt >= 2'd1) cal_locked <= 1'b1;
                        else lock_cnt <= lock_cnt + 1'b1;
                    end else begin
                        lock_cnt   <= 2'd0;
                        cal_locked <= 1'b0;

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
