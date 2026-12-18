// =====================================================================
// rectify_eng —— 单路极线校正引擎（DDR 源帧 -> 单应重采样 -> DDR 目标帧）
//   源/目标帧均为 400x480 RGB565，DDR 每拍 256bit=16 像素，25 拍/行，12000 拍/帧
//   对每个输出像素 (x, y)：
//       u = (H00*x + H01*y + H02) / (H20*x + H21*y + H22)
//       v = ((H10 + droll_q12)*x + H11*y + H12 + dy_q12 - droll_q12*200)
//           / (H20*x + H21*y + H22)
//   相较 attic_depth 版本改进：
//     1) 修复负坐标越界：严格拦截 neg_u / neg_v / den<=0；
//     2) 支持自动校准动态输入 dy_q12 (垂直偏移) 和 droll_q12 (滚转微调)；
//     3) 2-entry 拍缓存（LRU），显著减少旋转跨行时的 DDR3 重复读。
// =====================================================================
`timescale 1ns / 1ps

module rectify_eng #(
    parameter signed [27:0] H00 = 28'sd4096,
    parameter signed [27:0] H01 = 28'sd0,
    parameter signed [27:0] H02 = 28'sd0,
    parameter signed [27:0] H10 = 28'sd0,
    parameter signed [27:0] H11 = 28'sd4096,
    parameter signed [27:0] H12 = 28'sd0,
    parameter signed [27:0] H20 = 28'sd0,
    parameter signed [27:0] H21 = 28'sd0,
    parameter signed [27:0] H22 = 28'sd4096,
    parameter [9:0]  IMG_W      = 10'd400,
    parameter [9:0]  IMG_H      = 10'd480,
    parameter [9:0]  LINE_BEATS = 10'd25
)(
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    input  wire [28:0]        src_base,   // 源帧拍地址
    input  wire [28:0]        dst_base,   // 目标帧拍地址
    input  wire signed [19:0] dy_q12,     // 动态垂直偏移（Q12，即 4096 = 1 像素）
    input  wire signed [15:0] droll_q12,  // 动态滚转斜率增量（Q12 / 像素）

    output reg                busy,
    output reg                done,

    output reg                rd_req,
    output reg  [28:0]        rd_addr,    // DDR 字地址（拍地址 << 3）
    input  wire [255:0]       rd_data,
    input  wire               rd_valid,
    input  wire               rd_ack,

    output reg                wr_req,
    output reg  [28:0]        wr_addr,    // DDR 字地址（拍地址 << 3）
    output reg  [255:0]       wr_data,
    input  wire               wr_ack
);
    localparam [3:0] S_IDLE  = 4'd0,
                     S_CALC  = 4'd1,
                     S_DIV   = 4'd2,
                     S_CHECK = 4'd3,
                     S_ADDR  = 4'd4,
                     S_RD    = 4'd5,
                     S_RDW   = 4'd6,
                     S_PIX   = 4'd7,
                     S_WR    = 4'd8;

    reg [3:0] st;
    reg [9:0] x, y;

    // 相对图像中心 x_rel = x - IMG_W/2，滚转微调围绕水平中心旋转
    wire signed [11:0] x_s     = $signed({2'b00, x});
    wire signed [11:0] y_s     = $signed({2'b00, y});
    wire signed [11:0] x_rel   = x_s - $signed({2'b00, IMG_W >> 1});

    wire signed [31:0] numu = H00 * x_s + H01 * y_s + H02;
    wire signed [31:0] numv = H10 * x_s + H11 * y_s + H12
                            + $signed(dy_q12) + ($signed(droll_q12) * x_rel);
    wire signed [31:0] den  = H20 * x_s + H21 * y_s + H22;

    // ---------------- 两个并行 24-bit 移位除法 ----------------
    reg  [4:0]  dcnt;
    reg  [23:0] du_sh, dv_sh, du_rem, dv_rem, du_q, dv_q;
    reg  [23:0] den_abs;
    reg         neg_u, neg_v, den_le0;

    wire [23:0] du_try = {du_rem[22:0], du_sh[23]};
    wire [23:0] dv_try = {dv_rem[22:0], dv_sh[23]};

    // ---------------- 2-entry LRU 拍缓存 ----------------
    reg  [28:0]  c_addr0, c_addr1;
    reg  [255:0] c_data0, c_data1;
    reg          c_val0,  c_val1;
    reg          c_lru;            // 0 = 下次替换槽0，1 = 下次替换槽1

    reg  [9:0]   uu, vv;
    reg  [15:0]  pix16;
    reg  [255:0] out_shift;
    reg  [28:0]  src_beat_r;

    wire [28:0] wr_beat_w = dst_base + ({19'd0, y} * {19'd0, LINE_BEATS}) + {23'd0, x[9:4]};
    wire        hit0      = c_val0 && (c_addr0 == src_beat_r);
    wire        hit1      = c_val1 && (c_addr1 == src_beat_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; x <= 10'd0; y <= 10'd0;
            busy <= 1'b0; done <= 1'b0;
            rd_req <= 1'b0; rd_addr <= 29'd0;
            wr_req <= 1'b0; wr_addr <= 29'd0; wr_data <= 256'd0;
            dcnt <= 5'd0;
            du_sh <= 24'd0; dv_sh <= 24'd0;
            du_rem <= 24'd0; dv_rem <= 24'd0;
            du_q <= 24'd0; dv_q <= 24'd0;
            den_abs <= 24'd1;
            neg_u <= 1'b0; neg_v <= 1'b0; den_le0 <= 1'b0;
            c_addr0 <= 29'd0; c_addr1 <= 29'd0;
            c_data0 <= 256'd0; c_data1 <= 256'd0;
            c_val0 <= 1'b0; c_val1 <= 1'b0; c_lru <= 1'b0;
            uu <= 10'd0; vv <= 10'd0;
            pix16 <= 16'd0; out_shift <= 256'd0;
            src_beat_r <= 29'd0;
        end else begin
            done <= 1'b0;
            case (st)
                S_IDLE: begin
                    rd_req <= 1'b0;
                    wr_req <= 1'b0;
                    if (start) begin
                        x <= 10'd0; y <= 10'd0;
                        busy <= 1'b1;
                        out_shift <= 256'd0;
                        c_val0 <= 1'b0; c_val1 <= 1'b0; c_lru <= 1'b0;
                        st <= S_CALC;
                    end
                end

                S_CALC: begin
                    den_le0 <= (den <= 32'sd0);
                    neg_u   <= numu[31];
                    neg_v   <= numv[31];
                    du_sh   <= numu[31] ? (-numu[23:0]) : numu[23:0];
                    dv_sh   <= numv[31] ? (-numv[23:0]) : numv[23:0];
                    den_abs <= den[31]  ? (-den[23:0])  : den[23:0];
                    du_rem  <= 24'd0; dv_rem <= 24'd0;
                    du_q    <= 24'd0; dv_q   <= 24'd0;
                    dcnt    <= 5'd0;
                    st      <= S_DIV;
                end

                S_DIV: begin
                    if (dcnt < 5'd24) begin
                        if (du_try >= den_abs) begin
                            du_rem <= du_try - den_abs;
                            du_q   <= {du_q[22:0], 1'b1};
                        end else begin
                            du_rem <= du_try;
                            du_q   <= {du_q[22:0], 1'b0};
                        end
                        if (dv_try >= den_abs) begin
                            dv_rem <= dv_try - den_abs;
                            dv_q   <= {dv_q[22:0], 1'b1};
                        end else begin
                            dv_rem <= dv_try;
                            dv_q   <= {dv_q[22:0], 1'b0};
                        end
                        du_sh <= {du_sh[22:0], 1'b0};
                        dv_sh <= {dv_sh[22:0], 1'b0};
                        dcnt  <= dcnt + 1'b1;
                    end else begin
                        st <= S_CHECK;
                    end
                end

                S_CHECK: begin
                    uu <= du_q[9:0];
                    vv <= dv_q[9:0];
                    // 严格拦截负坐标、分母 <= 0 和超边界坐标
                    if (den_le0 || neg_u || neg_v ||
                        (du_q >= {14'd0, IMG_W}) || (dv_q >= {14'd0, IMG_H})) begin
                        pix16 <= 16'd0;
                        st    <= S_PIX;
                    end else begin
                        st <= S_ADDR;
                    end
                end

                S_ADDR: begin
                    src_beat_r <= src_base + ({19'd0, vv} * {19'd0, LINE_BEATS}) + {23'd0, uu[9:4]};
                    st         <= S_RD;
                end

                S_RD: begin
                    if (hit0) begin
                        pix16 <= c_data0[{uu[3:0], 4'd0} +: 16];
                        c_lru <= 1'b1;
                        st    <= S_PIX;
                    end else if (hit1) begin
                        pix16 <= c_data1[{uu[3:0], 4'd0} +: 16];
                        c_lru <= 1'b0;
                        st    <= S_PIX;
                    end else begin
                        rd_req  <= 1'b1;
                        rd_addr <= {src_beat_r[25:0], 3'b000};
                        if (rd_ack) begin
                            rd_req <= 1'b0;
                            st     <= S_RDW;
                        end
                    end
                end

                S_RDW: begin
                    rd_req <= 1'b0;
                    if (rd_valid) begin
                        if (!c_lru) begin
                            c_data0 <= rd_data;
                            c_addr0 <= src_beat_r;
                            c_val0  <= 1'b1;
                            c_lru   <= 1'b1;
                        end else begin
                            c_data1 <= rd_data;
                            c_addr1 <= src_beat_r;
                            c_val1  <= 1'b1;
                            c_lru   <= 1'b0;
                        end
                        pix16 <= rd_data[{uu[3:0], 4'd0} +: 16];
                        st    <= S_PIX;
                    end
                end

                S_PIX: begin
                    out_shift <= {pix16, out_shift[255:16]};
                    if (x[3:0] == 4'd15) begin
                        wr_req  <= 1'b1;
                        wr_addr <= {wr_beat_w[25:0], 3'b000};
                        wr_data <= {pix16, out_shift[255:16]};
                        st      <= S_WR;
                    end else begin
                        x  <= x + 1'b1;
                        st <= S_CALC;
                    end
                end

                S_WR: begin
                    if (wr_ack) begin
                        wr_req <= 1'b0;
                        if (x == IMG_W - 1'b1) begin
                            x <= 10'd0;
                            if (y == IMG_H - 1'b1) begin
                                busy <= 1'b0;
                                done <= 1'b1;
                                st   <= S_IDLE;
                            end else begin
                                y  <= y + 1'b1;
                                st <= S_CALC;
                            end
                        end else begin
                            x  <= x + 1'b1;
                            st <= S_CALC;
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end

endmodule
