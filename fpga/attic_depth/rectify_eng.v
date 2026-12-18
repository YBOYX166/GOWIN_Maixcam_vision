// =====================================================================
// rectify_eng —— 单路极线校正引擎（DDR 源帧 → 单应重采样 → DDR 目标帧）
//   源/目标帧都是 400x480 RGB565，DDR 每拍 256bit=16 像素，25 拍/行，12000 拍/帧
//   对每个输出像素 (x,y)：
//       u = (H00*x + H01*y + H02) / (H20*x + H21*y + H22)
//       v = (H10*x + H11*y + H12) / (H20*x + H21*y + H22)
//   全部 Q12 定点；除法用 24 拍移位除法（一个像素两个商，并行算）。
//   逐像素串行：3 fps 下一帧约 192k 像素，够用。
// =====================================================================
`timescale 1ns / 1ps
module rectify_eng #(
    parameter signed [27:0] H00 = 0, H01 = 0, H02 = 0,
    parameter signed [27:0] H10 = 0, H11 = 0, H12 = 0,
    parameter signed [27:0] H20 = 0, H21 = 0, H22 = 0,
    parameter [9:0]  IMG_W = 10'd400,
    parameter [9:0]  IMG_H = 10'd480,
    parameter [9:0]  LINE_BEATS = 10'd25
)(
    input  wire         clk,
    input  wire         rst_n,
    input  wire         start,
    input  wire [28:0]  src_base,
    input  wire [28:0]  dst_base,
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
    localparam S_IDLE=4'd0, S_CALC=4'd1, S_DIV=4'd2, S_CHECK=4'd3,
               S_ADDR=4'd4, S_RD=4'd5, S_RDW=4'd6, S_PIX=4'd7, S_WR=4'd8;
    reg [3:0]  st;
    reg [9:0]  x, y;

    // ---------------- 当前像素的分子/分母（Q12 定点，组合，随 x/y 变化） ----------------
    wire signed [31:0] numu = H00*$signed({22'd0,x}) + H01*$signed({22'd0,y}) + H02;
    wire signed [31:0] numv = H10*$signed({22'd0,x}) + H11*$signed({22'd0,y}) + H12;
    wire signed [31:0] den  = H20*$signed({22'd0,x}) + H21*$signed({22'd0,y}) + H22;

    // ---------------- 两个并行移位除法 ----------------
    reg  [4:0]  dcnt;
    reg  [23:0] du_sh, dv_sh, du_rem, dv_rem, du_q, dv_q;
    reg  [31:0] den_u, den_v;
    reg         neg_u, neg_v;

    wire [23:0] du_try = {du_rem[22:0], du_sh[23]};
    wire [23:0] dv_try = {dv_rem[22:0], dv_sh[23]};

    // ---------------- 读 DDR 缓存 ----------------
    reg  [28:0]  beat_addr_c;
    reg  [255:0] beat_data_c;
    reg          beat_valid_c;
    reg  [8:0]   uu, vv;
    reg  [15:0]  pix16;
    reg  [255:0] out_shift;

    reg  [28:0] src_beat_r;
    wire [28:0] wr_beat_w = dst_base + {20'd0, y} * LINE_BEATS + {24'd0, x[8:4]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; x <= 0; y <= 0; busy <= 1'b0; done <= 1'b0;
            rd_req <= 1'b0; rd_addr <= 0; wr_req <= 1'b0; wr_addr <= 0; wr_data <= 0;
            dcnt <= 0; du_sh <= 0; dv_sh <= 0; du_rem <= 0; dv_rem <= 0;
            du_q <= 0; dv_q <= 0; den_u <= 1; den_v <= 1; neg_u <= 0; neg_v <= 0;
            beat_addr_c <= 0; beat_data_c <= 0; beat_valid_c <= 0; pix16 <= 0;
            out_shift <= 0; uu <= 0; vv <= 0; src_beat_r <= 0;
        end else begin
            done <= 1'b0;
            case (st)
            S_IDLE: begin
                rd_req <= 1'b0; wr_req <= 1'b0;
                if (start) begin
                    x <= 0; y <= 0; busy <= 1'b1; out_shift <= 0; beat_valid_c <= 0;
                    st <= S_CALC;
                end
            end

            S_CALC: begin
                // 取绝对值做无符号除法；分母取绝对值
                neg_u <= numu[31]; neg_v <= numv[31];
                du_sh <= numu[31] ? -numu[23:0] : numu[23:0];
                dv_sh <= numv[31] ? -numv[23:0] : numv[23:0];
                den_u <= den[31] ? -den : den;
                den_v <= den[31] ? -den : den;
                du_rem <= 0; dv_rem <= 0; du_q <= 0; dv_q <= 0;
                dcnt <= 0;
                st <= S_DIV;
            end

            S_DIV: begin
                // 每拍一位：rem = (rem<<1)|bit ; 若 >= den 则减
                if (dcnt < 5'd24) begin
                    if (du_try >= den_u[23:0]) begin du_rem <= du_try - den_u[23:0]; du_q <= {du_q[22:0],1'b1}; end
                    else begin du_rem <= du_try; du_q <= {du_q[22:0],1'b0}; end
                    if (dv_try >= den_v[23:0]) begin dv_rem <= dv_try - den_v[23:0]; dv_q <= {dv_q[22:0],1'b1}; end
                    else begin dv_rem <= dv_try; dv_q <= {dv_q[22:0],1'b0}; end
                    du_sh <= {du_sh[22:0],1'b0}; dv_sh <= {dv_sh[22:0],1'b0};
                    dcnt <= dcnt + 1'b1;
                end else begin
                    st <= S_CHECK;
                end
            end

            S_CHECK: begin
                uu <= neg_u ? -du_q[8:0] : du_q[8:0];
                vv <= neg_v ? -dv_q[8:0] : dv_q[8:0];
                if (den <= 0) begin pix16 <= 16'd0; st <= S_PIX; end
                else if (du_q < {12'd0, IMG_W} && dv_q < {12'd0, IMG_H}) st <= S_ADDR;
                else begin pix16 <= 16'd0; st <= S_PIX; end
            end

            S_ADDR: begin
                // 地址计算拍（乘 25 + 基址），与读缓存比较分开，避免长组合路径
                src_beat_r <= src_base + ({20'd0, vv} * {19'd0, LINE_BEATS}) + {24'd0, uu[8:4]};
                st <= S_RD;
            end

            S_RD: begin
                if (beat_valid_c && beat_addr_c == src_beat_r) begin
                    pix16 <= beat_data_c[{uu[3:0], 4'd0} +: 16];
                    st <= S_PIX;
                end else begin
                    rd_req <= 1'b1; rd_addr <= {src_beat_r[25:0], 3'b000};
                    if (rd_ack) begin rd_req <= 1'b0; st <= S_RDW; end
                end
            end

            S_RDW: begin
                rd_req <= 1'b0;
                if (rd_valid) begin
                    beat_data_c <= rd_data; beat_addr_c <= src_beat_r; beat_valid_c <= 1'b1;
                    pix16 <= rd_data[{uu[3:0], 4'd0} +: 16];
                    st <= S_PIX;
                end
            end

            S_PIX: begin
                out_shift <= {pix16, out_shift[255:16]};
                if (x[3:0] == 4'd15) begin
                    wr_req <= 1'b1;
                    wr_addr <= {wr_beat_w[25:0], 3'b000};
                    wr_data <= {pix16, out_shift[255:16]};
                    st <= S_WR;
                end else begin
                    x <= x + 1'b1;
                    st <= S_CALC;
                end
            end

            S_WR: begin
                if (wr_ack) begin
                    wr_req <= 1'b0;
                    if (x == IMG_W-1) begin
                        x <= 0;
                        if (y == IMG_H-1) begin
                            busy <= 1'b0; done <= 1'b1; st <= S_IDLE;
                        end else begin
                            y <= y + 1'b1; st <= S_CALC;
                        end
                    end else begin
                        x <= x + 1'b1; st <= S_CALC;
                    end
                end
            end
            endcase
        end
    end
endmodule
