// =============================================================================
// grid_lut_interp.v — 成员 B: 片上 16x16 压缩极线校正网格 LUT 实时插值展开引擎
//
// PG2L200H 性能压榨设计:
//   - 四体交叉 BRAM 组织 (Bank {gy[0], gx[0]}): 单拍并行读取 4 个相邻网格节点 G00/G01/G10/G11,
//     零 DDR3 随机读带宽，720P 双目全网格仅占 ~8 块 36K BRAM。
//   - 原生支持 UDP 0x10 在线热更新写口 (lut_wr_en/gx/gy/sx/sy)，免重综合 10s 内在线重标定生效。
//   - 3 级 APM 硬核乘法流水线 (8 个 25x18 APM)，150MHz 单拍 1 pixel/clock 直驱 remap_bilinear.v。
//   - 严格逐比特对齐 sim_python/calib_and_lut.py::lut_grid_to_pixel_coords_q4:
//       val_q4 = ((16-fx)*(16-fy)*G00 + fx*(16-fy)*G01 + (16-fx)*fy*G10 + fx*fy*G11 + 128) >>> 8
// =============================================================================
module grid_lut_interp #(
    parameter IMG_W = 640,
    parameter IMG_H = 480
)(
    input  wire        clk,
    input  wire        rst_n,

    // 在线热更新写口 (来自 udp_packet_framer 0x10 LUT 块或上电默认加载)
    input  wire        lut_wr_en,
    input  wire [7:0]  lut_wr_gx,     // 0 .. GW-1
    input  wire [7:0]  lut_wr_gy,     // 0 .. GH-1
    input  wire signed [15:0] lut_wr_sx_q4,
    input  wire signed [15:0] lut_wr_sy_q4,

    // 帧扫描触发/流控输入 (与像素流同频 1 px/clk)
    input  wire        in_valid,
    input  wire        in_sof,
    input  wire        in_eol,

    // 展开后的每像素 Q12.4 有符号源坐标 (直连 remap_bilinear.v)
    output reg         out_valid,
    output reg         out_sof,
    output reg         out_eol,
    output reg  signed [15:0] out_px_q4,
    output reg  signed [15:0] out_py_q4
);
    localparam GW      = (IMG_W + 15) / 16 + 1;
    localparam GH      = (IMG_H + 15) / 16 + 1;
    localparam HALF_GW = (GW + 1) / 2;
    localparam HALF_GH = (GH + 1) / 2;
    localparam BANK_D  = HALF_GW * HALF_GH;

    // 4 个互斥 Bank，每字 32-bit: {sy_q4[15:0], sx_q4[15:0]}
    (* syn_ramstyle = "block_ram" *) reg [31:0] lut_b00 [0:BANK_D-1];
    (* syn_ramstyle = "block_ram" *) reg [31:0] lut_b01 [0:BANK_D-1];
    (* syn_ramstyle = "block_ram" *) reg [31:0] lut_b10 [0:BANK_D-1];
    (* syn_ramstyle = "block_ram" *) reg [31:0] lut_b11 [0:BANK_D-1];

    wire [1:0]  w_bank = {lut_wr_gy[0], lut_wr_gx[0]};
    wire [13:0] w_addr = (lut_wr_gy >> 1) * HALF_GW + (lut_wr_gx >> 1);
    wire [31:0] w_word = {lut_wr_sy_q4, lut_wr_sx_q4};

    always @(posedge clk) begin
        if (lut_wr_en && (w_addr < BANK_D)) begin
            case (w_bank)
                2'b00: lut_b00[w_addr] <= w_word;
                2'b01: lut_b01[w_addr] <= w_word;
                2'b10: lut_b10[w_addr] <= w_word;
                2'b11: lut_b11[w_addr] <= w_word;
            endcase
        end
    end

    // 当前像素坐标生成 (x, y)
    reg [11:0] cur_x, cur_y;
    wire [11:0] x_eff = (in_valid && in_sof) ? 12'd0 : cur_x;
    wire [11:0] y_eff = (in_valid && in_sof) ? 12'd0 : cur_y;

    always @(posedge clk) begin
        if (!rst_n) begin
            cur_x <= 12'd0; cur_y <= 12'd0;
        end else if (in_valid) begin
            if (x_eff == IMG_W - 1 || in_eol) begin
                cur_x <= 12'd0;
                cur_y <= (y_eff == IMG_H - 1) ? 12'd0 : (y_eff + 12'd1);
            end else begin
                cur_x <= x_eff + 12'd1;
                cur_y <= y_eff;
            end
        end
    end

    // ---- Stage 1: 计算 4 个 Bank 的同步读地址 ----
    wire [7:0] bx = x_eff[11:4];
    wire [7:0] by = y_eff[11:4];
    wire [3:0] fx = x_eff[3:0];
    wire [3:0] fy = y_eff[3:0];

    wire [7:0] gx_even = bx[0] ? (bx + 8'd1) : bx;
    wire [7:0] gx_odd  = bx[0] ? bx          : (bx + 8'd1);
    wire [7:0] gy_even = by[0] ? (by + 8'd1) : by;
    wire [7:0] gy_odd  = by[0] ? by          : (by + 8'd1);

    wire [13:0] ra00 = (gy_even >> 1) * HALF_GW + (gx_even >> 1);
    wire [13:0] ra01 = (gy_even >> 1) * HALF_GW + (gx_odd  >> 1);
    wire [13:0] ra10 = (gy_odd  >> 1) * HALF_GW + (gx_even >> 1);
    wire [13:0] ra11 = (gy_odd  >> 1) * HALF_GW + (gx_odd  >> 1);

    reg [31:0] rd00, rd01, rd10, rd11;
    reg        s1_v, s1_sof, s1_eol, s1_bx0, s1_by0;
    reg [3:0]  s1_fx, s1_fy;

    always @(posedge clk) begin
        if (!rst_n) begin
            s1_v <= 1'b0; s1_sof <= 1'b0; s1_eol <= 1'b0;
            s1_bx0 <= 1'b0; s1_by0 <= 1'b0; s1_fx <= 4'd0; s1_fy <= 4'd0;
            rd00 <= 32'd0; rd01 <= 32'd0; rd10 <= 32'd0; rd11 <= 32'd0;
        end else begin
            s1_v   <= in_valid;
            s1_sof <= in_valid && in_sof;
            s1_eol <= in_valid && in_eol;
            s1_bx0 <= bx[0];
            s1_by0 <= by[0];
            s1_fx  <= fx;
            s1_fy  <= fy;
            rd00   <= lut_b00[ra00];
            rd01   <= lut_b01[ra01];
            rd10   <= lut_b10[ra10];
            rd11   <= lut_b11[ra11];
        end
    end

    // ---- Stage 2: 按 {by[0], bx[0]} 对齐四角节点并执行 APM 权重乘法 ----
    wire [31:0] g00_w = (!s1_by0 && !s1_bx0) ? rd00 :
                        (!s1_by0 &&  s1_bx0) ? rd01 :
                        ( s1_by0 && !s1_bx0) ? rd10 : rd11;
    wire [31:0] g01_w = (!s1_by0 && !s1_bx0) ? rd01 :
                        (!s1_by0 &&  s1_bx0) ? rd00 :
                        ( s1_by0 && !s1_bx0) ? rd11 : rd10;
    wire [31:0] g10_w = (!s1_by0 && !s1_bx0) ? rd10 :
                        (!s1_by0 &&  s1_bx0) ? rd11 :
                        ( s1_by0 && !s1_bx0) ? rd00 : rd01;
    wire [31:0] g11_w = (!s1_by0 && !s1_bx0) ? rd11 :
                        (!s1_by0 &&  s1_bx0) ? rd10 :
                        ( s1_by0 && !s1_bx0) ? rd01 : rd00;

    wire signed [15:0] g00_x = g00_w[15:0],  g00_y = g00_w[31:16];
    wire signed [15:0] g01_x = g01_w[15:0],  g01_y = g01_w[31:16];
    wire signed [15:0] g10_x = g10_w[15:0],  g10_y = g10_w[31:16];
    wire signed [15:0] g11_x = g11_w[15:0],  g11_y = g11_w[31:16];

    wire [4:0] inv_fx = 5'd16 - {1'b0, s1_fx};
    wire [4:0] inv_fy = 5'd16 - {1'b0, s1_fy};
    wire [8:0] w00_u  = inv_fx * inv_fy;
    wire [8:0] w01_u  = {1'b0, s1_fx} * inv_fy;
    wire [8:0] w10_u  = inv_fx * {1'b0, s1_fy};
    wire [8:0] w11_u  = {1'b0, s1_fx} * {1'b0, s1_fy};
    wire signed [9:0] w00_s = $signed({1'b0, w00_u});
    wire signed [9:0] w01_s = $signed({1'b0, w01_u});
    wire signed [9:0] w10_s = $signed({1'b0, w10_u});
    wire signed [9:0] w11_s = $signed({1'b0, w11_u});

    reg signed [25:0] px00, px01, px10, px11;
    reg signed [25:0] py00, py01, py10, py11;
    reg               s2_v, s2_sof, s2_eol;

    always @(posedge clk) begin
        if (!rst_n) begin
            s2_v <= 1'b0; s2_sof <= 1'b0; s2_eol <= 1'b0;
            px00 <= 26'sd0; px01 <= 26'sd0; px10 <= 26'sd0; px11 <= 26'sd0;
            py00 <= 26'sd0; py01 <= 26'sd0; py10 <= 26'sd0; py11 <= 26'sd0;
        end else begin
            s2_v   <= s1_v;
            s2_sof <= s1_sof;
            s2_eol <= s1_eol;
            px00   <= w00_s * g00_x;
            px01   <= w01_s * g01_x;
            px10   <= w10_s * g10_x;
            px11   <= w11_s * g11_x;
            py00   <= w00_s * g00_y;
            py01   <= w01_s * g01_y;
            py10   <= w10_s * g10_y;
            py11   <= w11_s * g11_y;
        end
    end

    // ---- Stage 3A (v6 P1 seed1 timing cut): 2-input partial sums ----
    reg signed [26:0] px_top, px_bot, py_top, py_bot;
    reg               s3a_v, s3a_sof, s3a_eol;

    always @(posedge clk) begin
        if (!rst_n) begin
            s3a_v <= 1'b0; s3a_sof <= 1'b0; s3a_eol <= 1'b0;
            px_top <= 27'sd0; px_bot <= 27'sd0;
            py_top <= 27'sd0; py_bot <= 27'sd0;
        end else begin
            s3a_v   <= s2_v;
            s3a_sof <= s2_sof;
            s3a_eol <= s2_eol;
            px_top  <= {px00[25], px00} + {px01[25], px01};
            px_bot  <= {px10[25], px10} + {px11[25], px11};
            py_top  <= {py00[25], py00} + {py01[25], py01};
            py_bot  <= {py10[25], py10} + {py11[25], py11};
        end
    end

    // ---- Stage 3B: 最终累加 + 128 后算术右移 8 位输出 Q12.4 ----
    wire signed [27:0] sum_x = {px_top[26], px_top} + {px_bot[26], px_bot} + 28'sd128;
    wire signed [27:0] sum_y = {py_top[26], py_top} + {py_bot[26], py_bot} + 28'sd128;

    always @(posedge clk) begin
        if (!rst_n) begin
            out_valid <= 1'b0; out_sof <= 1'b0; out_eol <= 1'b0;
            out_px_q4 <= 16'sd0; out_py_q4 <= 16'sd0;
        end else begin
            out_valid <= s3a_v;
            out_sof   <= s3a_sof;
            out_eol   <= s3a_eol;
            out_px_q4 <= sum_x[23:8];
            out_py_q4 <= sum_y[23:8];
        end
    end
endmodule
