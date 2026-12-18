// =====================================================================
// depth_colormap —— 6-bit 视差 -> 16-bit RGB565 深度伪热力图
//   disp == 0   : 无效 / 无穷远 -> 黑色 (16'h0000)
//   disp 1..15  : 远 -> 深蓝 -> 蓝 -> 青
//   disp 16..31 : 中远 -> 青 -> 绿
//   disp 32..47 : 中近 -> 绿 -> 黄
//   disp 48..63 : 近 -> 黄 -> 橙 -> 红
//   纯组合分段线性插值，零 BRAM 占用。
// =====================================================================
`timescale 1ns / 1ps

module depth_colormap (
    input  wire [5:0]  disp,
    output reg  [15:0] rgb565
);
    wire [3:0] seg_pos = disp[3:0];

    reg [4:0] r5;
    reg [5:0] g6;
    reg [4:0] b5;

    always @(*) begin
        if (disp == 6'd0) begin
            r5 = 5'd0;
            g6 = 6'd0;
            b5 = 5'd0;
        end else begin
            case (disp[5:4])
                2'd0: begin
                    // 1..15: 深蓝(0,0,16) -> 亮青(0,60,31)
                    r5 = 5'd0;
                    g6 = {seg_pos, 2'b00};                  // 4..60
                    b5 = 5'd16 + {1'b0, seg_pos};           // 17..31
                end
                2'd1: begin
                    // 16..31: 青(0,63,31) -> 绿(0,63,0)
                    r5 = 5'd0;
                    g6 = 6'd63;
                    b5 = 5'd31 - {seg_pos, 1'b0};           // 31..1
                end
                2'd2: begin
                    // 32..47: 绿(0,63,0) -> 黄(31,63,0)
                    r5 = {seg_pos, 1'b1};                   // 1..31
                    g6 = 6'd63;
                    b5 = 5'd0;
                end
                default: begin
                    // 48..63: 黄(31,63,0) -> 红(31,0,0)
                    r5 = 5'd31;
                    g6 = 6'd63 - {seg_pos, 2'b00};          // 63..3
                    b5 = 5'd0;
                end
            endcase
        end
        rgb565 = {r5, g6, b5};
    end

endmodule
