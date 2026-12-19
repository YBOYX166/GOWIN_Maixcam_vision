// =====================================================================
// depth_colormap —— 6-bit 视差 (0..63) -> RGB565 多方案伪彩色映射
//   disp == 0 : 无效/遮挡/弱纹理 -> 纯黑 (16'h0000)
//   cmap_sel  :
//     2'd0 : Turbo (深蓝 -> 青 -> 绿 -> 黄 -> 红，细节对比度最高)
//     2'd1 : Jet   (经典蓝 -> 青 -> 黄 -> 红)
//     2'd2 : Hot   (黑 -> 深红 -> 橙 -> 黄 -> 白，热成像风格)
//     2'd3 : Gray  (线性灰度，近亮远暗)
//   纯组合短路径（~2ns），100MHz 零时序压力。
// =====================================================================
`timescale 1ns / 1ps

module depth_colormap (
    input  wire [5:0]  disp,
    input  wire [1:0]  cmap_sel,
    output reg  [15:0] rgb565
);
    wire [3:0] seg = disp[3:0];      // 0..15 段内插值
    reg  [4:0] r5;
    reg  [5:0] g6;
    reg  [4:0] b5;

    always @(*) begin
        if (disp == 6'd0) begin
            r5 = 5'd0;
            g6 = 6'd0;
            b5 = 5'd0;
        end else begin
            case (cmap_sel)
                // 0: Turbo
                2'd0: begin
                    case (disp[5:4])
                        2'd0: begin
                            r5 = 5'd0;
                            g6 = {seg, 2'b00};
                            b5 = 5'd16 + {1'b0, seg};
                        end
                        2'd1: begin
                            r5 = {1'b0, seg};
                            g6 = 6'd63;
                            b5 = 5'd31 - {seg, 1'b0};
                        end
                        2'd2: begin
                            r5 = 5'd16 + {1'b0, seg};
                            g6 = 6'd63 - {1'b0, seg, 1'b0};
                            b5 = 5'd0;
                        end
                        default: begin
                            r5 = 5'd31;
                            g6 = 6'd31 - {1'b0, seg, 1'b0};
                            b5 = 5'd0;
                        end
                    endcase
                end

                // 1: Jet
                2'd1: begin
                    case (disp[5:4])
                        2'd0: begin
                            r5 = 5'd0;
                            g6 = {seg, 2'b00};
                            b5 = 5'd31;
                        end
                        2'd1: begin
                            r5 = 5'd0;
                            g6 = 6'd63;
                            b5 = 5'd31 - {seg, 1'b0};
                        end
                        2'd2: begin
                            r5 = {seg, 1'b1};
                            g6 = 6'd63;
                            b5 = 5'd0;
                        end
                        default: begin
                            r5 = 5'd31;
                            g6 = 6'd63 - {seg, 2'b00};
                            b5 = 5'd0;
                        end
                    endcase
                end

                // 2: Hot / Iron
                2'd2: begin
                    case (disp[5:4])
                        2'd0: begin
                            r5 = 5'd8 + {2'b00, seg[3:1]};
                            g6 = 6'd0;
                            b5 = 5'd0;
                        end
                        2'd1: begin
                            r5 = 5'd16 + {1'b0, seg};
                            g6 = {1'b0, seg, 1'b0};
                            b5 = 5'd0;
                        end
                        2'd2: begin
                            r5 = 5'd31;
                            g6 = 6'd32 + {1'b0, seg, 1'b0};
                            b5 = 5'd0;
                        end
                        default: begin
                            r5 = 5'd31;
                            g6 = 6'd63;
                            b5 = {seg, 1'b1};
                        end
                    endcase
                end

                // 3: Grayscale
                default: begin
                    r5 = disp[5:1];
                    g6 = disp;
                    b5 = disp[5:1];
                end
            endcase
        end
        rgb565 = {r5, g6, b5};
    end
endmodule
