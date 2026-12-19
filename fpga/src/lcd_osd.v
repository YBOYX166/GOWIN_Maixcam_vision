// =====================================================================
// lcd_osd —— 800x480 LCD 顶部 24px 状态栏 OSD（纯 lcd_pclk 33.33MHz 域）
//   完全不碰 100MHz ddr_clk_x1 域，零 BSRAM，约 250 LUT。
//   采用 5x7 精简点阵 2x 放大（每字符占 12x16 px，顶部 y=4..19）：
//     左半屏 (x=8..392) : 显示当前模式
//       Mode 0 : M0:RAW A+B
//       Mode 1 : M1:RECT+LINE
//       Mode 2 : M2:DEPTH TURBO / JET / HOT / GRAY
//     右半屏 (x=408..792): 显示校准与深度状态
//       未就绪 : WAIT CAM...
//       校准中 : CAL... DY:+04
//       已锁定 : LOCKED DY:+04 INV:18%
//   输出 osd_en / osd_rgb 与 ddr3_lcd 的 de_r / rgb888 严格 1 拍对齐。
// =====================================================================
`timescale 1ns / 1ps

module lcd_osd (
    input  wire        lcd_pclk,
    input  wire        lcd_rst_n,
    input  wire [9:0]  src_h,        // 0..799
    input  wire [10:0] src_v,        // 0..479
    input  wire [1:0]  disp_mode,    // 0:Raw 1:Rect+Line 2:Depth
    input  wire [1:0]  cmap_sel,     // 0:Turbo 1:Jet 2:Hot 3:Gray
    input  wire        proc_valid,
    input  wire        cal_locked,
    input  wire signed [7:0] cal_dy_px,   // -16..+16
    input  wire [7:0]  invalid_pct,       // 0..100
    output reg         osd_en,
    output reg  [23:0] osd_rgb
);
    // ---- 字符编码（6-bit，仅包含需要的字符） ----
    localparam [5:0] C_SP  = 6'd0,
                     C_0   = 6'd1,  C_1   = 6'd2,  C_2   = 6'd3,  C_3   = 6'd4,  C_4   = 6'd5,
                     C_5   = 6'd6,  C_6   = 6'd7,  C_7   = 6'd8,  C_8   = 6'd9,  C_9   = 6'd10,
                     C_A   = 6'd11, C_B   = 6'd12, C_C   = 6'd13, C_D   = 6'd14, C_E   = 6'd15,
                     C_G   = 6'd16, C_H   = 6'd17, C_I   = 6'd18, C_J   = 6'd19, C_K   = 6'd20,
                     C_L   = 6'd21, C_M   = 6'd22, C_N   = 6'd23, C_O   = 6'd24, C_P   = 6'd25,
                     C_R   = 6'd26, C_S   = 6'd27, C_T   = 6'd28, C_U   = 6'd29, C_V   = 6'd30,
                     C_W   = 6'd31, C_Y   = 6'd32, C_COL = 6'd33, C_PLS = 6'd34, C_MIN = 6'd35,
                     C_DOT = 6'd36, C_PCT = 6'd37;

    // ---- 绝对值与十进制拆位（低速变化，纯组合无压力） ----
    wire       dy_neg = cal_dy_px[7];
    wire [7:0] dy_abs = dy_neg ? (-cal_dy_px) : cal_dy_px;
    wire [3:0] dy_t   = (dy_abs >= 8'd20) ? 4'd2 : (dy_abs >= 8'd10) ? 4'd1 : 4'd0;
    wire [3:0] dy_o   = dy_abs - (dy_t * 4'd10);

    wire [7:0] inv_c  = (invalid_pct > 8'd99) ? 8'd99 : invalid_pct;
    reg  [3:0] inv_t, inv_o;
    always @(*) begin
        if      (inv_c >= 8'd90) begin inv_t = 4'd9; inv_o = inv_c - 8'd90; end
        else if (inv_c >= 8'd80) begin inv_t = 4'd8; inv_o = inv_c - 8'd80; end
        else if (inv_c >= 8'd70) begin inv_t = 4'd7; inv_o = inv_c - 8'd70; end
        else if (inv_c >= 8'd60) begin inv_t = 4'd6; inv_o = inv_c - 8'd60; end
        else if (inv_c >= 8'd50) begin inv_t = 4'd5; inv_o = inv_c - 8'd50; end
        else if (inv_c >= 8'd40) begin inv_t = 4'd4; inv_o = inv_c - 8'd40; end
        else if (inv_c >= 8'd30) begin inv_t = 4'd3; inv_o = inv_c - 8'd30; end
        else if (inv_c >= 8'd20) begin inv_t = 4'd2; inv_o = inv_c - 8'd20; end
        else if (inv_c >= 8'd10) begin inv_t = 4'd1; inv_o = inv_c - 8'd10; end
        else                     begin inv_t = 4'd0; inv_o = inv_c[3:0];    end
    end

    // ---- 屏幕顶部 y=0..23 为状态栏；文字区 y=4..17 (7行 x 2倍 = 14px) ----
    wire in_bar = (src_v < 11'd24);
    wire in_txt_y = (src_v >= 11'd4) && (src_v < 11'd18);
    wire [2:0] glyph_row = src_v[3:1] - 3'd2;   // 0..6 (因为 src_v=4..17 -> src_v>>1 = 2..8)

    // 左半屏文字起点 x=8 (共 16 字符，每字符 12px -> 192px)
    // 右半屏文字起点 x=408 (共 24 字符，每字符 12px -> 288px)
    wire right_side = (src_h >= 10'd400);
    wire [9:0] rel_x = right_side ? (src_h - 10'd408) : (src_h - 10'd8);
    wire in_txt_x = right_side ? (src_h >= 10'd408 && src_h < 10'd696)
                               : (src_h >= 10'd8   && src_h < 10'd200);

    // rel_x / 12 和 rel_x % 12（用查找表，零除法器）
    reg [4:0] char_idx;
    reg [3:0] char_subx;
    always @(*) begin
        if      (rel_x < 10'd12)  begin char_idx = 5'd0;  char_subx = rel_x - 10'd0;   end
        else if (rel_x < 10'd24)  begin char_idx = 5'd1;  char_subx = rel_x - 10'd12;  end
        else if (rel_x < 10'd36)  begin char_idx = 5'd2;  char_subx = rel_x - 10'd24;  end
        else if (rel_x < 10'd48)  begin char_idx = 5'd3;  char_subx = rel_x - 10'd36;  end
        else if (rel_x < 10'd60)  begin char_idx = 5'd4;  char_subx = rel_x - 10'd48;  end
        else if (rel_x < 10'd72)  begin char_idx = 5'd5;  char_subx = rel_x - 10'd60;  end
        else if (rel_x < 10'd84)  begin char_idx = 5'd6;  char_subx = rel_x - 10'd72;  end
        else if (rel_x < 10'd96)  begin char_idx = 5'd7;  char_subx = rel_x - 10'd84;  end
        else if (rel_x < 10'd108) begin char_idx = 5'd8;  char_subx = rel_x - 10'd96;  end
        else if (rel_x < 10'd120) begin char_idx = 5'd9;  char_subx = rel_x - 10'd108; end
        else if (rel_x < 10'd132) begin char_idx = 5'd10; char_subx = rel_x - 10'd120; end
        else if (rel_x < 10'd144) begin char_idx = 5'd11; char_subx = rel_x - 10'd132; end
        else if (rel_x < 10'd156) begin char_idx = 5'd12; char_subx = rel_x - 10'd144; end
        else if (rel_x < 10'd168) begin char_idx = 5'd13; char_subx = rel_x - 10'd156; end
        else if (rel_x < 10'd180) begin char_idx = 5'd14; char_subx = rel_x - 10'd168; end
        else if (rel_x < 10'd192) begin char_idx = 5'd15; char_subx = rel_x - 10'd180; end
        else if (rel_x < 10'd204) begin char_idx = 5'd16; char_subx = rel_x - 10'd192; end
        else if (rel_x < 10'd216) begin char_idx = 5'd17; char_subx = rel_x - 10'd204; end
        else if (rel_x < 10'd228) begin char_idx = 5'd18; char_subx = rel_x - 10'd216; end
        else if (rel_x < 10'd240) begin char_idx = 5'd19; char_subx = rel_x - 10'd228; end
        else if (rel_x < 10'd252) begin char_idx = 5'd20; char_subx = rel_x - 10'd240; end
        else if (rel_x < 10'd264) begin char_idx = 5'd21; char_subx = rel_x - 10'd252; end
        else if (rel_x < 10'd276) begin char_idx = 5'd22; char_subx = rel_x - 10'd264; end
        else                      begin char_idx = 5'd23; char_subx = rel_x - 10'd276; end
    end

    // ---- 选出当前位置要显示的字符 ----
    reg [5:0] cur_ch;
    always @(*) begin
        cur_ch = C_SP;
        if (!right_side) begin
            // 左半屏：模式指示
            case (disp_mode)
                2'd0: begin // "M0:RAW A+B"
                    case (char_idx)
                        5'd0: cur_ch = C_M;   5'd1: cur_ch = C_0;   5'd2: cur_ch = C_COL;
                        5'd3: cur_ch = C_R;   5'd4: cur_ch = C_A;   5'd5: cur_ch = C_W;
                        5'd6: cur_ch = C_SP;  5'd7: cur_ch = C_A;   5'd8: cur_ch = C_PLS;
                        5'd9: cur_ch = C_B;
                        default: cur_ch = C_SP;
                    endcase
                end
                2'd1: begin // "M1:RECT+LINE"
                    case (char_idx)
                        5'd0:  cur_ch = C_M;   5'd1:  cur_ch = C_1;   5'd2:  cur_ch = C_COL;
                        5'd3:  cur_ch = C_R;   5'd4:  cur_ch = C_E;   5'd5:  cur_ch = C_C;
                        5'd6:  cur_ch = C_T;   5'd7:  cur_ch = C_PLS; 5'd8:  cur_ch = C_L;
                        5'd9:  cur_ch = C_I;   5'd10: cur_ch = C_N;   5'd11: cur_ch = C_E;
                        default: cur_ch = C_SP;
                    endcase
                end
                default: begin // "M2:DEPTH TURBO/JET/HOT/GRAY"
                    case (char_idx)
                        5'd0: cur_ch = C_M;   5'd1: cur_ch = C_2;   5'd2: cur_ch = C_COL;
                        5'd3: cur_ch = C_D;   5'd4: cur_ch = C_E;   5'd5: cur_ch = C_P;
                        5'd6: cur_ch = C_T;   5'd7: cur_ch = C_H;   5'd8: cur_ch = C_SP;
                        5'd9:  cur_ch = (cmap_sel==2'd0) ? C_T : (cmap_sel==2'd1) ? C_J : (cmap_sel==2'd2) ? C_H : C_G;
                        5'd10: cur_ch = (cmap_sel==2'd0) ? C_U : (cmap_sel==2'd1) ? C_E : (cmap_sel==2'd2) ? C_O : C_R;
                        5'd11: cur_ch = (cmap_sel==2'd0) ? C_R : (cmap_sel==2'd1) ? C_T : (cmap_sel==2'd2) ? C_T : C_A;
                        5'd12: cur_ch = (cmap_sel==2'd0) ? C_B : (cmap_sel==2'd3) ? C_Y : C_SP;
                        5'd13: cur_ch = (cmap_sel==2'd0) ? C_O : C_SP;
                        default: cur_ch = C_SP;
                    endcase
                end
            endcase
        end else begin
            // 右半屏：校准与无效点状态
            if (!proc_valid) begin
                // "WAIT CAM..."
                case (char_idx)
                    5'd0: cur_ch = C_W;   5'd1: cur_ch = C_A;   5'd2: cur_ch = C_I;
                    5'd3: cur_ch = C_T;   5'd4: cur_ch = C_SP;  5'd5: cur_ch = C_C;
                    5'd6: cur_ch = C_A;   5'd7: cur_ch = C_M;   5'd8: cur_ch = C_DOT;
                    5'd9: cur_ch = C_DOT; 5'd10: cur_ch = C_DOT;
                    default: cur_ch = C_SP;
                endcase
            end else if (!cal_locked) begin
                // "CAL... DY:+04"
                case (char_idx)
                    5'd0:  cur_ch = C_C;   5'd1:  cur_ch = C_A;   5'd2:  cur_ch = C_L;
                    5'd3:  cur_ch = C_DOT; 5'd4:  cur_ch = C_DOT; 5'd5:  cur_ch = C_DOT;
                    5'd6:  cur_ch = C_SP;  5'd7:  cur_ch = C_D;   5'd8:  cur_ch = C_Y;
                    5'd9:  cur_ch = C_COL;
                    5'd10: cur_ch = dy_neg ? C_MIN : C_PLS;
                    5'd11: cur_ch = C_0 + {2'b00, dy_t};
                    5'd12: cur_ch = C_0 + {2'b00, dy_o};
                    default: cur_ch = C_SP;
                endcase
            end else begin
                // "LOCKED DY:+04 INV:18%"
                case (char_idx)
                    5'd0:  cur_ch = C_L;   5'd1:  cur_ch = C_O;   5'd2:  cur_ch = C_C;
                    5'd3:  cur_ch = C_K;   5'd4:  cur_ch = C_E;   5'd5:  cur_ch = C_D;
                    5'd6:  cur_ch = C_SP;  5'd7:  cur_ch = C_D;   5'd8:  cur_ch = C_Y;
                    5'd9:  cur_ch = C_COL;
                    5'd10: cur_ch = dy_neg ? C_MIN : C_PLS;
                    5'd11: cur_ch = C_0 + {2'b00, dy_t};
                    5'd12: cur_ch = C_0 + {2'b00, dy_o};
                    5'd13: cur_ch = C_SP;
                    5'd14: cur_ch = C_I;   5'd15: cur_ch = C_N;   5'd16: cur_ch = C_V;
                    5'd17: cur_ch = C_COL;
                    5'd18: cur_ch = C_0 + {2'b00, inv_t};
                    5'd19: cur_ch = C_0 + {2'b00, inv_o};
                    5'd20: cur_ch = C_PCT;
                    default: cur_ch = C_SP;
                endcase
            end
        end
    end

    // ---- 5x7 精简点阵 ROM（每行 5 bit，MSB 在左） ----
    function [4:0] font5x7;
        input [5:0] ch;
        input [2:0] row;
        begin
            case ({ch, row})
                // 0
                {C_0,3'd0}: font5x7=5'b01110; {C_0,3'd1}: font5x7=5'b10001; {C_0,3'd2}: font5x7=5'b10011;
                {C_0,3'd3}: font5x7=5'b10101; {C_0,3'd4}: font5x7=5'b11001; {C_0,3'd5}: font5x7=5'b10001; {C_0,3'd6}: font5x7=5'b01110;
                // 1
                {C_1,3'd0}: font5x7=5'b00100; {C_1,3'd1}: font5x7=5'b01100; {C_1,3'd2}: font5x7=5'b00100;
                {C_1,3'd3}: font5x7=5'b00100; {C_1,3'd4}: font5x7=5'b00100; {C_1,3'd5}: font5x7=5'b00100; {C_1,3'd6}: font5x7=5'b01110;
                // 2
                {C_2,3'd0}: font5x7=5'b01110; {C_2,3'd1}: font5x7=5'b10001; {C_2,3'd2}: font5x7=5'b00001;
                {C_2,3'd3}: font5x7=5'b00110; {C_2,3'd4}: font5x7=5'b01000; {C_2,3'd5}: font5x7=5'b10000; {C_2,3'd6}: font5x7=5'b11111;
                // 3
                {C_3,3'd0}: font5x7=5'b11110; {C_3,3'd1}: font5x7=5'b00001; {C_3,3'd2}: font5x7=5'b00001;
                {C_3,3'd3}: font5x7=5'b01110; {C_3,3'd4}: font5x7=5'b00001; {C_3,3'd5}: font5x7=5'b00001; {C_3,3'd6}: font5x7=5'b11110;
                // 4
                {C_4,3'd0}: font5x7=5'b00010; {C_4,3'd1}: font5x7=5'b00110; {C_4,3'd2}: font5x7=5'b01010;
                {C_4,3'd3}: font5x7=5'b10010; {C_4,3'd4}: font5x7=5'b11111; {C_4,3'd5}: font5x7=5'b00010; {C_4,3'd6}: font5x7=5'b00010;
                // 5
                {C_5,3'd0}: font5x7=5'b11111; {C_5,3'd1}: font5x7=5'b10000; {C_5,3'd2}: font5x7=5'b11110;
                {C_5,3'd3}: font5x7=5'b00001; {C_5,3'd4}: font5x7=5'b00001; {C_5,3'd5}: font5x7=5'b10001; {C_5,3'd6}: font5x7=5'b01110;
                // 6
                {C_6,3'd0}: font5x7=5'b01110; {C_6,3'd1}: font5x7=5'b10000; {C_6,3'd2}: font5x7=5'b11110;
                {C_6,3'd3}: font5x7=5'b10001; {C_6,3'd4}: font5x7=5'b10001; {C_6,3'd5}: font5x7=5'b10001; {C_6,3'd6}: font5x7=5'b01110;
                // 7
                {C_7,3'd0}: font5x7=5'b11111; {C_7,3'd1}: font5x7=5'b00001; {C_7,3'd2}: font5x7=5'b00010;
                {C_7,3'd3}: font5x7=5'b00100; {C_7,3'd4}: font5x7=5'b01000; {C_7,3'd5}: font5x7=5'b01000; {C_7,3'd6}: font5x7=5'b01000;
                // 8
                {C_8,3'd0}: font5x7=5'b01110; {C_8,3'd1}: font5x7=5'b10001; {C_8,3'd2}: font5x7=5'b10001;
                {C_8,3'd3}: font5x7=5'b01110; {C_8,3'd4}: font5x7=5'b10001; {C_8,3'd5}: font5x7=5'b10001; {C_8,3'd6}: font5x7=5'b01110;
                // 9
                {C_9,3'd0}: font5x7=5'b01110; {C_9,3'd1}: font5x7=5'b10001; {C_9,3'd2}: font5x7=5'b10001;
                {C_9,3'd3}: font5x7=5'b01111; {C_9,3'd4}: font5x7=5'b00001; {C_9,3'd5}: font5x7=5'b00010; {C_9,3'd6}: font5x7=5'b01100;
                // A
                {C_A,3'd0}: font5x7=5'b01110; {C_A,3'd1}: font5x7=5'b10001; {C_A,3'd2}: font5x7=5'b10001;
                {C_A,3'd3}: font5x7=5'b11111; {C_A,3'd4}: font5x7=5'b10001; {C_A,3'd5}: font5x7=5'b10001; {C_A,3'd6}: font5x7=5'b10001;
                // B
                {C_B,3'd0}: font5x7=5'b11110; {C_B,3'd1}: font5x7=5'b10001; {C_B,3'd2}: font5x7=5'b10001;
                {C_B,3'd3}: font5x7=5'b11110; {C_B,3'd4}: font5x7=5'b10001; {C_B,3'd5}: font5x7=5'b10001; {C_B,3'd6}: font5x7=5'b11110;
                // C
                {C_C,3'd0}: font5x7=5'b01110; {C_C,3'd1}: font5x7=5'b10001; {C_C,3'd2}: font5x7=5'b10000;
                {C_C,3'd3}: font5x7=5'b10000; {C_C,3'd4}: font5x7=5'b10000; {C_C,3'd5}: font5x7=5'b10001; {C_C,3'd6}: font5x7=5'b01110;
                // D
                {C_D,3'd0}: font5x7=5'b11100; {C_D,3'd1}: font5x7=5'b10010; {C_D,3'd2}: font5x7=5'b10001;
                {C_D,3'd3}: font5x7=5'b10001; {C_D,3'd4}: font5x7=5'b10001; {C_D,3'd5}: font5x7=5'b10010; {C_D,3'd6}: font5x7=5'b11100;
                // E
                {C_E,3'd0}: font5x7=5'b11111; {C_E,3'd1}: font5x7=5'b10000; {C_E,3'd2}: font5x7=5'b10000;
                {C_E,3'd3}: font5x7=5'b11110; {C_E,3'd4}: font5x7=5'b10000; {C_E,3'd5}: font5x7=5'b10000; {C_E,3'd6}: font5x7=5'b11111;
                // G
                {C_G,3'd0}: font5x7=5'b01110; {C_G,3'd1}: font5x7=5'b10001; {C_G,3'd2}: font5x7=5'b10000;
                {C_G,3'd3}: font5x7=5'b10111; {C_G,3'd4}: font5x7=5'b10001; {C_G,3'd5}: font5x7=5'b10001; {C_G,3'd6}: font5x7=5'b01110;
                // H
                {C_H,3'd0}: font5x7=5'b10001; {C_H,3'd1}: font5x7=5'b10001; {C_H,3'd2}: font5x7=5'b10001;
                {C_H,3'd3}: font5x7=5'b11111; {C_H,3'd4}: font5x7=5'b10001; {C_H,3'd5}: font5x7=5'b10001; {C_H,3'd6}: font5x7=5'b10001;
                // I
                {C_I,3'd0}: font5x7=5'b01110; {C_I,3'd1}: font5x7=5'b00100; {C_I,3'd2}: font5x7=5'b00100;
                {C_I,3'd3}: font5x7=5'b00100; {C_I,3'd4}: font5x7=5'b00100; {C_I,3'd5}: font5x7=5'b00100; {C_I,3'd6}: font5x7=5'b01110;
                // J
                {C_J,3'd0}: font5x7=5'b00111; {C_J,3'd1}: font5x7=5'b00010; {C_J,3'd2}: font5x7=5'b00010;
                {C_J,3'd3}: font5x7=5'b00010; {C_J,3'd4}: font5x7=5'b10010; {C_J,3'd5}: font5x7=5'b10010; {C_J,3'd6}: font5x7=5'b01100;
                // K
                {C_K,3'd0}: font5x7=5'b10001; {C_K,3'd1}: font5x7=5'b10010; {C_K,3'd2}: font5x7=5'b10100;
                {C_K,3'd3}: font5x7=5'b11000; {C_K,3'd4}: font5x7=5'b10100; {C_K,3'd5}: font5x7=5'b10010; {C_K,3'd6}: font5x7=5'b10001;
                // L
                {C_L,3'd0}: font5x7=5'b10000; {C_L,3'd1}: font5x7=5'b10000; {C_L,3'd2}: font5x7=5'b10000;
                {C_L,3'd3}: font5x7=5'b10000; {C_L,3'd4}: font5x7=5'b10000; {C_L,3'd5}: font5x7=5'b10000; {C_L,3'd6}: font5x7=5'b11111;
                // M
                {C_M,3'd0}: font5x7=5'b10001; {C_M,3'd1}: font5x7=5'b11011; {C_M,3'd2}: font5x7=5'b10101;
                {C_M,3'd3}: font5x7=5'b10101; {C_M,3'd4}: font5x7=5'b10001; {C_M,3'd5}: font5x7=5'b10001; {C_M,3'd6}: font5x7=5'b10001;
                // N
                {C_N,3'd0}: font5x7=5'b10001; {C_N,3'd1}: font5x7=5'b11001; {C_N,3'd2}: font5x7=5'b10101;
                {C_N,3'd3}: font5x7=5'b10011; {C_N,3'd4}: font5x7=5'b10001; {C_N,3'd5}: font5x7=5'b10001; {C_N,3'd6}: font5x7=5'b10001;
                // O
                {C_O,3'd0}: font5x7=5'b01110; {C_O,3'd1}: font5x7=5'b10001; {C_O,3'd2}: font5x7=5'b10001;
                {C_O,3'd3}: font5x7=5'b10001; {C_O,3'd4}: font5x7=5'b10001; {C_O,3'd5}: font5x7=5'b10001; {C_O,3'd6}: font5x7=5'b01110;
                // P
                {C_P,3'd0}: font5x7=5'b11110; {C_P,3'd1}: font5x7=5'b10001; {C_P,3'd2}: font5x7=5'b10001;
                {C_P,3'd3}: font5x7=5'b11110; {C_P,3'd4}: font5x7=5'b10000; {C_P,3'd5}: font5x7=5'b10000; {C_P,3'd6}: font5x7=5'b10000;
                // R
                {C_R,3'd0}: font5x7=5'b11110; {C_R,3'd1}: font5x7=5'b10001; {C_R,3'd2}: font5x7=5'b10001;
                {C_R,3'd3}: font5x7=5'b11110; {C_R,3'd4}: font5x7=5'b10100; {C_R,3'd5}: font5x7=5'b10010; {C_R,3'd6}: font5x7=5'b10001;
                // S
                {C_S,3'd0}: font5x7=5'b01111; {C_S,3'd1}: font5x7=5'b10000; {C_S,3'd2}: font5x7=5'b10000;
                {C_S,3'd3}: font5x7=5'b01110; {C_S,3'd4}: font5x7=5'b00001; {C_S,3'd5}: font5x7=5'b00001; {C_S,3'd6}: font5x7=5'b11110;
                // T
                {C_T,3'd0}: font5x7=5'b11111; {C_T,3'd1}: font5x7=5'b00100; {C_T,3'd2}: font5x7=5'b00100;
                {C_T,3'd3}: font5x7=5'b00100; {C_T,3'd4}: font5x7=5'b00100; {C_T,3'd5}: font5x7=5'b00100; {C_T,3'd6}: font5x7=5'b00100;
                // U
                {C_U,3'd0}: font5x7=5'b10001; {C_U,3'd1}: font5x7=5'b10001; {C_U,3'd2}: font5x7=5'b10001;
                {C_U,3'd3}: font5x7=5'b10001; {C_U,3'd4}: font5x7=5'b10001; {C_U,3'd5}: font5x7=5'b10001; {C_U,3'd6}: font5x7=5'b01110;
                // V
                {C_V,3'd0}: font5x7=5'b10001; {C_V,3'd1}: font5x7=5'b10001; {C_V,3'd2}: font5x7=5'b10001;
                {C_V,3'd3}: font5x7=5'b10001; {C_V,3'd4}: font5x7=5'b10001; {C_V,3'd5}: font5x7=5'b01010; {C_V,3'd6}: font5x7=5'b00100;
                // W
                {C_W,3'd0}: font5x7=5'b10001; {C_W,3'd1}: font5x7=5'b10001; {C_W,3'd2}: font5x7=5'b10001;
                {C_W,3'd3}: font5x7=5'b10101; {C_W,3'd4}: font5x7=5'b10101; {C_W,3'd5}: font5x7=5'b11011; {C_W,3'd6}: font5x7=5'b10001;
                // Y
                {C_Y,3'd0}: font5x7=5'b10001; {C_Y,3'd1}: font5x7=5'b10001; {C_Y,3'd2}: font5x7=5'b01010;
                {C_Y,3'd3}: font5x7=5'b00100; {C_Y,3'd4}: font5x7=5'b00100; {C_Y,3'd5}: font5x7=5'b00100; {C_Y,3'd6}: font5x7=5'b00100;
                // :
                {C_COL,3'd1}: font5x7=5'b00100; {C_COL,3'd2}: font5x7=5'b00100;
                {C_COL,3'd4}: font5x7=5'b00100; {C_COL,3'd5}: font5x7=5'b00100;
                // +
                {C_PLS,3'd1}: font5x7=5'b00100; {C_PLS,3'd2}: font5x7=5'b00100; {C_PLS,3'd3}: font5x7=5'b11111;
                {C_PLS,3'd4}: font5x7=5'b00100; {C_PLS,3'd5}: font5x7=5'b00100;
                // -
                {C_MIN,3'd3}: font5x7=5'b11111;
                // .
                {C_DOT,3'd5}: font5x7=5'b00100; {C_DOT,3'd6}: font5x7=5'b00100;
                // %
                {C_PCT,3'd0}: font5x7=5'b11001; {C_PCT,3'd1}: font5x7=5'b11010; {C_PCT,3'd2}: font5x7=5'b00100;
                {C_PCT,3'd3}: font5x7=5'b00100; {C_PCT,3'd4}: font5x7=5'b01011; {C_PCT,3'd5}: font5x7=5'b10011;
                default: font5x7 = 5'b00000;
            endcase
        end
    endfunction

    wire [4:0] glyph_bits = font5x7(cur_ch, glyph_row);
    wire       px_on      = in_txt_y && in_txt_x && (char_subx < 4'd10) &&
                            glyph_bits[3'd4 - char_subx[3:1]];

    wire [23:0] left_fg   = (disp_mode == 2'd0) ? 24'hffffff :
                            (disp_mode == 2'd1) ? 24'h00ffff : 24'hffff00;
    wire [23:0] right_fg  = (!proc_valid) ? 24'hffaa00 :
                            (!cal_locked) ? 24'hffff00 : 24'h00ff66;
    wire [23:0] fg_color  = right_side ? right_fg : left_fg;

    always @(posedge lcd_pclk or negedge lcd_rst_n) begin
        if (!lcd_rst_n) begin
            osd_en  <= 1'b0;
            osd_rgb <= 24'h000000;
        end else begin
            osd_en  <= in_bar;
            if (in_bar) begin
                if (src_v == 11'd23)
                    osd_rgb <= 24'h404040;      // 底部 1px 灰色分割线
                else if (px_on)
                    osd_rgb <= fg_color;
                else
                    osd_rgb <= 24'h10141c;      // 深蓝灰不透明底栏
            end else begin
                osd_rgb <= 24'h000000;
            end
        end
    end
endmodule
