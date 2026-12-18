// =====================================================================
// lcd_x2 —— 800x480 RGB TTL 时序 + 2x 最近邻放大读地址
//
//   源帧缓存：400x240 RGB565，行宽 512，双 bank（18bit 地址）
//     rd_addr = {disp_bank, vcnt[8:1], hcnt[9:1]}
//   即 LCD 的 (x,y) 读源图 (x/2, y/2)，每个源像素显示 2x2。
//
//   没有有效帧时显示 8 条彩条（和旧工程一致，方便确认屏/时序正常）。
// =====================================================================
`timescale 1ns / 1ps

module lcd_x2 #(
    parameter H_ACTIVE = 800,
    parameter H_FP     = 40,
    parameter H_SYNC   = 128,
    parameter H_BP     = 88,
    parameter H_TOTAL  = 1056,
    parameter V_ACTIVE = 480,
    parameter V_FP     = 10,
    parameter V_SYNC   = 2,
    parameter V_BP     = 33,
    parameter V_TOTAL  = 525,
    parameter H_POL    = 0,
    parameter V_POL    = 0
) (
    input  wire        pclk,
    input  wire        rst_n,
    input  wire [15:0] rd_data,
    input  wire        frame_valid,
    input  wire        disp_bank,
    output wire [17:0] rd_addr,
    output reg  [23:0] lcd_rgb,
    output wire        lcd_de,
    output wire        lcd_hs,
    output wire        lcd_vs,
    output wire        lcd_clk,
    output wire        frame_start
);

    assign lcd_clk     = ~pclk;
    assign frame_start = (hcnt == H_TOTAL - 1) && (vcnt == V_TOTAL - 1);

    reg [10:0] hcnt;
    reg [9:0]  vcnt;

    always @(posedge pclk or negedge rst_n) begin
        if (!rst_n) begin
            hcnt <= 11'd0;
            vcnt <= 10'd0;
        end else if (hcnt == H_TOTAL - 1) begin
            hcnt <= 11'd0;
            vcnt <= (vcnt == V_TOTAL - 1) ? 10'd0 : vcnt + 1'b1;
        end else begin
            hcnt <= hcnt + 1'b1;
        end
    end

    wire de = (hcnt < H_ACTIVE) && (vcnt < V_ACTIVE);
    wire hs = (hcnt >= H_ACTIVE + H_FP) && (hcnt < H_ACTIVE + H_FP + H_SYNC);
    wire vs = (vcnt >= V_ACTIVE + V_FP) && (vcnt < V_ACTIVE + V_FP + V_SYNC);

    // 400x240 -> 800x480：每个源像素读 2 次
    assign rd_addr = de ? {disp_bank, vcnt[8:1], hcnt[9:1]} : 18'd0;

    reg de_r, hs_r, vs_r;
    always @(posedge pclk or negedge rst_n) begin
        if (!rst_n) begin
            de_r <= 1'b0;
            hs_r <= 1'b1;
            vs_r <= 1'b1;
        end else begin
            de_r <= de;
            hs_r <= (H_POL ? hs : ~hs);
            vs_r <= (V_POL ? vs : ~vs);
        end
    end

    // 无有效帧时的彩条
    reg [23:0] test_rgb;
    always @(*) begin
        case (hcnt[9:7])
            3'd0: test_rgb = 24'hFFFFFF;
            3'd1: test_rgb = 24'hFFFF00;
            3'd2: test_rgb = 24'h00FFFF;
            3'd3: test_rgb = 24'h00FF00;
            3'd4: test_rgb = 24'hFF00FF;
            3'd5: test_rgb = 24'hFF0000;
            3'd6: test_rgb = 24'h0000FF;
            default: test_rgb = 24'h000000;
        endcase
    end

    // RGB565 -> RGB888（bit replication，屏是 24bit TTL）
    wire [4:0]  r5 = rd_data[15:11];
    wire [5:0]  g6 = rd_data[10:5];
    wire [4:0]  b5 = rd_data[4:0];
    wire [7:0]  r8 = {r5, r5[4:2]};
    wire [7:0]  g8 = {g6, g6[5:4]};
    wire [7:0]  b8 = {b5, b5[4:2]};
    wire [23:0] rgb888 = {r8, g8, b8};

    always @(*) begin
        if (!frame_valid)
            lcd_rgb = de_r ? test_rgb : 24'h000000;
        else
            lcd_rgb = de_r ? rgb888 : 24'h000000;
    end

    assign lcd_de = de_r;
    assign lcd_hs = hs_r;
    assign lcd_vs = vs_r;

endmodule
