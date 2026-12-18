// =====================================================================
// spi_slave —— MaixCAM2 SPI2 从机接收（模式 0，MSB first，8bit）
//
// 采样方式：100MHz 过采样，SCK/MOSI 各 2 级同步后取上升沿。
//   - 2 级同步对 SCK 和 MOSI 的延迟相同，所以在检测到 SCK 上升沿的
//     那一拍采样 mosi_s[0]，拿到的正是该 SCK 沿上的数据（相位抵消）。
//   - CS 用异步复位：CS 一拉低立刻清 bit 计数器，不会因为同步延迟
//     错过第一个 SCK 沿。CS 释放是异步的，但第一个 SCK 沿远晚于它。
//   - 26MHz 下 100MHz 有 3.85 个采样点/bit，20MHz 下 5 个，13MHz 下 7.7 个。
//   - 建议实际使用 20MHz（5x）或 13MHz（7.7x）；26MHz 是余量最小的上限。
// =====================================================================
`timescale 1ns / 1ps

module spi_slave (
    input  wire       clk,        // 150MHz
    input  wire       rst_n,      // 同步复位（低有效）
    input  wire       sck,        // 来自 MaixCAM2 B20
    input  wire       mosi,       // 来自 MaixCAM2 B18
    input  wire       cs_n,       // 来自 MaixCAM2 B21，低有效

    output reg  [7:0] data,       // 收到的字节
    output reg        valid       // 单拍脉冲
);

    // ---------------- 输入同步 ----------------
    reg [1:0] sck_s;
    reg [1:0] mosi_s;
    reg [1:0] cs_s;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sck_s  <= 2'b00;
            mosi_s <= 2'b00;
            cs_s   <= 2'b11;
        end else begin
            sck_s  <= {sck_s[0],  sck};
            mosi_s <= {mosi_s[0], mosi};
            cs_s   <= {cs_s[0],   cs_n};
        end
    end

    wire sck_rise = sck_s[0] & ~sck_s[1];
    wire cs_fall  = cs_s[1] & ~cs_s[0];   // CS 下降沿（同步后）
    wire cs_act   = ~cs_s[1];             // CS 低有效（同步后）

    // ---------------- 位计数 / 移位 ----------------
    // CS 下降沿同步后清 bit 计数；CS 低期间才接收 SCK。
    reg [2:0] bit_cnt;
    reg [7:0] sh;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bit_cnt <= 3'd0;
            sh      <= 8'd0;
            data    <= 8'd0;
            valid   <= 1'b0;
        end else if (cs_fall) begin
            bit_cnt <= 3'd0;
            sh      <= 8'd0;
            valid   <= 1'b0;
        end else begin
            valid <= 1'b0;
            if (cs_act && sck_rise) begin
                sh <= {sh[6:0], mosi_s[0]};
                if (bit_cnt == 3'd7) begin
                    data    <= {sh[6:0], mosi_s[0]};
                    valid   <= 1'b1;
                    bit_cnt <= 3'd0;
                end else begin
                    bit_cnt <= bit_cnt + 1'b1;
                end
            end
        end
    end

endmodule
