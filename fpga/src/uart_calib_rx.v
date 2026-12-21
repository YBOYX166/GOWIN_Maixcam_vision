// =====================================================================
// uart_calib_rx —— 115200 bps USB_UART_RX (N13) 上位机完整标定矩阵下发接收器
//   - 直接运行在现有 100MHz ddr_clk 域（0 新增时钟域、0 IDDR、零影响 DDR3）
//   - 接收 84 字节 'MCA2' 二进制包（~7.3 ms 传完）：
//       [0..3]   : 'M','C','A','2'
//       [4]      : seq (u8)
//       [5]      : flags ([0]=host_cal_en, [1]=host_swap_lr, [3:2]=mode_req)
//       [6..41]  : H_A_inv[0..8] (9 x int32 BE, 取低 28-bit Q12，Rect->Raw)
//       [42..77] : H_B_inv[0..8] (9 x int32 BE, 取低 28-bit Q12，Rect->Raw)
//       [78..79] : csum16 (sum of bytes 0..77 mod 65536, u16 BE)
//       [80..83] : 0x55, 0xAA, 0x0D, 0x0A
//   - 校验通过后单拍原子更新全部 18 个单应矩阵系数 + swap_lr + host_cal_en
// =====================================================================
`timescale 1ns / 1ps

module uart_calib_rx #(
    parameter integer CLK_HZ   = 100_000_000,
    parameter integer BAUD     = 115_200
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        uart_rx,

    output reg         host_cal_en,
    output reg         host_swap_lr,
    output reg  [1:0]  host_mode_req,
    output reg  [7:0]  host_cal_seq,
    output reg         host_cfg_pulse,

    // 18 个动态 3x3 单应矩阵系数（Q12，默认单位阵）
    output reg  signed [27:0] la00, la01, la02,
    output reg  signed [27:0] la10, la11, la12,
    output reg  signed [27:0] la20, la21, la22,
    output reg  signed [27:0] rb00, rb01, rb02,
    output reg  signed [27:0] rb10, rb11, rb12,
    output reg  signed [27:0] rb20, rb21, rb22
);
    localparam integer BIT_TICKS  = CLK_HZ / BAUD;        // 868 @ 100MHz/115200
    localparam integer HALF_TICKS = BIT_TICKS / 2;        // 434
    localparam integer TO_TICKS   = CLK_HZ / 50;          // 20ms 帧间超时自动复位

    // ---------------- 1. 115200 8N1 UART 字节接收 ----------------
    reg [2:0]  rx_sync;
    reg [1:0]  ust;
    reg [15:0] ucnt;
    reg [2:0]  ubit;
    reg [7:0]  ushift;
    reg [7:0]  rx_byte;
    reg        rx_valid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_sync  <= 3'b111;
            ust      <= 2'd0;
            ucnt     <= 16'd0;
            ubit     <= 3'd0;
            ushift   <= 8'd0;
            rx_byte  <= 8'd0;
            rx_valid <= 1'b0;
        end else begin
            rx_sync  <= {rx_sync[1:0], uart_rx};
            rx_valid <= 1'b0;
            case (ust)
                2'd0: begin // IDLE: 检测起始位下降沿
                    if (rx_sync[2] && !rx_sync[1]) begin
                        ucnt <= 16'd0;
                        ust  <= 2'd1;
                    end
                end
                2'd1: begin // START 中心采样
                    if (ucnt == HALF_TICKS - 1) begin
                        if (!rx_sync[1]) begin
                            ucnt <= 16'd0;
                            ubit <= 3'd0;
                            ust  <= 2'd2;
                        end else begin
                            ust  <= 2'd0; // 毛刺
                        end
                    end else begin
                        ucnt <= ucnt + 16'd1;
                    end
                end
                2'd2: begin // 8 个数据位 (LSB first)
                    if (ucnt == BIT_TICKS - 1) begin
                        ucnt   <= 16'd0;
                        ushift <= {rx_sync[1], ushift[7:1]};
                        if (ubit == 3'd7) ust <= 2'd3;
                        else ubit <= ubit + 3'd1;
                    end else begin
                        ucnt <= ucnt + 16'd1;
                    end
                end
                2'd3: begin // STOP 位
                    if (ucnt == BIT_TICKS - 1) begin
                        if (rx_sync[1]) begin
                            rx_byte  <= ushift;
                            rx_valid <= 1'b1;
                        end
                        ust <= 2'd0;
                    end else begin
                        ucnt <= ucnt + 16'd1;
                    end
                end
            endcase
        end
    end

    // ---------------- 2. 84 字节 'MCA2' 协议帧解析 ----------------
    reg [6:0]  bidx;
    reg [21:0] to_cnt;
    reg [15:0] csum;
    reg [7:0]  p_seq, p_flags;
    reg [15:0] p_csum;
    reg [31:0] w_cur;
    reg [4:0]  w_idx;
    reg signed [27:0] h_buf [0:17];

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bidx <= 7'd0; to_cnt <= 22'd0; csum <= 16'd0;
            p_seq <= 8'd0; p_flags <= 8'd0; p_csum <= 16'd0;
            w_cur <= 32'd0; w_idx <= 5'd0;
            host_cal_en <= 1'b0; host_swap_lr <= 1'b0;
            host_mode_req <= 2'd0; host_cal_seq <= 8'd0;
            host_cfg_pulse <= 1'b0;
            // 默认单位阵 (Q12)
            la00 <= 28'sd4096; la01 <= 28'sd0;    la02 <= 28'sd0;
            la10 <= 28'sd0;    la11 <= 28'sd4096; la12 <= 28'sd0;
            la20 <= 28'sd0;    la21 <= 28'sd0;    la22 <= 28'sd4096;
            rb00 <= 28'sd4096; rb01 <= 28'sd0;    rb02 <= 28'sd0;
            rb10 <= 28'sd0;    rb11 <= 28'sd4096; rb12 <= 28'sd0;
            rb20 <= 28'sd0;    rb21 <= 28'sd0;    rb22 <= 28'sd4096;
            for (i = 0; i < 18; i = i + 1) h_buf[i] <= 28'sd0;
        end else begin
            host_cfg_pulse <= 1'b0;

            if (bidx != 7'd0) begin
                if (rx_valid) to_cnt <= 22'd0;
                else if (to_cnt >= TO_TICKS) begin
                    bidx   <= 7'd0;
                    to_cnt <= 22'd0;
                end else begin
                    to_cnt <= to_cnt + 22'd1;
                end
            end

            if (rx_valid) begin
                to_cnt <= 22'd0;
                case (bidx)
                    7'd0: begin
                        if (rx_byte == 8'h4D) begin csum <= 16'h004D; bidx <= 7'd1; end // 'M'
                        else bidx <= 7'd0;
                    end
                    7'd1: begin
                        if (rx_byte == 8'h43) begin csum <= csum + 16'h0043; bidx <= 7'd2; end // 'C'
                        else if (rx_byte == 8'h4D) begin csum <= 16'h004D; bidx <= 7'd1; end
                        else bidx <= 7'd0;
                    end
                    7'd2: begin
                        if (rx_byte == 8'h41) begin csum <= csum + 16'h0041; bidx <= 7'd3; end // 'A'
                        else if (rx_byte == 8'h4D) begin csum <= 16'h004D; bidx <= 7'd1; end
                        else bidx <= 7'd0;
                    end
                    7'd3: begin
                        if (rx_byte == 8'h32) begin csum <= csum + 16'h0032; bidx <= 7'd4; end // '2'
                        else if (rx_byte == 8'h4D) begin csum <= 16'h004D; bidx <= 7'd1; end
                        else bidx <= 7'd0;
                    end
                    7'd4: begin p_seq   <= rx_byte; csum <= csum + {8'd0, rx_byte}; bidx <= 7'd5; end
                    7'd5: begin p_flags <= rx_byte; csum <= csum + {8'd0, rx_byte}; w_idx <= 5'd0; bidx <= 7'd6; end

                    7'd78: begin p_csum[15:8] <= rx_byte; bidx <= 7'd79; end
                    7'd79: begin p_csum[7:0]  <= rx_byte; bidx <= 7'd80; end
                    7'd80: bidx <= (rx_byte == 8'h55) ? 7'd81 : 7'd0;
                    7'd81: bidx <= (rx_byte == 8'hAA) ? 7'd82 : 7'd0;
                    7'd82: bidx <= (rx_byte == 8'h0D) ? 7'd83 : 7'd0;
                    7'd83: begin
                        if (rx_byte == 8'h0A && csum == p_csum) begin
                            host_cal_en    <= p_flags[0];
                            host_swap_lr   <= p_flags[1];
                            host_mode_req  <= p_flags[3:2];
                            host_cal_seq   <= p_seq;
                            host_cfg_pulse <= 1'b1;
                            la00 <= h_buf[0];  la01 <= h_buf[1];  la02 <= h_buf[2];
                            la10 <= h_buf[3];  la11 <= h_buf[4];  la12 <= h_buf[5];
                            la20 <= h_buf[6];  la21 <= h_buf[7];  la22 <= h_buf[8];
                            rb00 <= h_buf[9];  rb01 <= h_buf[10]; rb02 <= h_buf[11];
                            rb10 <= h_buf[12]; rb11 <= h_buf[13]; rb12 <= h_buf[14];
                            rb20 <= h_buf[15]; rb21 <= h_buf[16]; rb22 <= h_buf[17];
                        end
                        bidx <= 7'd0;
                    end

                    default: begin
                        // bytes 6..77: 18 个 int32 大端字
                        if (bidx >= 7'd6 && bidx <= 7'd77) begin
                            csum  <= csum + {8'd0, rx_byte};
                            w_cur <= {w_cur[23:0], rx_byte};
                            if ((bidx - 7'd6) % 4 == 3) begin
                                h_buf[w_idx] <= $signed({w_cur[19:0], rx_byte});
                                w_idx        <= w_idx + 5'd1;
                            end
                            bidx <= bidx + 7'd1;
                        end else begin
                            bidx <= 7'd0;
                        end
                    end
                endcase
            end
        end
    end
endmodule
