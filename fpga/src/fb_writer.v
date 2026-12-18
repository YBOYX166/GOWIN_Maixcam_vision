// =====================================================================
// fb_writer —— 把 spi_pkt_rx 的像素字节流写成 16bit RGB565 帧缓存
//
//   * 源图固定 400x240，行宽 512（地址 = {bank, y[7:0], x[8:0]}，纯拼接）
//   * 帧缓存是 RGB565（16bit），不是 RGB444；LCD 端再展开到 24bit
//   * 双 bank：写 bank 与 LCD 正在显示的 bank 分开；一帧收完且校验通过
//     才把 ready_bank 交给 LCD，LCD 在 frame_start 才切换 -> 不撕裂
//   * 支持 RGB888 / RGB565(小端) / GRAY8 三种输入，统一存成 RGB565
//   * 如果下一个 HDR 到来时 wr_bank 正好是 LCD 正在显示的 bank，则丢弃
//     这一帧（等 LCD 切过去），不会写花正在显示的画面
// =====================================================================
`timescale 1ns / 1ps

module fb_writer #(
    parameter [15:0] SRC_W = 16'd400,
    parameter [15:0] SRC_H = 16'd240
) (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        hdr_valid,
    input  wire [15:0] hdr_w,
    input  wire [15:0] hdr_h,
    input  wire [1:0]  hdr_fmt,
    input  wire [1:0]  hdr_bpp,
    input  wire [31:0] hdr_bytes,

    input  wire        pix_valid,
    input  wire [7:0]  pix_byte,

    input  wire        frame_done,
    input  wire [15:0] end_chunks,

    input  wire        disp_bank_sync,   // LCD 正在显示的 bank（已同步到 clk）

    output reg         ram_wr_en,
    output reg  [17:0] ram_wr_addr,
    output reg  [15:0] ram_wr_data,

    output reg         frame_ready,      // 至少有一帧完整图像
    output reg         ready_bank,
    output reg         wr_bank,
    output reg         wr_ok,
    output reg  [31:0] pix_count_dbg
);

    localparam [31:0] FRAME_PIX = SRC_W * SRC_H;

    reg [1:0]  fmt_r, bpp_r;
    reg [31:0] bytes_r;
    reg [15:0] x, y;
    reg [1:0]  phase;
    reg [31:0] pix_count;

    reg [7:0]  r8, g8;
    reg [7:0]  lo8;

    wire [15:0] v565 = {pix_byte, lo8};

    wire       is_last_byte = (bpp_r == 2'd3 && phase == 2'd2) ||
                              (bpp_r == 2'd2 && phase == 2'd1) ||
                              (bpp_r == 2'd1);

    wire [15:0] next_pix = (bpp_r == 2'd3) ? {r8[7:3], g8[7:2], pix_byte[7:3]} :
                           (bpp_r == 2'd2) ? v565 :
                                             {pix_byte[7:3], pix_byte[7:2], pix_byte[7:3]};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            fmt_r     <= 2'd0;
            bpp_r     <= 2'd0;
            bytes_r   <= 32'd0;
            x         <= 16'd0;
            y         <= 16'd0;
            phase     <= 2'd0;
            pix_count <= 32'd0;
            r8        <= 8'd0;
            g8        <= 8'd0;
            lo8       <= 8'd0;
            ram_wr_en <= 1'b0;
            ram_wr_addr <= 18'd0;
            ram_wr_data <= 16'd0;
            wr_bank     <= 1'b1;      // 第一帧写 bank1，LCD 先显示 bank0 彩条
            ready_bank  <= 1'b0;
            frame_ready <= 1'b0;
            wr_ok       <= 1'b0;
            pix_count_dbg <= 32'd0;
        end else begin
            ram_wr_en <= 1'b0;

            if (hdr_valid) begin
                fmt_r     <= hdr_fmt;
                bpp_r     <= hdr_bpp;
                bytes_r   <= hdr_bytes;
                x         <= 16'd0;
                y         <= 16'd0;
                phase     <= 2'd0;
                pix_count <= 32'd0;
                // 只有当前写 bank 不是 LCD 正在显示的 bank 才允许写
                wr_ok     <= (wr_bank != disp_bank_sync);
            end else if (pix_valid && wr_ok) begin
                // ---------------- 字节相位 ----------------
                case (bpp_r)
                    2'd3: begin
                        if (phase == 2'd0) begin
                            r8    <= pix_byte;
                            phase <= 2'd1;
                        end else if (phase == 2'd1) begin
                            g8    <= pix_byte;
                            phase <= 2'd2;
                        end else begin
                            phase <= 2'd0;
                        end
                    end
                    2'd2: begin
                        if (phase == 2'd0) begin
                            lo8   <= pix_byte;
                            phase <= 2'd1;
                        end else begin
                            phase <= 2'd0;
                        end
                    end
                    default: begin
                        phase <= 2'd0;
                    end
                endcase

                // ---------------- 一个像素收齐 ----------------
                if (is_last_byte) begin
                    ram_wr_en   <= 1'b1;
                    ram_wr_addr <= {wr_bank, y[7:0], x[8:0]};
                    ram_wr_data <= next_pix;
                    pix_count   <= pix_count + 1'b1;
                    pix_count_dbg <= pix_count + 1'b1;
                    if (x == SRC_W - 1'b1) begin
                        x <= 16'd0;
                        y <= (y == SRC_H - 1'b1) ? 16'd0 : y + 1'b1;
                    end else begin
                        x <= x + 1'b1;
                    end
                end
            end

            // ---------------- 一帧结束 ----------------
            if (frame_done) begin
                if (wr_ok && (pix_count == FRAME_PIX)) begin
                    ready_bank  <= wr_bank;
                    frame_ready <= 1'b1;
                    wr_bank     <= ~wr_bank;
                end
                wr_ok <= 1'b0;
            end
        end
    end

endmodule
