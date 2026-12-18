// =====================================================================
// ddr3_fb_writer —— SPI 像素流 -> 256bit DDR3 突发写
//   源 480x400 RGB565（也支持 RGB888/GRAY8，内部转 RGB565）
//   16 个像素拼成 256bit（pixel0 在低 16bit），一帧 12000 拍
//   两个 DDR3 帧缓存：base = wr_bank ? 12000 : 0
// =====================================================================
`timescale 1ns / 1ps
module ddr3_fb_writer #(
    parameter [15:0] SRC_W = 16'd400,
    parameter [15:0] SRC_H = 16'd480,
    parameter [28:0] BASE_OFS = 29'd0
) (
    input  wire         clk,
    input  wire         rst_n,

    input  wire         hdr_valid,
    input  wire [15:0]  hdr_w,
    input  wire [15:0]  hdr_h,
    input  wire [1:0]   hdr_fmt,
    input  wire [1:0]   hdr_bpp,
    input  wire [31:0]  hdr_bytes,
    input  wire         pix_valid,
    input  wire [7:0]   pix_byte,
    input  wire         frame_done,

    input  wire         disp_bank_sync,   // LCD 当前显示 bank（100MHz 域）
    input  wire         beat_ack,         // 仲裁器已接收一拍

    output wire         beat_req,
    output wire [28:0]  beat_addr,
    output wire [255:0] beat_data,

    output reg          frame_ready,
    output reg          ready_bank,
    output reg          wr_bank,
    output reg          wr_ok,
    output wire [31:0]  pix_count_dbg
);

    localparam [31:0] FRAME_PIX   = SRC_W * SRC_H;
    localparam [28:0] FRAME_BEATS = (SRC_W * SRC_H) / 16;  // 12000

    reg [1:0]  bpp_r;
    reg [15:0] x, y;
    reg [1:0]  phase;
    reg [31:0] pix_count;
    reg [7:0]  r8, g8, lo8;
    reg [255:0] beat_shift;
    reg [3:0]  beat_cnt;
    reg [28:0] beat_idx;
    reg        frame_pending;

    wire [15:0] v565 = {pix_byte, lo8};
    wire        is_last_byte = (bpp_r == 2'd3 && phase == 2'd2) ||
                               (bpp_r == 2'd2 && phase == 2'd1) ||
                               (bpp_r == 2'd1);
    wire [15:0] next_pix = (bpp_r == 2'd3) ? {r8[7:3], g8[7:2], pix_byte[7:3]} :
                           (bpp_r == 2'd2) ? v565 :
                                             {pix_byte[7:3], pix_byte[7:2], pix_byte[7:3]};

    // 一拍完成后的 256bit（新像素放低 16bit，pixel0 在最低）
    wire [255:0] beat_new = {next_pix, beat_shift[255:16]};
    wire         beat_push = (pix_valid && wr_ok && is_last_byte &&
                              (beat_cnt == 4'd15));
    // The DDR3 IP user address is a 32-bit WORD address and one BL8 burst of the
    // 256-bit user interface occupies 8 words, so consecutive beats advance by 8
    // (the old code stepped by 1 and made every burst overlap the previous one).
    wire [28:0]  beat_base  = (BASE_OFS + (wr_bank ? FRAME_BEATS : 29'd0)) << 3;
    wire [28:0]  beat_waddr = beat_base + {beat_idx[25:0], 3'b000};

    // 4 拍小 FIFO
    reg [255:0] bf_data [0:3];
    reg [28:0]  bf_addr [0:3];
    reg [1:0]   bf_wp, bf_rp;
    reg [2:0]   bf_cnt;

    wire bf_full  = (bf_cnt == 3'd4);
    wire bf_empty = (bf_cnt == 3'd0);
    wire pop = beat_ack && !bf_empty;
    wire push = beat_push && (!bf_full || pop) && beat_idx < FRAME_BEATS;
    assign beat_req  = !bf_empty;
    assign beat_data = bf_data[bf_rp];
    assign beat_addr = bf_addr[bf_rp];

    assign pix_count_dbg = pix_count;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bpp_r       <= 2'd0;
            x           <= 16'd0;
            y           <= 16'd0;
            phase       <= 2'd0;
            pix_count   <= 32'd0;
            r8          <= 8'd0;
            g8          <= 8'd0;
            lo8         <= 8'd0;
            beat_shift  <= 256'd0;
            beat_cnt    <= 4'd0;
            beat_idx    <= 29'd0;
            frame_pending <= 1'b0;
            frame_ready <= 1'b0;
            ready_bank  <= 1'b0;
            wr_bank     <= 1'b1;     // 第一帧写 bank1，LCD 先显示彩条
            wr_ok       <= 1'b0;
            bf_wp       <= 2'd0;
            bf_rp       <= 2'd0;
            bf_cnt      <= 3'd0;
        end else begin
            case ({push,pop})
                2'b10: bf_cnt <= bf_cnt + 1'b1;
                2'b01: bf_cnt <= bf_cnt - 1'b1;
                default: bf_cnt <= bf_cnt;
            endcase
            if (pop) bf_rp <= bf_rp + 1'b1;
            if (push) begin
                bf_data[bf_wp] <= beat_new;
                bf_addr[bf_wp] <= beat_waddr;
                bf_wp <= bf_wp + 1'b1;
            end
            // Drop the entire frame on overflow or a write outside its bank.
            if (beat_push && !push) wr_ok <= 1'b0;

            if (hdr_valid) begin
                bpp_r       <= hdr_bpp;
                x           <= 16'd0;
                y           <= 16'd0;
                phase       <= 2'd0;
                pix_count   <= 32'd0;
                beat_shift  <= 256'd0;
                beat_cnt    <= 4'd0;
                beat_idx    <= 29'd0;
                wr_ok       <= !frame_pending && bf_empty && (wr_bank != disp_bank_sync);
            end else if (pix_valid && wr_ok) begin
                case (bpp_r)
                    2'd3: begin
                        if (phase == 2'd0) begin r8 <= pix_byte; phase <= 2'd1; end
                        else if (phase == 2'd1) begin g8 <= pix_byte; phase <= 2'd2; end
                        else phase <= 2'd0;
                    end
                    2'd2: begin
                        if (phase == 2'd0) begin lo8 <= pix_byte; phase <= 2'd1; end
                        else phase <= 2'd0;
                    end
                    default: phase <= 2'd0;
                endcase

                if (is_last_byte) begin
                    pix_count <= pix_count + 1'b1;
                    beat_shift <= beat_new;
                    if (beat_cnt == 4'd15) begin
                        beat_cnt <= 4'd0;
                        beat_idx <= beat_idx + 1'b1;
                    end else begin
                        beat_cnt <= beat_cnt + 1'b1;
                    end
                    if (x == SRC_W - 1'b1) begin
                        x <= 16'd0;
                        y <= (y == SRC_H - 1'b1) ? 16'd0 : y + 1'b1;
                    end else begin
                        x <= x + 1'b1;
                    end
                end
            end

            if (frame_done) begin
                if (wr_ok && pix_count == FRAME_PIX && beat_idx == FRAME_BEATS && phase == 0)
                    frame_pending <= 1'b1;
                wr_ok <= 1'b0;
            end

            // 等最后一拍也写进 DDR3 再切 bank
            if (frame_pending && bf_empty && !beat_req) begin
                ready_bank    <= wr_bank;
                frame_ready   <= 1'b1;
                wr_bank       <= ~wr_bank;
                frame_pending <= 1'b0;
            end
        end
    end
endmodule
