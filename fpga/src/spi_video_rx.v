// =====================================================================
// spi_video_rx —— 一路 SPI 视频输入：SPI 从机 + 包解析 + DDR3 写
//   800x480 RGB565；输出 256bit/拍 到 DDR3 仲裁器
// =====================================================================
`timescale 1ns / 1ps
module spi_video_rx #(
    parameter [28:0] BASE_OFS = 29'd0
) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         sck,
    input  wire         mosi,
    input  wire         cs_n,
    input  wire         disp_bank_sync,
    input  wire         beat_ack,

    output wire         beat_req,
    output wire [28:0]  beat_addr,
    output wire [255:0] beat_data,
    output wire         frame_ready,
    output wire         ready_bank,
    output wire         wr_bank,
    output wire         wr_ok,

    // debug counters
    output reg  [31:0]  dbg_bytes,
    output reg  [31:0]  dbg_hdr,
    output reg  [31:0]  dbg_done,
    output reg  [31:0]  dbg_crc,
    output reg  [31:0]  dbg_magic,
    output wire [31:0]  dbg_pix,
    output wire [15:0]  dbg_hdr_w,
    output wire [15:0]  dbg_hdr_h,
    output reg  [7:0]   dbg_last,      // last raw SPI byte (diagnostic)
    output reg  [15:0]  dbg_csfalls,   // CS falling edges (diagnostic)
    output reg  [15:0]  dbg_aa,        // count of 0xAA bytes (diagnostic)
    output reg  [15:0]  dbg_nz,        // count of non-zero bytes
    output reg  [15:0]  dbg_ff,        // count of 0xFF bytes
    output wire         frame_evt      // pulse when a frame HDR is accepted
);

    wire [7:0] spi_byte;
    wire       spi_valid;
    spi_slave u_spi (
        .clk   (clk),
        .rst_n (rst_n),
        .sck   (sck),
        .mosi  (mosi),
        .cs_n  (cs_n),
        .data  (spi_byte),
        .valid (spi_valid)
    );

    wire        hdr_valid;
    wire [15:0] hdr_w, hdr_h;
    wire [1:0]  hdr_fmt, hdr_bpp;
    wire [31:0] hdr_bytes;
    wire        pix_valid;
    wire [7:0]  pix_byte;
    wire        frame_done;
    wire [15:0] end_chunks;
    wire        crc_err, frame_active, unswap_ovf;
    wire        magic_seen;
    reg  [31:0] pix_dbg_r;

    spi_pkt_rx #(
        .SRC_W       (16'd400),
        .SRC_H       (16'd480),
        .PAYLOAD_MAX (16'd4068)
    ) u_pkt (
        .clk          (clk),
        .rst_n        (rst_n),
        .raw_valid    (spi_valid),
        .raw_byte     (spi_byte),
        .hdr_valid    (hdr_valid),
        .hdr_w        (hdr_w),
        .hdr_h        (hdr_h),
        .hdr_fmt      (hdr_fmt),
        .hdr_bpp      (hdr_bpp),
        .hdr_bytes    (hdr_bytes),
        .pix_valid    (pix_valid),
        .pix_byte     (pix_byte),
        .frame_done   (frame_done),
        .end_chunks   (end_chunks),
        .crc_err      (crc_err),
        .magic_seen   (magic_seen),
        .last_hdr_w   (dbg_hdr_w),
        .last_hdr_h   (dbg_hdr_h),
        .frame_active (frame_active),
        .unswap_ovf   (unswap_ovf)
    );

    wire [31:0] pix_count_dbg;

    ddr3_fb_writer #(
        .SRC_W    (16'd400),
        .SRC_H    (16'd480),
        .BASE_OFS (BASE_OFS)
    ) u_fbw (
        .clk            (clk),
        .rst_n          (rst_n),
        .hdr_valid      (hdr_valid),
        .hdr_w          (hdr_w),
        .hdr_h          (hdr_h),
        .hdr_fmt        (hdr_fmt),
        .hdr_bpp        (hdr_bpp),
        .hdr_bytes      (hdr_bytes),
        .pix_valid      (pix_valid),
        .pix_byte       (pix_byte),
        .frame_done     (frame_done),
        .disp_bank_sync (disp_bank_sync),
        .beat_ack       (beat_ack),
        .beat_req       (beat_req),
        .beat_addr      (beat_addr),
        .beat_data      (beat_data),
        .frame_ready    (frame_ready),
        .ready_bank     (ready_bank),
        .wr_bank        (wr_bank),
        .wr_ok          (wr_ok),
        .pix_count_dbg  (pix_count_dbg)
    );

    assign dbg_pix = pix_count_dbg;
    assign frame_evt = hdr_valid;

    reg cs_d;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin cs_d <= 1'b1; dbg_csfalls <= 16'd0; dbg_aa <= 16'd0; dbg_last <= 8'd0; dbg_nz <= 16'd0; dbg_ff <= 16'd0; end
        else begin
            cs_d <= cs_n;
            if (cs_d && !cs_n) dbg_csfalls <= dbg_csfalls + 1'b1;
            if (spi_valid) begin
                dbg_last <= spi_byte;
                if (spi_byte == 8'hAA) dbg_aa <= dbg_aa + 1'b1;
                if (spi_byte != 8'h00) dbg_nz <= dbg_nz + 1'b1;
                if (spi_byte == 8'hFF) dbg_ff <= dbg_ff + 1'b1;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            dbg_bytes <= 32'd0; dbg_hdr <= 32'd0;
            dbg_done  <= 32'd0; dbg_crc <= 32'd0; dbg_magic <= 32'd0;
        end else begin
            if (spi_valid)  dbg_bytes <= dbg_bytes + 1'b1;
            if (hdr_valid)  dbg_hdr   <= dbg_hdr + 1'b1;
            if (frame_done) dbg_done  <= dbg_done + 1'b1;
            if (crc_err)    dbg_crc   <= dbg_crc + 1'b1;
            if (magic_seen) dbg_magic <= dbg_magic + 1'b1;
        end
    end

endmodule
