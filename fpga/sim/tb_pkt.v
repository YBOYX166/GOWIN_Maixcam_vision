// =====================================================================
// tb_pkt —— spi_pkt_rx + fb_writer 自检
//
//   4x2 小帧（帧头 SRC_W=4/SRC_H=2）：
//     HDR  : w=4 h=2 fmt=0 bpp=3 bytes=24
//     DATA : 8 个 RGB888 像素（24 字节）
//     END  : chunks=1
//   分别用三种线上字节序（正常 / 2 字节交换 / 4 字节交换）各发一帧，
//   检查 frame_done、bank 翻转、8 个像素的写地址和数据。
//   最后发一帧 CRC 错，确认不会 frame_done。
// =====================================================================
`timescale 1ns / 1ps
`define CLK_HALF 5.0

module tb_pkt;

    // ---------------- 时钟 / 复位 ----------------
    reg clk = 0;
    always #(`CLK_HALF) clk = ~clk;

    reg rst_n = 0;

    // ---------------- DUT ----------------
    reg         raw_valid = 0;
    reg  [7:0]  raw_byte  = 0;

    wire        hdr_valid;
    wire [15:0] hdr_w, hdr_h;
    wire [1:0]  hdr_fmt, hdr_bpp;
    wire [31:0] hdr_bytes;
    wire        pix_valid;
    wire [7:0]  pix_byte;
    wire        frame_done;
    wire [15:0] end_chunks;
    wire        crc_err;
    wire        frame_active;
    wire        unswap_ovf;

    reg         disp_bank_sync = 0;

    wire        ram_wr_en;
    wire [17:0] ram_wr_addr;
    wire [15:0] ram_wr_data;
    wire        frame_ready;
    wire        ready_bank;
    wire        wr_bank;
    wire        wr_ok;
    wire [31:0] pix_count_dbg;

    spi_pkt_rx #(
        .SRC_W       (16'd4),
        .SRC_H       (16'd2),
        .PAYLOAD_MAX (16'd4068)
    ) u_pkt (
        .clk        (clk),
        .rst_n      (rst_n),
        .raw_valid  (raw_valid),
        .raw_byte   (raw_byte),
        .hdr_valid  (hdr_valid),
        .hdr_w      (hdr_w),
        .hdr_h      (hdr_h),
        .hdr_fmt    (hdr_fmt),
        .hdr_bpp    (hdr_bpp),
        .hdr_bytes  (hdr_bytes),
        .pix_valid  (pix_valid),
        .pix_byte   (pix_byte),
        .frame_done (frame_done),
        .end_chunks (end_chunks),
        .crc_err    (crc_err),
        .frame_active(frame_active),
        .unswap_ovf (unswap_ovf)
    );

    fb_writer #(
        .SRC_W (16'd4),
        .SRC_H (16'd2)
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
        .end_chunks     (end_chunks),
        .disp_bank_sync (disp_bank_sync),
        .ram_wr_en      (ram_wr_en),
        .ram_wr_addr    (ram_wr_addr),
        .ram_wr_data    (ram_wr_data),
        .frame_ready    (frame_ready),
        .ready_bank     (ready_bank),
        .wr_bank        (wr_bank),
        .wr_ok          (wr_ok),
        .pix_count_dbg  (pix_count_dbg)
    );

    // ---------------- 写监视 ----------------
    reg [15:0] mem [0:262143];
    integer    wr_cnt;
    reg [17:0] wr_addr_hist [0:31];
    reg [15:0] wr_data_hist [0:31];

    always @(posedge clk) begin
        if (ram_wr_en) begin
            mem[ram_wr_addr] <= ram_wr_data;
            if (wr_cnt < 32) begin
                wr_addr_hist[wr_cnt] <= ram_wr_addr;
                wr_data_hist[wr_cnt] <= ram_wr_data;
            end
            wr_cnt <= wr_cnt + 1;
        end
    end

    // ---------------- 协议常量 ----------------
    reg [7:0] pkt [0:4095];
    reg [7:0] pl  [0:63];

    reg [1:0] wmode;          // 0=正常 1=2字节交换 2=4字节交换

    // CRC16/CCITT-FALSE 单字节
    function [15:0] crc16_byte;
        input [15:0] c;
        input [7:0]  b;
        integer i;
        reg [15:0] x;
        reg fb;
        begin
            x = c;
            for (i = 7; i >= 0; i = i - 1) begin
                fb = x[15] ^ b[i];
                x  = {x[14:0], 1'b0} ^ (fb ? 16'h1021 : 16'h0000);
            end
            crc16_byte = x;
        end
    endfunction

    // 组一包（逻辑顺序），再按 wmode 做线上字节序变换
    task build_pkt;
        input [7:0]  t;
        input [7:0]  s;
        input [15:0] ix;
        input [15:0] ln;
        integer i;
        reg [15:0] c;
        reg [7:0] tmp;
        begin
            for (i = 0; i < 4096; i = i + 1)
                pkt[i] = 8'h00;

            for (i = 0; i < 16; i = i + 1)
                pkt[i] = 8'hAA;
            pkt[16] = 8'hA5; pkt[17] = 8'h5A;
            pkt[18] = 8'hC3; pkt[19] = 8'h3C;
            pkt[20] = t;
            pkt[21] = s;
            pkt[22] = ix[7:0];
            pkt[23] = ix[15:8];
            pkt[24] = ln[7:0];
            pkt[25] = ln[15:8];
            for (i = 0; i < ln; i = i + 1)
                pkt[26 + i] = pl[i];

            // CRC 覆盖 magic..payload
            c = 16'hFFFF;
            for (i = 16; i < 26 + ln; i = i + 1)
                c = crc16_byte(c, pkt[i]);
            pkt[26 + ln]     = c[15:8];
            pkt[26 + ln + 1] = c[7:0];

            // 线上字节序
            if (wmode == 2'd2) begin
                for (i = 0; i < 4096; i = i + 4) begin
                    tmp = pkt[i];   pkt[i]   = pkt[i+3];
                    pkt[i+3] = tmp;
                    tmp = pkt[i+1]; pkt[i+1] = pkt[i+2];
                    pkt[i+2] = tmp;
                end
            end else if (wmode == 2'd1) begin
                for (i = 0; i < 4096; i = i + 2) begin
                    tmp = pkt[i]; pkt[i] = pkt[i+1]; pkt[i+1] = tmp;
                end
            end
        end
    endtask

    // 按 40 个 clk 一个字节送入（模拟 26MHz SPI 下的字节间隔）
    task send_pkt;
        integer i;
        begin
            for (i = 0; i < 4096; i = i + 1) begin
                raw_byte  = pkt[i];
                raw_valid = 1'b1;
                @(posedge clk);
                raw_valid = 1'b0;
                repeat (39) @(posedge clk);
            end
        end
    endtask

    // ---------------- 期望像素 ----------------
    // 8 个 RGB888 像素：{R,G,B}
    // 期望 RGB444：{R[7:4],G[7:4],B[7:4]}
    reg [7:0] px [0:23];
    reg [15:0] exp565 [0:7];

    task setup_pixels;
        integer i;
        begin
            px[0]=8'h11; px[1]=8'h22; px[2]=8'h33;
            px[3]=8'h44; px[4]=8'h55; px[5]=8'h66;
            px[6]=8'h77; px[7]=8'h88; px[8]=8'h99;
            px[9]=8'hAA; px[10]=8'hBB; px[11]=8'hCC;
            px[12]=8'h1F; px[13]=8'h2E; px[14]=8'h3D;
            px[15]=8'h4C; px[16]=8'h5B; px[17]=8'h6A;
            px[18]=8'h79; px[19]=8'h88; px[20]=8'h97;
            px[21]=8'hA6; px[22]=8'hB5; px[23]=8'hC4;
            for (i = 0; i < 8; i = i + 1)
                exp565[i] = {px[i*3][7:3], px[i*3+1][7:2], px[i*3+2][7:3]};
        end
    endtask

    // ---------------- 错误计数 ----------------
    integer errors = 0;

    task expect_fail;
        input [255:0] msg;
        begin
            errors = errors + 1;
            $display("  [FAIL] %0s", msg);
        end
    endtask

    // 发一帧：HDR + DATA + END
    task send_frame;
        input [1:0] mode;
        input [7:0] seq;
        input       flip_crc;
        integer i;
        begin
            wmode = mode;

            // HDR
            pl[0]=8'd4;  pl[1]=8'd0;   // w=4
            pl[2]=8'd2;  pl[3]=8'd0;   // h=2
            pl[4]=8'd0;  pl[5]=8'd3;   // fmt=0 bpp=3
            pl[6]=8'd24; pl[7]=8'd0; pl[8]=8'd0; pl[9]=8'd0; // bytes=24
            pl[10]=8'd44; pl[11]=8'd1; // fps*10=300
            build_pkt(8'h01, seq, 16'd0, 16'd12);
            if (flip_crc) pkt[26+12+1] = ~pkt[26+12+1];
            send_pkt;

            // DATA
            for (i = 0; i < 24; i = i + 1)
                pl[i] = px[i];
            build_pkt(8'h02, seq, 16'd1, 16'd24);
            if (flip_crc) pkt[26+24+1] = ~pkt[26+24+1];
            send_pkt;

            // END
            pl[0]=8'd1; pl[1]=8'd0; // chunks=1
            build_pkt(8'h03, seq, 16'd2, 16'd2);
            if (flip_crc) pkt[26+2+1] = ~pkt[26+2+1];
            send_pkt;
        end
    endtask

    // ---------------- 主流程 ----------------
    integer i;
    integer base;
    reg [17:0] exp_addr;

    initial begin
        setup_pixels;
        wr_cnt = 0;
        rst_n  = 0;
        repeat (20) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        // ---------------- 第 1 帧：正常字节序 ----------------
        $display("=== frame 1: normal byte order ===");
        wr_cnt = 0;
        send_frame(2'd0, 8'd1, 1'b0);
        repeat (50) @(posedge clk);

        if (wr_cnt != 8) expect_fail("frame1: wr_cnt != 8");
        if (pix_count_dbg != 8) expect_fail("frame1: pix_count != 8");
        if (!frame_ready) expect_fail("frame1: frame_ready=0");
        if (ready_bank != 1'b1) expect_fail("frame1: ready_bank != 1");
        if (wr_bank != 1'b0) expect_fail("frame1: wr_bank != 0");
        for (i = 0; i < 8; i = i + 1) begin
            exp_addr = {1'b1, 7'b0, i[2], 7'b0, i[1:0]};
            if (wr_addr_hist[i] !== exp_addr)
                expect_fail("frame1: addr mismatch");
            if (wr_data_hist[i] !== exp565[i])
                expect_fail("frame1: data mismatch");
        end

        // 模拟 LCD 在 frame_start 切到 bank1
        disp_bank_sync = 1'b1;
        repeat (5) @(posedge clk);

        // ---------------- 第 2 帧：4 字节交换 ----------------
        $display("=== frame 2: 4-byte swapped ===");
        wr_cnt = 0;
        send_frame(2'd2, 8'd2, 1'b0);
        repeat (50) @(posedge clk);

        if (wr_cnt != 8) expect_fail("frame2: wr_cnt != 8");
        if (ready_bank != 1'b0) expect_fail("frame2: ready_bank != 0");
        for (i = 0; i < 8; i = i + 1) begin
            exp_addr = {1'b0, 7'b0, i[2], 7'b0, i[1:0]};
            if (wr_addr_hist[i] !== exp_addr)
                expect_fail("frame2: addr mismatch");
            if (wr_data_hist[i] !== exp565[i])
                expect_fail("frame2: data mismatch");
        end

        // 模拟 LCD 切到 bank0
        disp_bank_sync = 1'b0;
        repeat (5) @(posedge clk);

        // ---------------- 第 3 帧：2 字节交换 ----------------
        $display("=== frame 3: 2-byte swapped ===");
        wr_cnt = 0;
        send_frame(2'd1, 8'd3, 1'b0);
        repeat (50) @(posedge clk);
        if (wr_cnt != 8) expect_fail("frame3: wr_cnt != 8");
        if (!frame_ready) expect_fail("frame3: frame_ready=0");

        // ---------------- 第 4 帧：CRC 错 ----------------
        $display("=== frame 4: CRC error (must NOT complete) ===");
        disp_bank_sync = 1'b1;
        repeat (5) @(posedge clk);
        wr_cnt = 0;
        send_frame(2'd0, 8'd4, 1'b1);
        repeat (50) @(posedge clk);
        if (frame_active) expect_fail("frame4: frame_active should be 0");

        // ---------------- 第 5 帧：恢复 ----------------
        $display("=== frame 5: recovery ===");
        wr_cnt = 0;
        send_frame(2'd0, 8'd5, 1'b0);
        repeat (50) @(posedge clk);
        if (wr_cnt != 8) expect_fail("frame5: wr_cnt != 8");

        if (errors == 0) begin
            $display("RESULT: PASS");
        end else begin
            $display("RESULT: FAIL (%0d errors)", errors);
        end
        $finish;
    end

    // 超时保护
    initial begin
        #30_000_000;
        $display("RESULT: FAIL (timeout)");
        $finish;
    end

endmodule
