// =====================================================================
// tb_spi_full —— SPI 从机 + 包解析 + 帧缓存写入 全链路自检
//
//   4x2 小帧，RGB888，8 个像素：
//     1) 正常字节序   -> 写 bank1，frame_done
//     2) 4 字节交换   -> 写 bank0，frame_done
//   同时验证 CS 分帧、前导/魔数、CRC、双 bank。
// =====================================================================
`timescale 1ns / 1ps

module tb_spi_full;

    reg clk = 0;
    always #5.0 clk = ~clk;      // 100MHz

    reg rst_n = 0;

    // ---------------- SPI 物理层 ----------------
    reg sck = 0;
    reg mosi = 0;
    reg cs_n = 1;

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

    // ---------------- 解析 ----------------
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

    spi_pkt_rx #(
        .SRC_W       (16'd4),
        .SRC_H       (16'd2),
        .PAYLOAD_MAX (16'd4068)
    ) u_pkt (
        .clk        (clk),
        .rst_n      (rst_n),
        .raw_valid  (spi_valid),
        .raw_byte   (spi_byte),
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

    // ---------------- 写缓存 ----------------
    reg         disp_bank_sync = 0;
    wire        ram_wr_en;
    wire [17:0] ram_wr_addr;
    wire [15:0] ram_wr_data;
    wire        frame_ready;
    wire        ready_bank;
    wire        wr_bank;
    wire        wr_ok;
    wire [31:0] pix_count_dbg;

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

    // ---------------- 协议 ----------------
    reg [7:0] pkt [0:4095];
    reg [7:0] pl  [0:63];
    reg [1:0] wmode;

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

    task build_pkt;
        input [7:0]  t;
        input [7:0]  s;
        input [15:0] ix;
        input [15:0] ln;
        integer i;
        reg [15:0] c;
        reg [7:0] tmp;
        begin
            for (i = 0; i < 4096; i = i + 1) pkt[i] = 8'h00;
            for (i = 0; i < 16; i = i + 1) pkt[i] = 8'hAA;
            pkt[16]=8'hA5; pkt[17]=8'h5A; pkt[18]=8'hC3; pkt[19]=8'h3C;
            pkt[20]=t; pkt[21]=s;
            pkt[22]=ix[7:0]; pkt[23]=ix[15:8];
            pkt[24]=ln[7:0]; pkt[25]=ln[15:8];
            for (i = 0; i < ln; i = i + 1) pkt[26+i] = pl[i];

            c = 16'hFFFF;
            for (i = 16; i < 26 + ln; i = i + 1) c = crc16_byte(c, pkt[i]);
            pkt[26+ln]   = c[15:8];
            pkt[26+ln+1] = c[7:0];

            if (wmode == 2'd2) begin
                for (i = 0; i < 4096; i = i + 4) begin
                    tmp=pkt[i]; pkt[i]=pkt[i+3]; pkt[i+3]=tmp;
                    tmp=pkt[i+1]; pkt[i+1]=pkt[i+2]; pkt[i+2]=tmp;
                end
            end else if (wmode == 2'd1) begin
                for (i = 0; i < 4096; i = i + 2) begin
                    tmp=pkt[i]; pkt[i]=pkt[i+1]; pkt[i+1]=tmp;
                end
            end
        end
    endtask

    // 模式 0：SCK 空闲低，上升沿采样
    task send_bit;
        input b;
        begin
            mosi = b;
            #10 sck = 1;
            #20 sck = 0;
            #10;
        end
    endtask

    task send_byte_spi;
        input [7:0] b;
        integer i;
        begin
            for (i = 7; i >= 0; i = i - 1) send_bit(b[i]);
        end
    endtask

    task send_pkt_spi;
        integer i;
        begin
            cs_n = 0;
            #100;
            for (i = 0; i < 4096; i = i + 1)
                send_byte_spi(pkt[i]);
            #100;
            cs_n = 1;
            #200;
        end
    endtask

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

    task send_frame;
        input [1:0] mode;
        input [7:0] seq;
        integer i;
        begin
            wmode = mode;
            // HDR
            pl[0]=8'd4;  pl[1]=8'd0;
            pl[2]=8'd2;  pl[3]=8'd0;
            pl[4]=8'd0;  pl[5]=8'd3;
            pl[6]=8'd24; pl[7]=8'd0; pl[8]=8'd0; pl[9]=8'd0;
            pl[10]=8'd44; pl[11]=8'd1;
            build_pkt(8'h01, seq, 16'd0, 16'd12);
            send_pkt_spi;
            // DATA
            for (i = 0; i < 24; i = i + 1) pl[i] = px[i];
            build_pkt(8'h02, seq, 16'd1, 16'd24);
            send_pkt_spi;
            // END
            pl[0]=8'd1; pl[1]=8'd0;
            build_pkt(8'h03, seq, 16'd2, 16'd2);
            send_pkt_spi;
        end
    endtask

    integer errors = 0;
    integer i;
    reg [17:0] exp_addr;

    initial begin
        setup_pixels;
        wr_cnt = 0;
        rst_n = 0;
        repeat (20) @(posedge clk);
        rst_n = 1;
        #200;

        // ---- 第 1 帧：正常字节序 ----
        $display("=== full chain frame 1: normal ===");
        wr_cnt = 0;
        send_frame(2'd0, 8'd1);
        repeat (50) @(posedge clk);
        if (wr_cnt != 8) begin
            $display("  [FAIL] wr_cnt=%0d", wr_cnt); errors = errors + 1;
        end
        if (!frame_ready) begin
            $display("  [FAIL] frame_ready=0"); errors = errors + 1;
        end
        if (ready_bank != 1'b1) begin
            $display("  [FAIL] ready_bank=%0d", ready_bank); errors = errors + 1;
        end
        for (i = 0; i < 8; i = i + 1) begin
            exp_addr = {1'b1, 7'b0, i[2], 7'b0, i[1:0]};
            if (wr_addr_hist[i] !== exp_addr) begin
                $display("  [FAIL] frame1 addr[%0d]=%05x exp=%05x", i, wr_addr_hist[i], exp_addr);
                errors = errors + 1;
            end
            if (wr_data_hist[i] !== exp565[i]) begin
                $display("  [FAIL] frame1 data[%0d]=%04x exp=%04x", i, wr_data_hist[i], exp565[i]);
                errors = errors + 1;
            end
        end

        disp_bank_sync = 1'b1;
        repeat (5) @(posedge clk);

        // ---- 第 2 帧：4 字节交换 ----
        $display("=== full chain frame 2: 4-byte swap ===");
        wr_cnt = 0;
        send_frame(2'd2, 8'd2);
        repeat (50) @(posedge clk);
        if (wr_cnt != 8) begin
            $display("  [FAIL] wr_cnt=%0d", wr_cnt); errors = errors + 1;
        end
        if (ready_bank != 1'b0) begin
            $display("  [FAIL] ready_bank=%0d", ready_bank); errors = errors + 1;
        end
        for (i = 0; i < 8; i = i + 1) begin
            exp_addr = {1'b0, 7'b0, i[2], 7'b0, i[1:0]};
            if (wr_addr_hist[i] !== exp_addr) begin
                $display("  [FAIL] frame2 addr[%0d]=%05x exp=%05x", i, wr_addr_hist[i], exp_addr);
                errors = errors + 1;
            end
            if (wr_data_hist[i] !== exp565[i]) begin
                $display("  [FAIL] frame2 data[%0d]=%04x exp=%04x", i, wr_data_hist[i], exp565[i]);
                errors = errors + 1;
            end
        end

        if (errors == 0) $display("RESULT: PASS");
        else             $display("RESULT: FAIL (%0d errors)", errors);
        $finish;
    end

    initial begin
        #20_000_000;
        $display("RESULT: FAIL (timeout)");
        $finish;
    end

endmodule
