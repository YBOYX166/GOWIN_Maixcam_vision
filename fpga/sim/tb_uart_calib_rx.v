`timescale 1ns / 1ps

module tb_uart_calib_rx;
    // 用较低分频 (CLK_HZ=1_152_000, BAUD=115_200 -> 10 cycles/bit) 加速仿真
    localparam integer CLK_HZ = 1_152_000;
    localparam integer BAUD   = 115_200;
    localparam integer BIT_CYC = CLK_HZ / BAUD;

    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg rst_n = 1'b0;
    reg uart_rx = 1'b1;

    wire host_cal_en, host_swap_lr, host_cfg_pulse;
    wire [1:0] host_mode_req;
    wire [7:0] host_cal_seq;
    wire signed [27:0] la00, la01, la02, la10, la11, la12, la20, la21, la22;
    wire signed [27:0] rb00, rb01, rb02, rb10, rb11, rb12, rb20, rb21, rb22;

    uart_calib_rx #(
        .CLK_HZ (CLK_HZ),
        .BAUD   (BAUD)
    ) dut (
        .clk            (clk),
        .rst_n          (rst_n),
        .uart_rx        (uart_rx),
        .host_cal_en    (host_cal_en),
        .host_swap_lr   (host_swap_lr),
        .host_mode_req  (host_mode_req),
        .host_cal_seq   (host_cal_seq),
        .host_cfg_pulse (host_cfg_pulse),
        .la00(la00), .la01(la01), .la02(la02),
        .la10(la10), .la11(la11), .la12(la12),
        .la20(la20), .la21(la21), .la22(la22),
        .rb00(rb00), .rb01(rb01), .rb02(rb02),
        .rb10(rb10), .rb11(rb11), .rb12(rb12),
        .rb20(rb20), .rb21(rb21), .rb22(rb22)
    );

    integer pulse_cnt = 0;
    always @(posedge clk) begin
        if (host_cfg_pulse) pulse_cnt = pulse_cnt + 1;
    end

    task send_byte;
        input [7:0] b;
        integer k;
        begin
            uart_rx = 1'b0; // start bit
            repeat (BIT_CYC) @(posedge clk);
            for (k = 0; k < 8; k = k + 1) begin
                uart_rx = b[k];
                repeat (BIT_CYC) @(posedge clk);
            end
            uart_rx = 1'b1; // stop bit
            repeat (BIT_CYC) @(posedge clk);
        end
    endtask

    reg [7:0] pkt [0:83];
    integer i, csum;
    integer err = 0;

    task put_i32;
        input integer idx;
        input signed [31:0] val;
        begin
            pkt[idx+0] = val[31:24];
            pkt[idx+1] = val[23:16];
            pkt[idx+2] = val[15:8];
            pkt[idx+3] = val[7:0];
        end
    endtask

    initial begin
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (10) @(posedge clk);

        // 1. 构造合法 84 字节 'MCA2' 包（含负数系数）
        pkt[0] = "M"; pkt[1] = "C"; pkt[2] = "A"; pkt[3] = "2";
        pkt[4] = 8'h2A;               // seq = 42
        pkt[5] = 8'b0000_1111;        // cal_en=1, swap_lr=1, mode_req=3

        // H_A_inv (9 个系数)
        put_i32(6,   4123); put_i32(10,   -315); put_i32(14,  -123456);
        put_i32(18,   298); put_i32(22,   4050); put_i32(26,    89123);
        put_i32(30,    -3); put_i32(34,      2); put_i32(38,     4096);

        // H_B_inv (9 个系数)
        put_i32(42,  4011); put_i32(46,    210); put_i32(50,    45000);
        put_i32(54,  -225); put_i32(58,   4112); put_i32(62,   -77777);
        put_i32(66,     4); put_i32(70,     -1); put_i32(74,     4096);

        csum = 0;
        for (i = 0; i <= 77; i = i + 1) csum = (csum + pkt[i]) & 16'hFFFF;
        pkt[78] = csum[15:8];
        pkt[79] = csum[7:0];
        pkt[80] = 8'h55; pkt[81] = 8'hAA; pkt[82] = 8'h0D; pkt[83] = 8'h0A;

        // 先发几个噪声字节测试帧头重同步
        send_byte(8'h00);
        send_byte(8'h4D); // 假 'M'
        for (i = 0; i < 84; i = i + 1) send_byte(pkt[i]);
        repeat (20) @(posedge clk);

        if (pulse_cnt !== 1) begin $display("[FAIL] pulse_cnt=%0d != 1", pulse_cnt); err = err + 1; end
        if (!host_cal_en || !host_swap_lr || host_mode_req !== 2'd3 || host_cal_seq !== 8'h2A) begin
            $display("[FAIL] flags/seq mismatch: en=%b swap=%b mode=%d seq=%h",
                     host_cal_en, host_swap_lr, host_mode_req, host_cal_seq);
            err = err + 1;
        end
        if (la00 !== 28'sd4123 || la01 !== -28'sd315 || la02 !== -28'sd123456 ||
            la10 !== 28'sd298  || la11 !== 28'sd4050 || la12 !==  28'sd89123  ||
            la20 !== -28'sd3   || la21 !== 28'sd2    || la22 !==  28'sd4096) begin
            $display("[FAIL] LA mismatch: %0d %0d %0d / %0d %0d %0d / %0d %0d %0d",
                     la00, la01, la02, la10, la11, la12, la20, la21, la22);
            err = err + 1;
        end
        if (rb00 !== 28'sd4011 || rb01 !== 28'sd210  || rb02 !==  28'sd45000  ||
            rb10 !== -28'sd225 || rb11 !== 28'sd4112 || rb12 !== -28'sd77777  ||
            rb20 !== 28'sd4    || rb21 !== -28'sd1   || rb22 !==  28'sd4096) begin
            $display("[FAIL] RB mismatch: %0d %0d %0d / %0d %0d %0d / %0d %0d %0d",
                     rb00, rb01, rb02, rb10, rb11, rb12, rb20, rb21, rb22);
            err = err + 1;
        end

        // 2. 破坏校验和，验证绝不会误触发更新
        pkt[4]  = 8'h99;
        pkt[79] = pkt[79] ^ 8'hFF;
        for (i = 0; i < 84; i = i + 1) send_byte(pkt[i]);
        repeat (20) @(posedge clk);

        if (pulse_cnt !== 1 || host_cal_seq !== 8'h2A) begin
            $display("[FAIL] bad checksum was accepted! pulse_cnt=%0d seq=%h", pulse_cnt, host_cal_seq);
            err = err + 1;
        end

        if (err == 0)
            $display("[PASS] tb_uart_calib_rx passed all 18-coeff + bad-csum checks!");
        else
            $display("[FAIL] tb_uart_calib_rx failed with %0d errors", err);
        $finish;
    end
endmodule
