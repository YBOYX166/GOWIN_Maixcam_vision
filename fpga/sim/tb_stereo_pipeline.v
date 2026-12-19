// =====================================================================
// tb_stereo_pipeline —— 全 FPGA 双目自动极线校准 + 校正 + Census 深度伪热力图
//                       端到端自检仿真（含 DDR3 仲裁与 LCD 优先门控测试）
// =====================================================================
`timescale 1ns / 1ps

module tb_stereo_pipeline;
    localparam [9:0]  W          = 10'd128;
    localparam [9:0]  H          = 10'd48;
    localparam [9:0]  LBEATS     = 10'd8;        // 128 / 16
    localparam [28:0] FBEATS     = 29'd384;      // 48 * 8
    localparam [28:0] RAW_A_BASE = 29'd0;
    localparam [28:0] RAW_B_BASE = 29'd768;
    localparam [28:0] RECT_A_BASE= 29'd1536;
    localparam [28:0] RECT_B_BASE= 29'd2304;
    localparam [28:0] DEPTH_BASE = 29'd3072;

    reg clk = 1'b0;
    always #5 clk = ~clk;   // 100 MHz

    reg rst_n = 1'b0;
    reg frame_ready_a = 1'b0, ready_bank_a = 1'b0;
    reg frame_ready_b = 1'b0, ready_bank_b = 1'b0;
    reg recal_req = 1'b0;

    // 模拟周期性 LCD 读请求与 lcd_rd_busy 门控
    reg         lcd_rd_busy = 1'b0;
    reg         lcd_rd_req  = 1'b0;
    reg  [28:0] lcd_rd_addr = 29'd0;
    wire        lcd_rd_ack, lcd_rd_valid;
    wire [255:0] lcd_rd_data;

    // 后台引擎接口
    wire        bg_rd_req, bg_rd_ack, bg_rd_valid;
    wire [28:0] bg_rd_addr;
    wire [255:0] bg_rd_data;
    wire        bg_wr_req, bg_wr_ack;
    wire [28:0] bg_wr_addr;
    wire [255:0] bg_wr_data;

    wire        proc_busy, proc_ready, proc_bank, cal_locked;
    wire signed [19:0] cal_dy_q12;
    wire signed [15:0] cal_droll_q12;
    wire signed [4:0]  cal_dy_left, cal_dy_right;
    wire [7:0]         invalid_pct;

    // DDR3 IP 行为模型接口
    wire [2:0]   ddr_cmd;
    wire         ddr_cmd_en;
    wire [28:0]  ddr_addr;
    wire         ddr_wr_en, ddr_wr_end;
    wire [255:0] ddr_wr_data;
    wire [31:0]  ddr_wmask;
    wire         ddr_burst, ddr_sr, ddr_ref;
    reg          ddr_cmd_ready = 1'b1;
    reg          ddr_wr_rdy    = 1'b1;
    reg  [255:0] ddr_ip_rd_data = 256'd0;
    reg          ddr_ip_rd_valid = 1'b0;

    // 简易 DDR3 内存（按拍寻址：beat_idx = addr >> 3）
    reg [255:0] mem [0:4095];

    always @(posedge clk) begin
        ddr_ip_rd_valid <= 1'b0;
        if (ddr_cmd_en && ddr_cmd_ready) begin
            if (ddr_cmd == 3'b000 && ddr_wr_en) begin
                mem[ddr_addr[14:3]] <= ddr_wr_data;
            end else if (ddr_cmd == 3'b001) begin
                ddr_ip_rd_data  <= mem[ddr_addr[14:3]];
                ddr_ip_rd_valid <= 1'b1;
            end
        end
    end

    ddr3_arb u_arb (
        .clk         (clk),
        .rst_n       (rst_n),
        .wr_req_a    (1'b0), .wr_addr_a(29'd0), .wr_data_a(256'd0), .wr_ack_a(),
        .wr_req_b    (1'b0), .wr_addr_b(29'd0), .wr_data_b(256'd0), .wr_ack_b(),
        .lcd_rd_busy (lcd_rd_busy),
        .rd_req      (lcd_rd_req),
        .rd_addr     (lcd_rd_addr),
        .rd_ack      (lcd_rd_ack),
        .rd_data     (lcd_rd_data),
        .rd_valid    (lcd_rd_valid),
        .bg_rd_req   (bg_rd_req),
        .bg_rd_addr  (bg_rd_addr),
        .bg_rd_ack   (bg_rd_ack),
        .bg_rd_data  (bg_rd_data),
        .bg_rd_valid (bg_rd_valid),
        .bg_wr_req   (bg_wr_req),
        .bg_wr_addr  (bg_wr_addr),
        .bg_wr_data  (bg_wr_data),
        .bg_wr_ack   (bg_wr_ack),
        .cmd_ready   (ddr_cmd_ready),
        .wr_data_rdy (ddr_wr_rdy),
        .ip_rd_data  (ddr_ip_rd_data),
        .ip_rd_valid (ddr_ip_rd_valid),
        .cmd         (ddr_cmd),
        .cmd_en      (ddr_cmd_en),
        .addr        (ddr_addr),
        .wr_en       (ddr_wr_en),
        .wr_end      (ddr_wr_end),
        .wdata       (ddr_wr_data),
        .wmask       (ddr_wmask),
        .burst       (ddr_burst),
        .sr_req      (ddr_sr),
        .ref_req     (ddr_ref)
    );

    // 单位单应矩阵，专门测试自动垂直偏移收敛（+4 行）+ Census 视差恢复
    stereo_pipeline_ctrl #(
        .IMG_W(W), .IMG_H(H), .LINE_BEATS(LBEATS), .FRAME_BEATS(FBEATS),
        .RAW_A_BASE(RAW_A_BASE), .RAW_B_BASE(RAW_B_BASE),
        .RECT_A_BASE(RECT_A_BASE), .RECT_B_BASE(RECT_B_BASE),
        .DEPTH_BASE(DEPTH_BASE),
        .LA00(28'sd4096), .LA01(28'sd0), .LA02(28'sd0),
        .LA10(28'sd0),    .LA11(28'sd4096), .LA12(28'sd0),
        .LA20(28'sd0),    .LA21(28'sd0),    .LA22(28'sd4096),
        .RB00(28'sd4096), .RB01(28'sd0), .RB02(28'sd0),
        .RB10(28'sd0),    .RB11(28'sd4096), .RB12(28'sd0),
        .RB20(28'sd0),    .RB21(28'sd0),    .RB22(28'sd4096)
    ) u_dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .frame_ready_a (frame_ready_a),
        .ready_bank_a  (ready_bank_a),
        .frame_ready_b (frame_ready_b),
        .ready_bank_b  (ready_bank_b),
        .recal_req     (recal_req),
        .cmap_sel      (2'd0),
        .rd_req        (bg_rd_req),
        .rd_addr       (bg_rd_addr),
        .rd_data       (bg_rd_data),
        .rd_valid      (bg_rd_valid),
        .rd_ack        (bg_rd_ack),
        .wr_req        (bg_wr_req),
        .wr_addr       (bg_wr_addr),
        .wr_data       (bg_wr_data),
        .wr_ack        (bg_wr_ack),
        .busy          (proc_busy),
        .proc_ready    (proc_ready),
        .proc_bank     (proc_bank),
        .cal_locked    (cal_locked),
        .cal_dy_q12    (cal_dy_q12),
        .cal_droll_q12 (cal_droll_q12),
        .cal_dy_left   (cal_dy_left),
        .cal_dy_right  (cal_dy_right),
        .invalid_pct   (invalid_pct)
    );

    // 覆写 auto_epipolar_cal 小图参数，使采样带落在 128x48 范围内
    defparam u_dut.u_cal.Y_START  = 10'd12;
    defparam u_dut.u_cal.Y_STEP   = 10'd4;
    defparam u_dut.u_cal.NUM_ROWS = 4'd6;
    defparam u_dut.u_cal.LEFT_X0  = 10'd32;
    defparam u_dut.u_cal.RIGHT_X0 = 10'd80;
    defparam u_dut.u_cal.PATCH_W  = 8'd24;
    defparam u_dut.u_cal.DX_MIN   = 8'd4;
    defparam u_dut.u_cal.DX_MAX   = 8'd28;

    // 合成强纹理函数：根据 (x, y) 生成确定性 RGB565 像素
    function [15:0] scene_pix;
        input integer xx;
        input integer yy;
        input integer lum_bias;
        integer h, g6, r5, b5;
        begin
            // 伪随机高频纹理，确保 Census 唯一性强
            h  = ((xx * 37 + yy * 73) ^ (xx * yy * 13) ^ ((xx >> 2) * 19 + (yy >> 1) * 41)) & 63;
            g6 = h + lum_bias;
            if (g6 > 63) g6 = 63;
            if (g6 < 0)  g6 = 0;
            r5 = g6 >> 1;
            b5 = g6 >> 1;
            scene_pix = {r5[4:0], g6[5:0], b5[4:0]};
        end
    endfunction

    integer x, y, b_idx, p_idx, f;
    integer err_cnt = 0;
    reg [15:0] pix_a, pix_b;
    integer fg_r_sum, fg_b_sum, fg_nz;
    integer bg_r_sum, bg_b_sum, bg_nz;
    reg [15:0] dpix;

    // 校验 lcd_rd_busy 期间绝不给 bg 放行 ack
    always @(posedge clk) begin
        if (rst_n && lcd_rd_busy && (bg_rd_ack || bg_wr_ack)) begin
            $display("[FAIL] bg accessed DDR while lcd_rd_busy=1!");
            err_cnt = err_cnt + 1;
        end
    end

    initial begin
        // 初始化 DDR 内存
        for (b_idx = 0; b_idx < 4096; b_idx = b_idx + 1)
            mem[b_idx] = 256'd0;

        // 填充 Raw A (bank0 & bank1) 和 Raw B (bank0 & bank1)
        // Raw B 故意相对 Raw A 向下错位 +4 行（即 B(x, y+4) 对应 A(x, y)），
        // 且前景 (x in [56..95], y in [14..34]) 视差 d=20，背景视差 d=8，
        // 并给 Raw B 叠加 +6 的曝光亮度差。
        for (y = 0; y < H; y = y + 1) begin
            for (x = 0; x < W; x = x + 1) begin
                // A 图像
                if (x >= 56 && x < 96 && y >= 14 && y < 34)
                    pix_a = scene_pix(x + 100, y + 50, 0);   // 前景纹理
                else
                    pix_a = scene_pix(x, y, 0);              // 背景纹理

                // B 图像：y_src = y - 4，对应 A 的 (x + d, y - 4)
                if (y >= 4) begin
                    // 检查该 B 像素是否属于前景投影 (x_A = x_B + 20 in [56..95] -> x_B in [36..75])
                    if (x >= 36 && x < 76 && (y - 4) >= 14 && (y - 4) < 34)
                        pix_b = scene_pix((x + 20) + 100, (y - 4) + 50, 6);
                    else
                        pix_b = scene_pix(x + 8, y - 4, 6);
                end else begin
                    pix_b = 16'd0;
                end

                b_idx = y * LBEATS + (x >> 4);
                p_idx = x & 15;
                mem[RAW_A_BASE + b_idx][p_idx*16 +: 16]          = pix_a;
                mem[RAW_A_BASE + FBEATS + b_idx][p_idx*16 +: 16] = pix_a;
                mem[RAW_B_BASE + b_idx][p_idx*16 +: 16]          = pix_b;
                mem[RAW_B_BASE + FBEATS + b_idx][p_idx*16 +: 16] = pix_b;
            end
        end

        // 释放复位
        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        // 先测一次 LCD 读优先 + lcd_rd_busy 门控
        lcd_rd_busy = 1'b1;
        lcd_rd_req  = 1'b1;
        lcd_rd_addr = 29'd0;
        @(posedge clk);
        wait (lcd_rd_valid);
        lcd_rd_req  = 1'b0;
        lcd_rd_busy = 1'b0;
        repeat (4) @(posedge clk);

        // 连续喂 6 帧，观察自动基线/极线校准收敛与锁定
        frame_ready_a = 1'b1;
        frame_ready_b = 1'b1;

        for (f = 0; f < 6; f = f + 1) begin
            ready_bank_a = f[0];
            ready_bank_b = f[0];
            wait (proc_busy == 1'b1);
            // 中途模拟一次 LCD 抢占
            repeat (200) @(posedge clk);
            lcd_rd_busy = 1'b1;
            lcd_rd_req  = 1'b1;
            wait (lcd_rd_valid);
            lcd_rd_req  = 1'b0;
            repeat (20) @(posedge clk);
            lcd_rd_busy = 1'b0;

            wait (proc_busy == 1'b0);
            repeat (5) @(posedge clk);
            $display("[Frame %0d] proc_ready=%0d proc_bank=%0d cal_locked=%0d dy_l=%0d dy_r=%0d cal_dy_px=%.2f invalid=%0d%%",
                     f, proc_ready, proc_bank, cal_locked,
                     $signed(cal_dy_left), $signed(cal_dy_right),
                     $itor($signed(cal_dy_q12)) / 4096.0);
        end

        // 校验 1：自动校准应收敛到约 +4 px（允许 ±1 px 误差）并锁定
        if (!cal_locked) begin
            $display("[FAIL] auto_epipolar_cal did not lock!");
            err_cnt = err_cnt + 1;
        end
        if ($signed(cal_dy_q12) < 20'sd12288 || $signed(cal_dy_q12) > 20'sd20480) begin
            $display("[FAIL] cal_dy_q12=%0d out of expected [12288..20480] (+3..+5 px)!", $signed(cal_dy_q12));
            err_cnt = err_cnt + 1;
        end

        // 校验 2：检查最终深度伪热力图（前景 d=20 应偏绿/青高 G 低 B，背景 d=8 应偏蓝高 B）
        fg_r_sum = 0; fg_b_sum = 0; fg_nz = 0;
        bg_r_sum = 0; bg_b_sum = 0; bg_nz = 0;

        for (y = 18; y < 30; y = y + 1) begin
            for (x = 64; x < 88; x = x + 1) begin
                b_idx = DEPTH_BASE + (proc_bank ? FBEATS : 0) + y * LBEATS + (x >> 4);
                dpix  = mem[b_idx][(x & 15)*16 +: 16];
                if (dpix != 16'd0) begin
                    fg_nz    = fg_nz + 1;
                    fg_r_sum = fg_r_sum + dpix[10:5];  // G 通道 (d=20 -> G=63)
                    fg_b_sum = fg_b_sum + dpix[4:0];   // B 通道 (d=20 -> B=23)
                end
            end
        end

        for (y = 6; y < 12; y = y + 1) begin
            for (x = 40; x < 80; x = x + 1) begin
                b_idx = DEPTH_BASE + (proc_bank ? FBEATS : 0) + y * LBEATS + (x >> 4);
                dpix  = mem[b_idx][(x & 15)*16 +: 16];
                if (dpix != 16'd0) begin
                    bg_nz    = bg_nz + 1;
                    bg_r_sum = bg_r_sum + dpix[10:5];  // G 通道 (d=8 -> G=32)
                    bg_b_sum = bg_b_sum + dpix[4:0];   // B 通道 (d=8 -> B=24)
                end
            end
        end

        $display("[Depth Check] FG valid=%0d avg_G=%0d avg_B=%0d | BG valid=%0d avg_G=%0d avg_B=%0d",
                 fg_nz, (fg_nz ? fg_r_sum/fg_nz : 0), (fg_nz ? fg_b_sum/fg_nz : 0),
                 bg_nz, (bg_nz ? bg_r_sum/bg_nz : 0), (bg_nz ? bg_b_sum/bg_nz : 0));

        if (fg_nz < 100 || bg_nz < 100) begin
            $display("[FAIL] Too few valid depth pixels!");
            err_cnt = err_cnt + 1;
        end
        if ((fg_r_sum / (fg_nz + 1)) <= (bg_r_sum / (bg_nz + 1))) begin
            $display("[FAIL] Foreground heatmap is not warmer than background!");
            err_cnt = err_cnt + 1;
        end

        if (err_cnt == 0)
            $display("========== ALL STEREO PIPELINE TESTS PASSED ==========");
        else
            $display("========== FAILED with %0d errors ==========", err_cnt);

        $finish;
    end
endmodule
