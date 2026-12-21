// =====================================================================
// tb_stereo_pipeline —— 近距离 10-50cm 双目自动极线校准 + 2D 3x5 Census 深度
//                       端到端自检仿真（测试 +10 行竖直错位收敛 + 宽视差 24/48 px）
// =====================================================================
`timescale 1ns / 1ps

module tb_stereo_pipeline;
    localparam [9:0]  W          = 10'd160;
    localparam [9:0]  H          = 10'd64;
    localparam [9:0]  LBEATS     = 10'd10;       // 160 / 16
    localparam [28:0] FBEATS     = 29'd640;      // 64 * 10
    localparam [28:0] RAW_A_BASE = 29'd0;
    localparam [28:0] RAW_B_BASE = 29'd1280;
    localparam [28:0] RECT_A_BASE= 29'd2560;
    localparam [28:0] RECT_B_BASE= 29'd3840;
    localparam [28:0] DEPTH_BASE = 29'd5120;

    reg clk = 1'b0;
    always #5 clk = ~clk;   // 100 MHz

    reg rst_n = 1'b0;
    reg frame_ready_a = 1'b0, ready_bank_a = 1'b0;
    reg frame_ready_b = 1'b0, ready_bank_b = 1'b0;
    reg recal_req = 1'b0;

    reg         lcd_rd_busy = 1'b0;
    reg         lcd_rd_req  = 1'b0;
    reg  [28:0] lcd_rd_addr = 29'd0;
    wire        lcd_rd_ack, lcd_rd_valid;
    wire [255:0] lcd_rd_data;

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

    reg [255:0] mem [0:8191];

    always @(posedge clk) begin
        ddr_ip_rd_valid <= 1'b0;
        if (ddr_cmd_en && ddr_cmd_ready) begin
            if (ddr_cmd == 3'b000 && ddr_wr_en) begin
                mem[ddr_addr[15:3]] <= ddr_wr_data;
            end else if (ddr_cmd == 3'b001) begin
                ddr_ip_rd_data  <= mem[ddr_addr[15:3]];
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

    stereo_pipeline_ctrl #(
        .IMG_W(W), .IMG_H(H), .LINE_BEATS(LBEATS), .FRAME_BEATS(FBEATS),
        .RAW_A_BASE(RAW_A_BASE), .RAW_B_BASE(RAW_B_BASE),
        .RECT_A_BASE(RECT_A_BASE), .RECT_B_BASE(RECT_B_BASE),
        .DEPTH_BASE(DEPTH_BASE)
    ) u_dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .frame_ready_a (frame_ready_a),
        .ready_bank_a  (ready_bank_a),
        .frame_ready_b (frame_ready_b),
        .ready_bank_b  (ready_bank_b),
        .recal_req     (recal_req),
        .cmap_sel      (2'd0),
        .host_cal_en   (1'b0),
        .host_swap_lr  (1'b0),
        .host_la00(28'sd4096), .host_la01(28'sd0), .host_la02(28'sd0),
        .host_la10(28'sd0), .host_la11(28'sd4096), .host_la12(28'sd0),
        .host_la20(28'sd0), .host_la21(28'sd0), .host_la22(28'sd4096),
        .host_rb00(28'sd4096), .host_rb01(28'sd0), .host_rb02(28'sd0),
        .host_rb10(28'sd0), .host_rb11(28'sd4096), .host_rb12(28'sd0),
        .host_rb20(28'sd0), .host_rb21(28'sd0), .host_rb22(28'sd4096),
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

    // 覆写小图半分辨参数 (W=160 -> W_H=80)
    defparam u_dut.u_cal.Y_START    = 10'd18;
    defparam u_dut.u_cal.Y_STEP     = 10'd6;
    defparam u_dut.u_cal.NUM_ROWS   = 4'd5;
    defparam u_dut.u_cal.LEFT_X0_H  = 9'd6;
    defparam u_dut.u_cal.RIGHT_X0_H = 9'd22;
    defparam u_dut.u_cal.PATCH_W_H  = 8'd16;
    defparam u_dut.u_cal.DX_MIN_H   = 8'd4;
    defparam u_dut.u_cal.DX_MAX_H   = 8'd36;

    function [15:0] scene_pix;
        input integer xx;
        input integer yy;
        input integer lum_bias;
        integer bx, h, g6, r5, b5;
        begin
            // 2px 水平平滑纹理，保证 2x 降采样后依然具有强梯度和唯一性
            bx = xx >> 1;
            h  = ((bx * 37 + yy * 89) ^ (bx * yy * 17) ^ ((bx >> 1) * 23 + (yy >> 1) * 53)) & 47;
            g6 = h + lum_bias + 8;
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
    integer fg_r_sum, fg_g_sum, fg_nz;
    integer bg_r_sum, bg_g_sum, bg_nz;
    reg [15:0] dpix;

    always @(posedge clk) begin
        if (rst_n && lcd_rd_busy && (bg_rd_ack || bg_wr_ack)) begin
            $display("[FAIL] bg accessed DDR while lcd_rd_busy=1!");
            err_cnt = err_cnt + 1;
        end
    end

    initial begin
        for (b_idx = 0; b_idx < 8192; b_idx = b_idx + 1)
            mem[b_idx] = 256'd0;

        // Raw B 故意相对 Raw A 向下错位 +10 行（测试宽范围 ±16 行自动校准！）
        // 且叠加 +12 的大曝光差（测试水平梯度对曝光差的免疫性！）
        // 前景 (x_A in [20..67], y in [18..45]) 视差 d=64 px（近景！）
        // 背景视差 d=24 px（远景）
        for (y = 0; y < H; y = y + 1) begin
            for (x = 0; x < W; x = x + 1) begin
                if (x >= 10 && x < 78 && y >= 14 && y < 48)
                    pix_a = scene_pix(x + 113, y + 47, 0);
                else
                    pix_a = scene_pix(x, y, 0);

                if (y >= 10) begin
                    if (x >= 74 && x < 142 && (y - 10) >= 14 && (y - 10) < 48)
                        pix_b = scene_pix((x - 64) + 113, (y - 10) + 47, 12);
                    else if (x >= 24)
                        pix_b = scene_pix(x - 24, y - 10, 12);
                    else
                        pix_b = 16'd0;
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

        repeat (10) @(posedge clk);
        rst_n = 1'b1;
        repeat (5) @(posedge clk);

        lcd_rd_busy = 1'b1;
        lcd_rd_req  = 1'b1;
        lcd_rd_addr = 29'd0;
        @(posedge clk);
        wait (lcd_rd_valid);
        lcd_rd_req  = 1'b0;
        lcd_rd_busy = 1'b0;
        repeat (4) @(posedge clk);

        frame_ready_a = 1'b1;
        frame_ready_b = 1'b1;

        for (f = 0; f < 6; f = f + 1) begin
            ready_bank_a = f[0];
            ready_bank_b = f[0];
            wait (proc_busy == 1'b1);
            repeat (200) @(posedge clk);
            lcd_rd_busy = 1'b1;
            lcd_rd_req  = 1'b1;
            wait (lcd_rd_valid);
            lcd_rd_req  = 1'b0;
            repeat (20) @(posedge clk);
            lcd_rd_busy = 1'b0;

            wait (proc_busy == 1'b0);
            repeat (5) @(posedge clk);
            $display("[Frame %0d] proc_ready=%0d cal_locked=%0d dy_l=%0d dy_r=%0d cal_dy_px=%.2f invalid=%0d%%",
                     f, proc_ready, cal_locked,
                     $signed(cal_dy_left), $signed(cal_dy_right),
                     $itor($signed(cal_dy_q12)) / 4096.0, invalid_pct);
        end

        // 校验 1：自动校准应收敛到 +10 px（±1 px）并锁定
        if (!cal_locked) begin
            $display("[FAIL] auto_epipolar_cal did not lock!");
            err_cnt = err_cnt + 1;
        end
        if ($signed(cal_dy_q12) < 20'sd36864 || $signed(cal_dy_q12) > 20'sd45056) begin
            $display("[FAIL] cal_dy_q12=%0d out of expected [36864..45056] (+9..+11 px)!", $signed(cal_dy_q12));
            err_cnt = err_cnt + 1;
        end

        // 校验 2：前景 d=64 (d_half=32 -> cmap=20, 高 G) vs 背景 d=24 (d_half=12 -> cmap=7, 低 G)
        fg_r_sum = 0; fg_g_sum = 0; fg_nz = 0;
        bg_r_sum = 0; bg_g_sum = 0; bg_nz = 0;

        for (y = 24; y < 40; y = y + 1) begin
            for (x = 28; x < 60; x = x + 1) begin
                b_idx = DEPTH_BASE + (proc_bank ? FBEATS : 0) + y * LBEATS + (x >> 4);
                dpix  = mem[b_idx][(x & 15)*16 +: 16];
                if (dpix != 16'd0) begin
                    fg_nz    = fg_nz + 1;
                    fg_r_sum = fg_r_sum + dpix[15:11];
                    fg_g_sum = fg_g_sum + dpix[10:5];
                end
            end
        end

        for (y = 4; y < 14; y = y + 1) begin
            for (x = 20; x < 100; x = x + 1) begin
                b_idx = DEPTH_BASE + (proc_bank ? FBEATS : 0) + y * LBEATS + (x >> 4);
                dpix  = mem[b_idx][(x & 15)*16 +: 16];
                if (dpix != 16'd0) begin
                    bg_nz    = bg_nz + 1;
                    bg_r_sum = bg_r_sum + dpix[15:11];
                    bg_g_sum = bg_g_sum + dpix[10:5];
                end
            end
        end

        $display("[Depth Check] FG valid=%0d avg_R=%0d avg_G=%0d | BG valid=%0d avg_R=%0d avg_G=%0d",
                 fg_nz, (fg_nz ? fg_r_sum/fg_nz : 0), (fg_nz ? fg_g_sum/fg_nz : 0),
                 bg_nz, (bg_nz ? bg_r_sum/bg_nz : 0), (bg_nz ? bg_g_sum/bg_nz : 0));

        if (fg_nz < 300 || bg_nz < 300) begin
            $display("[FAIL] Too few valid depth pixels!");
            err_cnt = err_cnt + 1;
        end
        if ((fg_g_sum / (fg_nz + 1)) <= (bg_g_sum / (bg_nz + 1))) begin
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
