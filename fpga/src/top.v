// =====================================================================
// top —— MaixCAM2 双目 SPI 视频 -> DDR3 双缓冲 -> 全 FPGA 自动极线校准
//        + Census 立体匹配 + 深度伪热力图 -> 800x480 LCD
//   SPI A : P2-1 SCK / P2-2 MOSI / P2-3 CS / GND
//   SPI B : P2-4 SCK / P2-8(临时E17) MOSI / P2-6 CS / GND
//   KEY0 (P20)  : 循环切换显示模式 (0:原始A+B -> 1:校正A+B -> 2:校正A+深度热力图)
//   KEY1 (AB18) : 短按立即触发自动基线/极线校准，长按>=0.8s切换热力图伪彩色(Turbo/Jet/Hot/Gray)
//   KEY2 (V17)  : 系统复位 Rst_n
//   DDR3 : 板载 2 x MT41K256M16TW，32bit / 1GB / 1.35V
//   LCD  : P1 Gpio0 + Gpio1[28] (R5)，800x480 RGB565
// =====================================================================
`timescale 1ns / 1ps

module top (
    input  wire        Clk,
    input  wire        Rst_n,
    input  wire        Key0,
    input  wire        Key1,
    inout  wire [35:0] Gpio0,
    inout  wire [35:0] Gpio1,
    output wire [1:0]  Led,
    output wire        uart_tx,
    input  wire        uart_rx,

    // 以太网调试通道（BX72 RGMII，ENET0_*）
    output wire        eth_txc,       // ENET0_GTX_CLK   V18
    output wire        eth_txctl,     // ENET0_TX_EN     P17
    output wire [3:0]  eth_txd,       // ENET0_TX_DATA0..3 R17/N17/P16/P15
    output wire        eth_rstn,      // ENET0_RST       N15
    output wire        eth_mdc,       // ENET0_MDC       U17
    inout  wire        eth_mdio,      // ENET0_MDIO      U18

    output wire [14:0] ddr_addr,
    output wire [2:0]  ddr_bank,
    output wire        ddr_cs,
    output wire        ddr_ras,
    output wire        ddr_cas,
    output wire        ddr_we,
    output wire        ddr_ck,
    output wire        ddr_ck_n,
    output wire        ddr_cke,
    output wire        ddr_odt,
    output wire        ddr_reset_n,
    output wire [3:0]  ddr_dm,
    inout  wire [31:0] ddr_dq,
    inout  wire [3:0]  ddr_dqs,
    inout  wire [3:0]  ddr_dqs_n
);

    wire lcd_pclk, lcd_clk_out;
    wire mem_clk, spi_clk, pll_lock;

    sys_pll u_pll (
        .clkin   (Clk),
        .clkout  (lcd_pclk),
        .mem_clk (mem_clk),
        .spi_clk (spi_clk),
        .lock    (pll_lock)
    );

    // ---------------- 以太网调试通道的 125MHz 时钟（第二路 PLL） ----------------
    // 只用于 RGMII 发送；与视频链路完全独立。
    wire eth_clk125, eth_pll_lock;
    Gowin_PLL_ETH u_eth_pll (
        .clkout0 (eth_clk125),
        .clkout1 (),
        .clkout2 (),
        .lock    (eth_pll_lock),
        .clkin   (Clk)
    );

    // PHY 复位：上电后保持低 约33ms（2^22 / 125MHz）再释放
    reg [22:0] eth_rst_cnt;
    always @(posedge eth_clk125 or negedge eth_pll_lock) begin
        if (!eth_pll_lock) eth_rst_cnt <= 23'd0;
        else if (!eth_rst_cnt[22]) eth_rst_cnt <= eth_rst_cnt + 1'b1;
    end
    assign eth_rstn = eth_rst_cnt[22];

    // ---------------- MDIO：上电读取 PHY ID（先查型号，不依赖网线） ----------------
    wire        mdio_oe, mdio_o, mdio_i;
    wire        mdio_found, mdio_done;
    wire [4:0]  mdio_addr;
    wire [15:0] mdio_id1, mdio_id2, mdio_bmcr;
    wire [7:0]  mdio_dbg;
    wire [15:0] mdio_last_rx;
    wire [15:0] mdio_r_a003, mdio_r_a001, mdio_r_a003_after, mdio_r_a001_after;
    wire [15:0] mdio_bmcr2, mdio_bmsr2, mdio_t1000c, mdio_lpabil, mdio_t1000s;
    assign eth_mdio = mdio_oe ? mdio_o : 1'bz;
    assign mdio_i   = eth_mdio;
    mdio_master u_mdio (
        .clk        (eth_clk125),
        .rst_n      (Rst_n & eth_pll_lock),
        .start_en   (eth_rst_cnt[22]),
        .mdc        (eth_mdc),
        .mdio_o     (mdio_o),
        .mdio_oe    (mdio_oe),
        .mdio_i     (mdio_i),
        .found      (mdio_found),
        .found_addr (mdio_addr),
        .id1        (mdio_id1),
        .id2        (mdio_id2),
        .bmcr       (mdio_bmcr),
        .done       (mdio_done),
        .dbg        (mdio_dbg),
        .last_rx    (mdio_last_rx),
        .r_a003     (mdio_r_a003),
        .r_a001     (mdio_r_a001),
        .r_a003_after (mdio_r_a003_after),
        .r_a001_after (mdio_r_a001_after),
        .bmcr2      (mdio_bmcr2),
        .bmsr2      (mdio_bmsr2),
        .t1000c     (mdio_t1000c),
        .lpabil     (mdio_lpabil),
        .t1000s     (mdio_t1000s)
    );

    // ---------------- POR / 复位 ----------------
    reg [19:0] por_cnt;
    reg        por_n;
    always @(posedge spi_clk or negedge pll_lock) begin
        if (!pll_lock) begin por_cnt <= 20'd0; por_n <= 1'b0; end
        else if (por_cnt < 20'd1_000_000) begin por_cnt <= por_cnt + 1'b1; por_n <= 1'b0; end
        else por_n <= 1'b1;
    end

    wire rst_ddr_n = Rst_n & pll_lock & por_n;

    // ---------------- DDR3 IP ----------------
    wire        ddr_clk_out;
    wire        ddr_init_calib;
    wire [2:0]  ddr_cmd;
    wire        ddr_cmd_en, ddr_cmd_ready;
    wire [28:0] ddr_user_addr;
    wire        ddr_wr_rdy, ddr_wr_en, ddr_wr_end;
    wire [255:0] ddr_wr_data, ddr_ip_rd_data;
    wire [31:0] ddr_wr_mask;
    wire        ddr_ip_rd_valid, ddr_ip_rd_end;
    wire        ddr_sr_req, ddr_ref_req, ddr_sr_ack, ddr_ref_ack;
    wire        ddr_burst;

    DDR3_Memory_Interface_Top u_ddr3 (
        .clk                 (Clk),
        .memory_clk          (mem_clk),
        .pll_lock            (pll_lock),
        .rst_n               (rst_ddr_n),
        .clk_out             (ddr_clk_out),
        .ddr_rst             (),
        .init_calib_complete (ddr_init_calib),
        .cmd_ready           (ddr_cmd_ready),
        .cmd                 (ddr_cmd),
        .cmd_en              (ddr_cmd_en),
        .addr                (ddr_user_addr),
        .wr_data_rdy         (ddr_wr_rdy),
        .wr_data             (ddr_wr_data),
        .wr_data_en          (ddr_wr_en),
        .wr_data_end         (ddr_wr_end),
        .wr_data_mask        (ddr_wr_mask),
        .rd_data             (ddr_ip_rd_data),
        .rd_data_valid       (ddr_ip_rd_valid),
        .rd_data_end         (ddr_ip_rd_end),
        .sr_req              (ddr_sr_req),
        .ref_req             (ddr_ref_req),
        .sr_ack              (ddr_sr_ack),
        .ref_ack             (ddr_ref_ack),
        .burst               (ddr_burst),
        .O_ddr_addr          (ddr_addr),
        .O_ddr_ba            (ddr_bank),
        .O_ddr_cs_n          (ddr_cs),
        .O_ddr_ras_n         (ddr_ras),
        .O_ddr_cas_n         (ddr_cas),
        .O_ddr_we_n          (ddr_we),
        .O_ddr_clk           (ddr_ck),
        .O_ddr_clk_n         (ddr_ck_n),
        .O_ddr_cke           (ddr_cke),
        .O_ddr_odt           (ddr_odt),
        .O_ddr_reset_n       (ddr_reset_n),
        .O_ddr_dqm           (ddr_dm),
        .IO_ddr_dq           (ddr_dq),
        .IO_ddr_dqs          (ddr_dqs),
        .IO_ddr_dqs_n        (ddr_dqs_n)
    );

    // 校准后再放视频逻辑
    reg [19:0] por_ddr_cnt;
    reg        por_ddr_n;
    always @(posedge ddr_clk_out or negedge rst_ddr_n) begin
        if (!rst_ddr_n) begin por_ddr_cnt <= 20'd0; por_ddr_n <= 1'b0; end
        else if (por_ddr_cnt < 20'd100_000) begin por_ddr_cnt <= por_ddr_cnt + 1'b1; por_ddr_n <= 1'b0; end
        else por_ddr_n <= 1'b1;
    end
    wire rst_vid_n = por_ddr_n & ddr_init_calib;

    wire               host_cal_en, host_swap_lr, host_cfg_pulse;
    wire [1:0]         host_mode_req;
    wire [7:0]         host_cal_seq;
    wire signed [27:0] host_la00, host_la01, host_la02;
    wire signed [27:0] host_la10, host_la11, host_la12;
    wire signed [27:0] host_la20, host_la21, host_la22;
    wire signed [27:0] host_rb00, host_rb01, host_rb02;
    wire signed [27:0] host_rb10, host_rb11, host_rb12;
    wire signed [27:0] host_rb20, host_rb21, host_rb22;

    // ---------------- 按键消抖（KEY0 切屏 / KEY1 手动重校准） ----------------
    reg [1:0]  k0_sync, k1_sync;
    reg [20:0] k0_cnt, k1_cnt;
    reg        k0_stable, k1_stable;
    reg        k0_prev, k1_prev;
    reg [1:0]  disp_mode_ddr;      // 默认 0：原始A+B（与main完全一致），按KEY0切到1校正A+B / 2校正A+热力图
    reg [1:0]  cmap_sel_ddr;       // 0:Turbo 1:Jet 2:Hot 3:Gray
    reg [26:0] k1_hold_cnt;
    reg        k1_long_fired;
    reg        recal_req_pulse;

    always @(posedge ddr_clk_out or negedge rst_vid_n) begin
        if (!rst_vid_n) begin
            k0_sync <= 2'b11; k1_sync <= 2'b11;
            k0_cnt <= 21'd0; k1_cnt <= 21'd0;
            k0_stable <= 1'b1; k1_stable <= 1'b1;
            k0_prev <= 1'b1; k1_prev <= 1'b1;
            disp_mode_ddr <= 2'd0;
            cmap_sel_ddr  <= 2'd0;
            k1_hold_cnt   <= 27'd0;
            k1_long_fired <= 1'b0;
            recal_req_pulse <= 1'b0;
        end else begin
            k0_sync <= {k0_sync[0], Key0};
            k1_sync <= {k1_sync[0], Key1};
            recal_req_pulse <= 1'b0;

            if (k0_sync[1] != k0_stable) begin
                if (k0_cnt == 21'd2_000_000) begin
                    k0_stable <= k0_sync[1];
                    k0_cnt    <= 21'd0;
                end else k0_cnt <= k0_cnt + 1'b1;
            end else k0_cnt <= 21'd0;

            if (k1_sync[1] != k1_stable) begin
                if (k1_cnt == 21'd2_000_000) begin
                    k1_stable <= k1_sync[1];
                    k1_cnt    <= 21'd0;
                end else k1_cnt <= k1_cnt + 1'b1;
            end else k1_cnt <= 21'd0;

            k0_prev <= k0_stable;
            k1_prev <= k1_stable;

            // KEY0 下降沿（按下）：0 -> 1 -> 2 -> 0；也支持上位机网口远程切模式
            if (host_cfg_pulse && (host_mode_req != 2'd0)) begin
                disp_mode_ddr <= host_mode_req - 2'd1;
            end else if (k0_prev && !k0_stable) begin
                disp_mode_ddr <= (disp_mode_ddr == 2'd2) ? 2'd0 : (disp_mode_ddr + 2'd1);
            end
            // KEY1：短按释放立即触发自动基线/极线校准；长按 >= 0.8s 切换热力图伪彩色
            if (!k1_stable) begin
                if (k1_hold_cnt < 27'd80_000_000) begin
                    k1_hold_cnt <= k1_hold_cnt + 27'd1;
                end else if (!k1_long_fired) begin
                    k1_long_fired <= 1'b1;
                    cmap_sel_ddr  <= cmap_sel_ddr + 2'd1;
                end
            end else begin
                if (!k1_prev && !k1_long_fired) begin
                    recal_req_pulse <= 1'b1;
                end
                k1_hold_cnt   <= 27'd0;
                k1_long_fired <= 1'b0;
            end
        end
    end

    // ---------------- 两路 SPI 视频输入 ----------------
    wire spi_a_sck  = Gpio1[0];
    wire spi_a_mosi = Gpio1[1];
    wire spi_a_cs_n = Gpio1[2];   // A 路 CS 接 P2-3/E13（上拉，低有效）
    wire spi_b_sck  = Gpio1[3];
    wire spi_b_mosi = Gpio1[7];   // 临时改到 P2-8 / E17 验证
    wire spi_b_cs_n = Gpio1[5];

    // --- 引脚活动诊断：每 0.25 s 统计一次六个 SPI 输入脚是否翻转 ---
    reg [24:0] act_cnt;
    reg [15:0] tog_a_sck, tog_a_mosi, tog_a_cs, tog_b_sck, tog_b_mosi, tog_b_cs;
    reg d_a_sck, d_a_mosi, d_a_cs, d_b_sck, d_b_mosi, d_b_cs;
    reg seen_a_sck, seen_a_mosi, seen_a_cs, seen_b_sck, seen_b_mosi, seen_b_cs;
    always @(posedge ddr_clk_out or negedge rst_vid_n) begin
        if (!rst_vid_n) begin
            act_cnt<=0; tog_a_sck<=0; tog_a_mosi<=0; tog_a_cs<=0;
            tog_b_sck<=0; tog_b_mosi<=0; tog_b_cs<=0;
            seen_a_sck<=0; seen_a_mosi<=0; seen_a_cs<=0;
            seen_b_sck<=0; seen_b_mosi<=0; seen_b_cs<=0;
            d_a_sck<=1; d_a_mosi<=0; d_a_cs<=1; d_b_sck<=0; d_b_mosi<=0; d_b_cs<=1;
        end else begin
            d_a_sck <= spi_a_sck;  if (d_a_sck  != spi_a_sck)  tog_a_sck  <= tog_a_sck  + 1'b1;
            d_a_mosi<= spi_a_mosi; if (d_a_mosi != spi_a_mosi) tog_a_mosi <= tog_a_mosi + 1'b1;
            d_a_cs  <= spi_a_cs_n; if (d_a_cs   != spi_a_cs_n) tog_a_cs   <= tog_a_cs   + 1'b1;
            d_b_sck <= spi_b_sck;  if (d_b_sck  != spi_b_sck)  tog_b_sck  <= tog_b_sck  + 1'b1;
            d_b_mosi<= spi_b_mosi; if (d_b_mosi != spi_b_mosi) tog_b_mosi <= tog_b_mosi + 1'b1;
            d_b_cs  <= spi_b_cs_n; if (d_b_cs   != spi_b_cs_n) tog_b_cs   <= tog_b_cs   + 1'b1;
            if (act_cnt == 25'd25_000_000) begin   // 0.25 s
                act_cnt <= 0;
                seen_a_sck  <= (tog_a_sck  != 0); seen_a_mosi <= (tog_a_mosi != 0);
                seen_a_cs   <= (tog_a_cs   != 0);
                seen_b_sck  <= (tog_b_sck  != 0); seen_b_mosi <= (tog_b_mosi != 0);
                seen_b_cs   <= (tog_b_cs   != 0);
                tog_a_sck<=0; tog_a_mosi<=0; tog_a_cs<=0;
                tog_b_sck<=0; tog_b_mosi<=0; tog_b_cs<=0;
            end else act_cnt <= act_cnt + 1'b1;
        end
    end

    // 3 Hz 同步脉冲：同时送到 P2-9 (Gpio1[8]) 和 P2-10 (Gpio1[9])
    reg [24:0] sync_cnt;
    reg        sync_tog;
    always @(posedge ddr_clk_out or negedge rst_vid_n) begin
        if (!rst_vid_n) begin sync_cnt <= 25'd0; sync_tog <= 1'b0; end
        else if (sync_cnt == 25'd16_666_666) begin
            sync_cnt <= 25'd0; sync_tog <= ~sync_tog;
        end else sync_cnt <= sync_cnt + 1'b1;
    end
    wire sync_level = sync_tog;            // 3 Hz, 50% duty

    // 两路帧头到达时间差（100MHz tick，10ns）
    wire frame_evt_a, frame_evt_b;
    reg [31:0] tnow, t_a_evt, skew_ticks;
    always @(posedge ddr_clk_out or negedge rst_vid_n)
        if (!rst_vid_n) tnow <= 32'd0;
        else            tnow <= tnow + 1'b1;
    always @(posedge ddr_clk_out) begin
        if (frame_evt_a) t_a_evt <= tnow;
        if (frame_evt_b) skew_ticks <= tnow - t_a_evt;
    end

    wire [255:0] beat_data_a, beat_data_b;
    wire [28:0]  beat_addr_a, beat_addr_b;
    wire         beat_req_a, beat_req_b, beat_ack_a, beat_ack_b;
    wire         frame_ready_a, frame_ready_b;
    wire         ready_bank_a, ready_bank_b;
    wire         wr_bank_a, wr_bank_b, wr_ok_a, wr_ok_b;
    wire         disp_bank_sync_a, disp_bank_sync_b;

    wire [31:0] dbg_a_bytes, dbg_a_hdr, dbg_a_done, dbg_a_crc, dbg_a_pix, dbg_a_magic;
    wire [31:0] dbg_b_bytes, dbg_b_hdr, dbg_b_done, dbg_b_crc, dbg_b_pix, dbg_b_magic;
    wire [7:0]  dbg_b_last;
    wire [15:0] dbg_b_csfalls, dbg_b_aa, dbg_b_nz, dbg_b_ff;
    wire [15:0] dbg_a_hdr_w, dbg_a_hdr_h, dbg_b_hdr_w, dbg_b_hdr_h;

    spi_video_rx #(.BASE_OFS(29'd0)) u_rx_a (
        .clk            (ddr_clk_out),
        .rst_n          (rst_vid_n),
        .sck            (spi_a_sck),
        .mosi           (spi_a_mosi),
        .cs_n           (spi_a_cs_n),
        .disp_bank_sync (disp_bank_sync_a),
        .beat_ack       (beat_ack_a),
        .beat_req       (beat_req_a),
        .beat_addr      (beat_addr_a),
        .beat_data      (beat_data_a),
        .frame_ready    (frame_ready_a),
        .ready_bank     (ready_bank_a),
        .wr_bank        (wr_bank_a),
        .wr_ok          (wr_ok_a),
        .dbg_bytes      (dbg_a_bytes),
        .dbg_hdr        (dbg_a_hdr),
        .dbg_done       (dbg_a_done),
        .dbg_crc        (dbg_a_crc),
        .dbg_magic      (dbg_a_magic),
        .dbg_pix        (dbg_a_pix),
        .frame_evt      (frame_evt_a),
        .dbg_hdr_w      (dbg_a_hdr_w),
        .dbg_hdr_h      (dbg_a_hdr_h)
    );

    spi_video_rx #(.BASE_OFS(29'd24000)) u_rx_b (
        .clk            (ddr_clk_out),
        .rst_n          (rst_vid_n),
        .sck            (spi_b_sck),
        .mosi           (spi_b_mosi),
        .cs_n           (spi_b_cs_n),
        .disp_bank_sync (disp_bank_sync_b),
        .beat_ack       (beat_ack_b),
        .beat_req       (beat_req_b),
        .beat_addr      (beat_addr_b),
        .beat_data      (beat_data_b),
        .frame_ready    (frame_ready_b),
        .ready_bank     (ready_bank_b),
        .wr_bank        (wr_bank_b),
        .wr_ok          (wr_ok_b),
        .dbg_bytes      (dbg_b_bytes),
        .dbg_hdr        (dbg_b_hdr),
        .dbg_done       (dbg_b_done),
        .dbg_crc        (dbg_b_crc),
        .dbg_magic      (dbg_b_magic),
        .dbg_pix        (dbg_b_pix),
        .dbg_hdr_w      (dbg_b_hdr_w),
        .dbg_hdr_h      (dbg_b_hdr_h),
        .dbg_last       (dbg_b_last),
        .dbg_csfalls    (dbg_b_csfalls),
        .dbg_aa         (dbg_b_aa),
        .dbg_nz         (dbg_b_nz),
        .dbg_ff         (dbg_b_ff),
        .frame_evt      (frame_evt_b)
    );

    // ---------------- 全 FPGA 双目自动校准 + 极线校正 + 深度伪热力图 ----------------
    wire         bg_rd_req, bg_rd_ack, bg_rd_valid;
    wire [28:0]  bg_rd_addr;
    wire [255:0] bg_rd_data;
    wire         stereo_rd_req, stereo_rd_ack, stereo_rd_valid;
    wire [28:0]  stereo_rd_addr;
    wire         eth_rd_req, eth_rd_ack, eth_rd_valid, eth_dump_active;
    wire [28:0]  eth_rd_addr;
    wire         bg_wr_req, bg_wr_ack;
    wire [28:0]  bg_wr_addr;
    wire [255:0] bg_wr_data;
    wire         proc_busy, proc_ready, proc_bank;
    wire         cal_locked;
    wire signed [19:0] cal_dy_q12;
    wire signed [15:0] cal_droll_q12;
    wire signed [4:0]  cal_dy_left, cal_dy_right;
    wire [7:0]         depth_invalid_pct;
    wire [7:0]         pipe_dbg;

    // 2-bit 无死锁单拍读仲裁：严格按 (bg_rd_ack -> bg_rd_valid) 锁定归属方，
    // 修复在途读期间 stereo_rd_req 拉低被 eth 抢占导致 rd_valid 丢失、proc_ready 死锁为 0 的问题
    reg bg_rd_busy;
    reg bg_rd_grant_eth;
    always @(posedge ddr_clk_out or negedge rst_vid_n) begin
        if (!rst_vid_n) begin
            bg_rd_busy      <= 1'b0;
            bg_rd_grant_eth <= 1'b0;
        end else if (bg_rd_busy) begin
            if (bg_rd_valid) begin
                bg_rd_busy      <= 1'b0;
                bg_rd_grant_eth <= 1'b0;
            end
        end else if (bg_rd_ack) begin
            bg_rd_busy <= 1'b1;
        end else begin
            if (eth_rd_req && !stereo_rd_req)
                bg_rd_grant_eth <= 1'b1;
            else if (!eth_rd_req)
                bg_rd_grant_eth <= 1'b0;
        end
    end

    assign bg_rd_req       = bg_rd_grant_eth ? eth_rd_req   : stereo_rd_req;
    assign bg_rd_addr      = bg_rd_grant_eth ? eth_rd_addr  : stereo_rd_addr;
    assign eth_rd_ack      = bg_rd_grant_eth ? bg_rd_ack    : 1'b0;
    assign eth_rd_valid    = bg_rd_grant_eth ? bg_rd_valid  : 1'b0;
    assign stereo_rd_ack   = bg_rd_grant_eth ? 1'b0         : bg_rd_ack;
    assign stereo_rd_valid = bg_rd_grant_eth ? 1'b0         : bg_rd_valid;


    // ---------------- USB_UART_RX (N13, 115200bps) 上位机完整标定矩阵接收 ----------------
    // 直接运行在现有 100MHz ddr_clk_out 域，零新增时钟域、零 IDDR、零影响 DDR3
    uart_calib_rx #(
        .CLK_HZ (100_000_000),
        .BAUD   (115_200)
    ) u_uart_cal (
        .clk           (ddr_clk_out),
        .rst_n         (rst_vid_n),
        .uart_rx       (uart_rx),
        .host_cal_en   (host_cal_en),
        .host_swap_lr  (host_swap_lr),
        .host_mode_req (host_mode_req),
        .host_cal_seq  (host_cal_seq),
        .host_cfg_pulse(host_cfg_pulse),
        .la00(host_la00), .la01(host_la01), .la02(host_la02),
        .la10(host_la10), .la11(host_la11), .la12(host_la12),
        .la20(host_la20), .la21(host_la21), .la22(host_la22),
        .rb00(host_rb00), .rb01(host_rb01), .rb02(host_rb02),
        .rb10(host_rb10), .rb11(host_rb11), .rb12(host_rb12),
        .rb20(host_rb20), .rb21(host_rb21), .rb22(host_rb22)
    );

    stereo_pipeline_ctrl u_stereo (
        .clk           (ddr_clk_out),
        .rst_n         (rst_vid_n),
        .frame_ready_a (frame_ready_a),
        .ready_bank_a  (ready_bank_a),
        .frame_ready_b (frame_ready_b),
        .ready_bank_b  (ready_bank_b),
        .recal_req     (recal_req_pulse),
        .cmap_sel      (cmap_sel_ddr),
        .dbg_state     (pipe_dbg),
        .host_cal_en   (host_cal_en),
        .host_swap_lr  (host_swap_lr),
        .host_la00(host_la00), .host_la01(host_la01), .host_la02(host_la02),
        .host_la10(host_la10), .host_la11(host_la11), .host_la12(host_la12),
        .host_la20(host_la20), .host_la21(host_la21), .host_la22(host_la22),
        .host_rb00(host_rb00), .host_rb01(host_rb01), .host_rb02(host_rb02),
        .host_rb10(host_rb10), .host_rb11(host_rb11), .host_rb12(host_rb12),
        .host_rb20(host_rb20), .host_rb21(host_rb21), .host_rb22(host_rb22),
        .rd_req        (stereo_rd_req),
        .rd_addr       (stereo_rd_addr),
        .rd_data       (bg_rd_data),
        .rd_valid      (stereo_rd_valid),
        .rd_ack        (stereo_rd_ack),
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
        .invalid_pct   (depth_invalid_pct)
    );

    // ---------------- DDR3 仲裁（LCD 最高优 > SPI A/B 写 > 后台视觉引擎） ----------------
    wire         lcd_rd_busy;
    wire         rd_req, rd_ack, rd_valid;
    wire [28:0]  rd_addr;
    wire [255:0] rd_data;

    ddr3_arb u_arb (
        .clk          (ddr_clk_out),
        .rst_n        (rst_vid_n),
        .wr_req_a     (beat_req_a),
        .wr_addr_a    (beat_addr_a),
        .wr_data_a    (beat_data_a),
        .wr_ack_a     (beat_ack_a),
        .wr_req_b     (beat_req_b),
        .wr_addr_b    (beat_addr_b),
        .wr_data_b    (beat_data_b),
        .wr_ack_b     (beat_ack_b),
        .lcd_rd_busy  (lcd_rd_busy),
        .rd_req       (rd_req),
        .rd_addr      (rd_addr),
        .rd_ack       (rd_ack),
        .rd_data      (rd_data),
        .rd_valid     (rd_valid),
        .bg_rd_req    (bg_rd_req),
        .bg_rd_addr   (bg_rd_addr),
        .bg_rd_ack    (bg_rd_ack),
        .bg_rd_data   (bg_rd_data),
        .bg_rd_valid  (bg_rd_valid),
        .bg_wr_req    (bg_wr_req),
        .bg_wr_addr   (bg_wr_addr),
        .bg_wr_data   (bg_wr_data),
        .bg_wr_ack    (bg_wr_ack),
        .cmd_ready    (ddr_cmd_ready),
        .wr_data_rdy  (ddr_wr_rdy),
        .ip_rd_data   (ddr_ip_rd_data),
        .ip_rd_valid  (ddr_ip_rd_valid),
        .cmd          (ddr_cmd),
        .cmd_en       (ddr_cmd_en),
        .addr         (ddr_user_addr),
        .wr_en        (ddr_wr_en),
        .wr_end       (ddr_wr_end),
        .wdata        (ddr_wr_data),
        .wmask        (ddr_wr_mask),
        .burst        (ddr_burst),
        .sr_req       (ddr_sr_req),
        .ref_req      (ddr_ref_req)
    );

    // ---------------- LCD 域：两路帧同步 / bank 与显示模式切换 ----------------
    reg [3:0] lcd_rst_sync;
    always @(posedge lcd_pclk or negedge (Rst_n & pll_lock & por_n)) begin
        if (!(Rst_n & pll_lock & por_n)) lcd_rst_sync <= 4'b0000;
        else lcd_rst_sync <= {lcd_rst_sync[2:0], 1'b1};
    end
    wire rst_lcd_base_n = lcd_rst_sync[3];

    reg [1:0] fr_sync_a, rb_sync_a, fr_sync_b, rb_sync_b;
    reg [1:0] pr_sync, pb_sync;
    reg [1:0] dm_sync0, dm_sync1;
    reg [1:0] cm_sync0, cm_sync1;
    reg [1:0] cl_sync;
    reg [7:0] dy_sync0, dy_sync1;
    reg [7:0] inv_sync0, inv_sync1;
    always @(posedge lcd_pclk or negedge rst_lcd_base_n) begin
        if (!rst_lcd_base_n) begin
            fr_sync_a <= 2'b00; rb_sync_a <= 2'b00;
            fr_sync_b <= 2'b00; rb_sync_b <= 2'b00;
            pr_sync   <= 2'b00; pb_sync   <= 2'b00;
            dm_sync0  <= 2'd0;  dm_sync1  <= 2'd0;
            cm_sync0  <= 2'd0;  cm_sync1  <= 2'd0;
            cl_sync   <= 2'b00;
            dy_sync0  <= 8'd0;  dy_sync1  <= 8'd0;
            inv_sync0 <= 8'd0;  inv_sync1 <= 8'd0;
        end else begin
            fr_sync_a <= {fr_sync_a[0], frame_ready_a};
            rb_sync_a <= {rb_sync_a[0], ready_bank_a};
            fr_sync_b <= {fr_sync_b[0], frame_ready_b};
            rb_sync_b <= {rb_sync_b[0], ready_bank_b};
            pr_sync   <= {pr_sync[0],   proc_ready};
            pb_sync   <= {pb_sync[0],   proc_bank};
            dm_sync0  <= disp_mode_ddr;
            dm_sync1  <= dm_sync0;
            cm_sync0  <= cmap_sel_ddr;
            cm_sync1  <= cm_sync0;
            cl_sync   <= {cl_sync[0], cal_locked};
            dy_sync0  <= cal_dy_q12[19:12];
            dy_sync1  <= dy_sync0;
            inv_sync0 <= depth_invalid_pct;
            inv_sync1 <= inv_sync0;
        end
    end
    wire frame_ready_lcd_a = fr_sync_a[1];
    wire frame_ready_lcd_b = fr_sync_b[1];
    wire ready_bank_lcd_a  = rb_sync_a[1];
    wire ready_bank_lcd_b  = rb_sync_b[1];
    wire proc_ready_lcd    = pr_sync[1];
    wire proc_bank_lcd_in  = pb_sync[1];
    wire any_ready         = frame_ready_lcd_a | frame_ready_lcd_b;

    reg       disp_bank_a, disp_bank_b, disp_proc_bank;
    reg [1:0] disp_mode_lcd, cmap_sel_lcd;
    reg       cal_locked_lcd;
    reg signed [7:0] cal_dy_lcd;
    reg [7:0] invalid_pct_lcd;
    wire      lcd_frame_start;
    always @(posedge lcd_pclk or negedge rst_lcd_base_n) begin
        if (!rst_lcd_base_n) begin
            disp_bank_a    <= 1'b0;
            disp_bank_b    <= 1'b0;
            disp_proc_bank <= 1'b0;
            disp_mode_lcd   <= 2'd0;
            cmap_sel_lcd    <= 2'd0;
            cal_locked_lcd  <= 1'b0;
            cal_dy_lcd      <= 8'sd0;
            invalid_pct_lcd <= 8'd0;
        end else begin
            if (lcd_frame_start) begin
                disp_mode_lcd   <= dm_sync1;
                cmap_sel_lcd    <= cm_sync1;
                cal_locked_lcd  <= cl_sync[1];
                cal_dy_lcd      <= $signed(dy_sync1);
                invalid_pct_lcd <= inv_sync1;
                if (proc_ready_lcd)
                    disp_proc_bank <= proc_bank_lcd_in;

                if (frame_ready_lcd_a && frame_ready_lcd_b) begin
                    if ((ready_bank_lcd_a != disp_bank_a) && (ready_bank_lcd_b != disp_bank_b)) begin
                        disp_bank_a <= ready_bank_lcd_a;
                        disp_bank_b <= ready_bank_lcd_b;
                    end
                end else begin
                    if (frame_ready_lcd_a && (ready_bank_lcd_a != disp_bank_a))
                        disp_bank_a <= ready_bank_lcd_a;
                    if (frame_ready_lcd_b && (ready_bank_lcd_b != disp_bank_b))
                        disp_bank_b <= ready_bank_lcd_b;
                end
            end
        end
    end

    // LCD disp_bank -> DDR 域
    reg [1:0] db_sync_a, db_sync_b;
    always @(posedge ddr_clk_out or negedge rst_vid_n) begin
        if (!rst_vid_n) begin db_sync_a <= 2'b00; db_sync_b <= 2'b00; end
        else begin
            db_sync_a <= {db_sync_a[0], disp_bank_a};
            db_sync_b <= {db_sync_b[0], disp_bank_b};
        end
    end
    assign disp_bank_sync_a = db_sync_a[1];
    assign disp_bank_sync_b = db_sync_b[1];

    // TFT 复位
    reg [18:0] tft_cnt;
    always @(posedge lcd_pclk or negedge rst_lcd_base_n) begin
        if (!rst_lcd_base_n) tft_cnt <= 19'd0;
        else if (tft_cnt < 19'd333_333) tft_cnt <= tft_cnt + 1'b1;
    end
    wire tft_rst_n = (tft_cnt >= 19'd333_333);

    // ---------------- LCD 时序 + 行缓存读 ----------------
    wire [23:0] lcd_rgb;
    wire        lcd_de, lcd_hs, lcd_vs;

    ddr3_lcd u_lcd (
        .lcd_pclk     (lcd_pclk),
        .lcd_rst_n    (rst_lcd_base_n),
        .ddr_clk      (ddr_clk_out),
        .ddr_rst_n    (rst_vid_n),
        .frame_valid_a(frame_ready_lcd_a),
        .frame_valid_b(frame_ready_lcd_b),
        .disp_bank_a  (disp_bank_a),
        .disp_bank_b  (disp_bank_b),
        .disp_mode    (disp_mode_lcd),
        .cmap_sel     (cmap_sel_lcd),
        .proc_valid   (proc_ready_lcd),
        .proc_bank    (disp_proc_bank),
        .cal_locked   (cal_locked_lcd),
        .cal_dy_px    (cal_dy_lcd),
        .invalid_pct  (invalid_pct_lcd),
        .init_calib   (ddr_init_calib),
        .ddr_clk_en   (ddr_init_calib),
        .rd_req       (rd_req),
        .rd_addr      (rd_addr),
        .rd_data      (rd_data),
        .rd_valid     (rd_valid),
        .rd_ack       (rd_ack),
        .lcd_rd_busy  (lcd_rd_busy),
        .lcd_rgb      (lcd_rgb),
        .lcd_de       (lcd_de),
        .lcd_hs       (lcd_hs),
        .lcd_vs       (lcd_vs),
        .lcd_clk      (lcd_clk_out),
        .frame_start  (lcd_frame_start)
    );

    // ---------------- GPIO 输出 ----------------
    reg [35:0] gpio0_out, gpio0_oe;
    reg [35:0] gpio1_out, gpio1_oe;

    genvar g;
    generate
        for (g = 0; g < 36; g = g + 1) begin : g0
            assign Gpio0[g] = gpio0_oe[g] ? gpio0_out[g] : 1'bz;
        end
        for (g = 0; g < 36; g = g + 1) begin : g1
            assign Gpio1[g] = gpio1_oe[g] ? gpio1_out[g] : 1'bz;
        end
    endgenerate

    always @(*) begin
        gpio0_oe  = 36'd0;
        gpio0_out = 36'd0;
        gpio1_oe  = 36'd0;
        gpio1_out = 36'd0;

        // ---- LCD 控制 ----
        gpio0_oe[1]  = 1'b1; gpio0_out[1]  = tft_rst_n;  // RESET
        gpio0_oe[7]  = 1'b1; gpio0_out[7]  = 1'b1;       // BL
        gpio0_oe[6]  = 1'b1; gpio0_out[6]  = lcd_de;     // DE
        gpio0_oe[8]  = 1'b1; gpio0_out[8]  = lcd_hs;     // HSYNC
        gpio0_oe[9]  = 1'b1; gpio0_out[9]  = lcd_vs;     // VSYNC
        gpio0_oe[11] = 1'b1; gpio0_out[11] = lcd_clk_out;// CLK

        // ---- LCD RGB ----
        gpio0_oe[26] = 1'b1; gpio0_out[26] = lcd_rgb[23]; // R7
        gpio0_oe[29] = 1'b1; gpio0_out[29] = lcd_rgb[22]; // R6
        gpio0_oe[31] = 1'b1; gpio0_out[31] = lcd_rgb[20]; // R4
        gpio0_oe[30] = 1'b1; gpio0_out[30] = lcd_rgb[19]; // R3
        gpio0_oe[33] = 1'b1; gpio0_out[33] = lcd_rgb[18]; // R2
        gpio0_oe[32] = 1'b1; gpio0_out[32] = lcd_rgb[17]; // R1
        gpio0_oe[35] = 1'b1; gpio0_out[35] = lcd_rgb[16]; // R0
        gpio0_oe[18] = 1'b1; gpio0_out[18] = lcd_rgb[15]; // G7
        gpio0_oe[21] = 1'b1; gpio0_out[21] = lcd_rgb[14]; // G6
        gpio0_oe[20] = 1'b1; gpio0_out[20] = lcd_rgb[13]; // G5
        gpio0_oe[23] = 1'b1; gpio0_out[23] = lcd_rgb[12]; // G4
        gpio0_oe[22] = 1'b1; gpio0_out[22] = lcd_rgb[11]; // G3
        gpio0_oe[25] = 1'b1; gpio0_out[25] = lcd_rgb[10]; // G2
        gpio0_oe[24] = 1'b1; gpio0_out[24] = lcd_rgb[9];  // G1
        gpio0_oe[27] = 1'b1; gpio0_out[27] = lcd_rgb[8];  // G0
        gpio0_oe[10] = 1'b1; gpio0_out[10] = lcd_rgb[7];  // B7
        gpio0_oe[13] = 1'b1; gpio0_out[13] = lcd_rgb[6];  // B6
        gpio0_oe[12] = 1'b1; gpio0_out[12] = lcd_rgb[5];  // B5
        gpio0_oe[15] = 1'b1; gpio0_out[15] = lcd_rgb[4];  // B4
        gpio0_oe[14] = 1'b1; gpio0_out[14] = lcd_rgb[3];  // B3
        gpio0_oe[17] = 1'b1; gpio0_out[17] = lcd_rgb[2];  // B2
        gpio0_oe[16] = 1'b1; gpio0_out[16] = lcd_rgb[1];  // B1
        gpio0_oe[19] = 1'b1; gpio0_out[19] = lcd_rgb[0];  // B0

        // ---- Gpio1 ----
        gpio1_oe[6]  = 1'b1; gpio1_out[6]  = any_ready;   // STATUS -> P2-7
        gpio1_oe[28] = 1'b1; gpio1_out[28] = lcd_rgb[21]; // LCD_R5
        gpio1_oe[8]  = 1'b1; gpio1_out[8]  = sync_level;  // SYNC_A -> P2-9
        gpio1_oe[9]  = 1'b1; gpio1_out[9]  = sync_level;  // SYNC_B -> P2-10
        gpio1_oe[11] = 1'b1; gpio1_out[11] = spi_a_sck;   // P2-14 = Gpio1[11] = A14
        gpio1_oe[13] = 1'b1; gpio1_out[13] = spi_a_mosi;  // P2-16 = Gpio1[13] = B13
        gpio1_oe[15] = 1'b1; gpio1_out[15] = spi_b_sck;   // P2-18 = Gpio1[15] = C15
        gpio1_oe[17] = 1'b1; gpio1_out[17] = spi_b_mosi;  // P2-20 = Gpio1[17] = B16
    end

    // ---------------- UART debug ----------------
    // b_pix 打包双目自动校准与深度无效点统计：
    //   [31]=cal_locked, [30:29]=disp_mode, [28]=proc_ready, [27:26]=cmap_sel,
    //   [25:18]=invalid_pct(0..100%), [17:10]=cal_dy_px(signed int8),
    //   [9:5]=cal_dy_left, [4:0]=cal_dy_right
    wire [31:0] dbg_stereo_status = {
        cal_locked, disp_mode_ddr, proc_ready, cmap_sel_ddr,
        depth_invalid_pct,
        cal_dy_q12[19:12],
        cal_dy_left[4:0], cal_dy_right[4:0]
    };

    // ---------------- 网线调试通道：UDP 广播遥测 + 实时图像流（125MHz 域） ----------------
    reg [31:0] eth_ts;
    always @(posedge ddr_clk_out or negedge rst_vid_n)
        if (!rst_vid_n) eth_ts <= 32'd0;
        else            eth_ts <= eth_ts + 32'd1;

    wire        eth_img_req, eth_img_done;
    wire [15:0] eth_img_fid, eth_img_rowy;
    wire [7:0]  eth_img_sid, eth_img_flg, eth_img_rdata;
    wire [9:0]  eth_img_raddr;

    eth_frame_dumper u_eth_dump (
        .ddr_clk       (ddr_clk_out),
        .ddr_rst_n     (rst_vid_n),
        .frame_ready_a (frame_ready_a),
        .frame_ready_b (frame_ready_b),
        .disp_bank_a   (disp_bank_sync_a),
        .disp_bank_b   (disp_bank_sync_b),
        .proc_ready    (proc_ready),
        .proc_bank     (proc_bank),
        .cal_locked      (cal_locked),
        .host_cal_en     (host_cal_en),
        .host_swap_lr    (host_swap_lr),
        .host_cal_seq_bit(host_cal_seq[0]),
        .stereo_busy     (proc_busy),
        .rd_req        (eth_rd_req),
        .rd_addr       (eth_rd_addr),
        .rd_data       (bg_rd_data),
        .rd_valid      (eth_rd_valid),
        .rd_ack        (eth_rd_ack),
        .active        (eth_dump_active),
        .eth_clk       (eth_clk125),
        .eth_rst_n     (Rst_n & eth_pll_lock),
        .img_req       (eth_img_req),
        .img_frame_id  (eth_img_fid),
        .img_stream_id (eth_img_sid),
        .img_flags     (eth_img_flg),
        .img_row_y     (eth_img_rowy),
        .img_rd_addr   (eth_img_raddr),
        .img_rd_data   (eth_img_rdata),
        .img_done      (eth_img_done)
    );

    wire [7:0]  gmii_txd;
    wire        gmii_txen;
    wire [31:0] eth_pkt_cnt;
    eth_udp_tx #(
        .DES_MAC  (48'hff_ff_ff_ff_ff_ff),
        .DES_IP   ({8'd255, 8'd255, 8'd255, 8'd255}),
        .DES_PORT (16'h1234)
    ) u_eth_udp (
        .clk           (eth_clk125),
        .rst_n         (Rst_n & eth_pll_lock),
        .enable        (1'b1),
        .status_word   (dbg_stereo_status),
        .counter_word  (eth_ts),
        .img_req       (eth_img_req),
        .img_frame_id  (eth_img_fid),
        .img_stream_id (eth_img_sid),
        .img_flags     (eth_img_flg),
        .img_row_y     (eth_img_rowy),
        .img_rd_addr   (eth_img_raddr),
        .img_rd_data   (eth_img_rdata),
        .img_done      (eth_img_done),
        .gmii_txd      (gmii_txd),
        .gmii_txen     (gmii_txen),
        .pkt_cnt       (eth_pkt_cnt)
    );

    // GMII -> RGMII：TXD[3:0]、TX_CTL、TXC 全部走同级 ODDR，0 拍对齐零偏斜
    // （YT8531C 扩展寄存器 0xA003 已开启内部 ~1.95ns GE TX 延时，FPGA 侧边沿对齐输出即可）
    reg [7:0] gmii_txd_r;
    reg       gmii_txen_r;
    always @(posedge eth_clk125) begin
        gmii_txd_r  <= gmii_txd;
        gmii_txen_r <= gmii_txen;
    end
    GMII2RGMII u_gmii2rgmii (
        .clk (eth_clk125),
        .din (gmii_txd_r),
        .q   (eth_txd)
    );
    ODDR u_oddr_txctl (
        .Q0  (eth_txctl),
        .Q1  (),
        .D0  (gmii_txen_r),
        .D1  (gmii_txen_r),
        .TX  (1'b0),
        .CLK (eth_clk125)
    );
    ODDR u_oddr_txc (
        .Q0  (eth_txc),
        .Q1  (),
        .D0  (1'b1),
        .D1  (1'b0),
        .CLK (eth_clk125)
    );

    dbg_uart u_dbg (
        .clk     (ddr_clk_out),
        .rst_n   (rst_vid_n),
        .a_bytes ({16'd0, mdio_bmcr2}), .a_hdr({16'd0, mdio_t1000c}), .a_done({16'd0, mdio_bmsr2}), .a_crc({31'd0, eth_pll_lock}), .a_pix({pipe_dbg, proc_ready, proc_busy, eth_dump_active, bg_rd_grant_eth, bg_rd_busy, stereo_rd_req, eth_rd_req, frame_ready_a, frame_ready_b, host_cal_en, 14'd0}),
        .b_bytes ({16'd0, mdio_r_a003}), .b_hdr({16'd0, mdio_lpabil}), .b_done({16'd0, mdio_t1000s}), .b_crc({24'd0, mdio_dbg}), .b_pix({16'd0, mdio_r_a003_after}),
        .a_rdy   (frame_ready_a), .b_rdy(frame_ready_b),
        .init    (ddr_init_calib),
        .tx      (uart_tx)
    );

    // ---------------- LED ----------------
    assign Led[0] = ddr_init_calib;
    assign Led[1] = proc_ready ? cal_locked : any_ready;

endmodule
