// =====================================================================
// eth_udp_rx —— 125MHz RGMII 接收 + UDP 4661 ('MCAL') 上位机标定参数下发解析
//   - 使用 5 路 Gowin IDDR 原语直接采集 YT8531C 中心对齐 RGMII RX (eth_rxc=V19)
//   - 识别任意目的 MAC/IP（支持广播 255.255.255.255:4661，Mac 端无需 ARP）的 UDP 4661 包
//   - 24B 载荷格式 ('MCAL' + seq + flags + dy_q12 + droll_q12 + dx_ofs + csum16 + 55AA)
//   - 校验通过后经 2-FF 翻转握手跨时钟域送到 100MHz ddr_clk 域，一键切换/更新 FPGA 标定
// =====================================================================
`timescale 1ns / 1ps

module eth_udp_rx #(
    parameter [15:0] LISTEN_PORT = 16'h1235    // UDP 4661
)(
    // RGMII RX 引脚（eth_rxc 125MHz 时钟域）
    input  wire        eth_rxc,
    input  wire        eth_rxctl,
    input  wire [3:0]  eth_rxd,
    input  wire        eth_rst_n,

    // 100MHz DDR 时钟域输出
    input  wire        ddr_clk,
    input  wire        ddr_rst_n,
    output reg         host_cal_en,
    output reg         host_swap_lr,
    output reg  [1:0]  host_mode_req,          // 00=保持KEY0, 01=M0, 10=M1, 11=M2
    output reg  signed [19:0] host_dy_q12,
    output reg  signed [15:0] host_droll_q12,
    output reg  [7:0]  host_cal_seq,
    output reg         host_cfg_pulse          // 新参数到达单拍脉冲（ddr_clk 域）
);
    // ---------------- 1. RGMII -> GMII (5 x Gowin IDDR) ----------------
    wire [3:0] rxd_lo, rxd_hi;
    wire       rx_dv_raw, rx_dv_xor_er;

    IDDR u_iddr_d0 (.Q0(rxd_lo[0]), .Q1(rxd_hi[0]), .D(eth_rxd[0]), .CLK(eth_rxc));
    IDDR u_iddr_d1 (.Q0(rxd_lo[1]), .Q1(rxd_hi[1]), .D(eth_rxd[1]), .CLK(eth_rxc));
    IDDR u_iddr_d2 (.Q0(rxd_lo[2]), .Q1(rxd_hi[2]), .D(eth_rxd[2]), .CLK(eth_rxc));
    IDDR u_iddr_d3 (.Q0(rxd_lo[3]), .Q1(rxd_hi[3]), .D(eth_rxd[3]), .CLK(eth_rxc));
    IDDR u_iddr_ctl(.Q0(rx_dv_raw), .Q1(rx_dv_xor_er), .D(eth_rxctl), .CLK(eth_rxc));

    reg [7:0] gmii_rxd;
    reg       gmii_rxdv;
    always @(posedge eth_rxc or negedge eth_rst_n) begin
        if (!eth_rst_n) begin
            gmii_rxd  <= 8'd0;
            gmii_rxdv <= 1'b0;
        end else begin
            gmii_rxd  <= {rxd_hi, rxd_lo};
            gmii_rxdv <= rx_dv_raw & rx_dv_xor_er; // rx_dv=1 && rx_er=0
        end
    end

    // ---------------- 2. 以太网/IPv4/UDP 4661 'MCAL' 帧解析 ----------------
    localparam [1:0] R_IDLE = 2'd0,
                     R_PRE  = 2'd1,
                     R_BODY = 2'd2,
                     R_DROP = 2'd3;

    reg [1:0]  st;
    reg [7:0]  bidx;
    reg        hdr_ok;
    reg [15:0] csum;
    reg [15:0] rx_seq, rx_flags, rx_csum;
    reg [31:0] rx_dy, rx_droll;

    // RX 域锁存结果 + 跨时钟域翻转标志
    reg        cfg_tog_rx;
    reg        lat_cal_en, lat_swap_lr;
    reg [1:0]  lat_mode_req;
    reg signed [19:0] lat_dy_q12;
    reg signed [15:0] lat_droll_q12;
    reg [7:0]  lat_seq;

    always @(posedge eth_rxc or negedge eth_rst_n) begin
        if (!eth_rst_n) begin
            st <= R_IDLE; bidx <= 8'd0; hdr_ok <= 1'b0; csum <= 16'd0;
            rx_seq <= 16'd0; rx_flags <= 16'd0; rx_csum <= 16'd0;
            rx_dy <= 32'd0; rx_droll <= 32'd0;
            cfg_tog_rx <= 1'b0;
            lat_cal_en <= 1'b0; lat_swap_lr <= 1'b0; lat_mode_req <= 2'd0;
            lat_dy_q12 <= 20'sd0; lat_droll_q12 <= 16'sd0; lat_seq <= 8'd0;
        end else begin
            if (!gmii_rxdv) begin
                st <= R_IDLE;
            end else begin
                case (st)
                    R_IDLE: begin
                        if (gmii_rxd == 8'h55) begin
                            st <= R_PRE;
                        end else if (gmii_rxd == 8'hD5) begin
                            bidx <= 8'd0; hdr_ok <= 1'b1; csum <= 16'd0;
                            st <= R_BODY;
                        end else begin
                            st <= R_DROP;
                        end
                    end

                    R_PRE: begin
                        if (gmii_rxd == 8'h55) begin
                            st <= R_PRE;
                        end else if (gmii_rxd == 8'hD5) begin
                            bidx <= 8'd0; hdr_ok <= 1'b1; csum <= 16'd0;
                            st <= R_BODY;
                        end else begin
                            st <= R_DROP;
                        end
                    end

                    R_BODY: begin
                        // 校验 EtherType=0x0800, IPv4 IHL=0x45, Proto=0x11(UDP), DstPort=LISTEN_PORT
                        if (bidx == 8'd12 && gmii_rxd != 8'h08) hdr_ok <= 1'b0;
                        if (bidx == 8'd13 && gmii_rxd != 8'h00) hdr_ok <= 1'b0;
                        if (bidx == 8'd14 && gmii_rxd != 8'h45) hdr_ok <= 1'b0;
                        if (bidx == 8'd23 && gmii_rxd != 8'h11) hdr_ok <= 1'b0;
                        if (bidx == 8'd36 && gmii_rxd != LISTEN_PORT[15:8]) hdr_ok <= 1'b0;
                        if (bidx == 8'd37 && gmii_rxd != LISTEN_PORT[7:0])  hdr_ok <= 1'b0;

                        // UDP 载荷 bytes 42..61 累加校验和
                        if (bidx >= 8'd42 && bidx <= 8'd61)
                            csum <= csum + {8'd0, gmii_rxd};

                        // 魔数 'M','C','A','L'
                        if (bidx == 8'd42 && gmii_rxd != 8'h4D) hdr_ok <= 1'b0;
                        if (bidx == 8'd43 && gmii_rxd != 8'h43) hdr_ok <= 1'b0;
                        if (bidx == 8'd44 && gmii_rxd != 8'h41) hdr_ok <= 1'b0;
                        if (bidx == 8'd45 && gmii_rxd != 8'h4C) hdr_ok <= 1'b0;

                        // 字段解析（大端）
                        case (bidx)
                            8'd46: rx_seq[15:8]   <= gmii_rxd;
                            8'd47: rx_seq[7:0]    <= gmii_rxd;
                            8'd48: rx_flags[15:8] <= gmii_rxd;
                            8'd49: rx_flags[7:0]  <= gmii_rxd;
                            8'd50: rx_dy[31:24]   <= gmii_rxd;
                            8'd51: rx_dy[23:16]   <= gmii_rxd;
                            8'd52: rx_dy[15:8]    <= gmii_rxd;
                            8'd53: rx_dy[7:0]     <= gmii_rxd;
                            8'd54: rx_droll[31:24]<= gmii_rxd;
                            8'd55: rx_droll[23:16]<= gmii_rxd;
                            8'd56: rx_droll[15:8] <= gmii_rxd;
                            8'd57: rx_droll[7:0]  <= gmii_rxd;
                            8'd62: rx_csum[15:8]  <= gmii_rxd;
                            8'd63: rx_csum[7:0]   <= gmii_rxd;
                            8'd64: if (gmii_rxd != 8'h55) hdr_ok <= 1'b0;
                            8'd65: begin
                                if (hdr_ok && (csum == rx_csum) && (gmii_rxd == 8'hAA)) begin
                                    lat_cal_en    <= rx_flags[0];
                                    lat_swap_lr   <= rx_flags[1];
                                    lat_mode_req  <= rx_flags[3:2];
                                    lat_dy_q12    <= $signed(rx_dy[19:0]);
                                    lat_droll_q12 <= $signed(rx_droll[15:0]);
                                    lat_seq       <= rx_seq[7:0];
                                    cfg_tog_rx    <= ~cfg_tog_rx;
                                end
                                st <= R_DROP;
                            end
                            default: ;
                        endcase

                        if (bidx < 8'd255) bidx <= bidx + 8'd1;
                    end

                    R_DROP: ;
                    default: st <= R_IDLE;
                endcase
            end
        end
    end

    // ---------------- 3. 跨时钟域同步到 100MHz ddr_clk ----------------
    reg [2:0] tog_sync;
    always @(posedge ddr_clk or negedge ddr_rst_n) begin
        if (!ddr_rst_n) begin
            tog_sync       <= 3'b000;
            host_cal_en    <= 1'b0;
            host_swap_lr   <= 1'b0;
            host_mode_req  <= 2'd0;
            host_dy_q12    <= 20'sd0;
            host_droll_q12 <= 16'sd0;
            host_cal_seq   <= 8'd0;
            host_cfg_pulse <= 1'b0;
        end else begin
            tog_sync       <= {tog_sync[1:0], cfg_tog_rx};
            host_cfg_pulse <= 1'b0;
            if (tog_sync[2] != tog_sync[1]) begin
                host_cal_en    <= lat_cal_en;
                host_swap_lr   <= lat_swap_lr;
                host_mode_req  <= lat_mode_req;
                host_dy_q12    <= lat_dy_q12;
                host_droll_q12 <= lat_droll_q12;
                host_cal_seq   <= lat_seq;
                host_cfg_pulse <= 1'b1;
            end
        end
    end
endmodule
