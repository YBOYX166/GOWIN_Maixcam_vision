// =====================================================================
// eth_udp_tx —— 125MHz GMII 层以太网 UDP 广播发送（支持 MAX1 遥测 + MAXI 图像行流）
//   - 模式 A (img_req == 1, 优先): 发 1 行图像 UDP 包 ('MAXI' 16B 头 + 800B RGB565 = 816B payload)
//     IP len = 844, UDP len = 824, 以太网帧长 = 862B (< 1500 MTU)
//     发完后等待 IMG_GAP (~20us) 拉高 img_done 单拍脉冲通知跨时钟域读下一行
//   - 模式 B (空闲达 GAP ~1ms): 发 20B 遥测包 ('MAX1' + seq + status + counter + pad)
//     与 tools/eth_debug_rx.py 100% 兼容
//   - 时序：gmii_txd/crc_en_r 已打拍直连 posedge eth_crc（CRC 前 0 级 MUX），125MHz 零违例
// =====================================================================
`timescale 1ns / 1ps
module eth_udp_tx #(
    parameter [47:0] BOARD_MAC  = 48'h02_00_00_00_00_01,
    parameter [31:0] BOARD_IP   = {8'd10, 8'd0, 8'd0, 8'd2},
    parameter [15:0] BOARD_PORT = 16'h1234,
    parameter [47:0] DES_MAC    = 48'hff_ff_ff_ff_ff_ff,
    parameter [31:0] DES_IP     = {8'd255, 8'd255, 8'd255, 8'd255},
    parameter [15:0] DES_PORT   = 16'h1234,
    parameter [16:0] GAP        = 17'd120_000,     // ~1ms 遥测间隔 @125MHz
    parameter [15:0] IMG_GAP    = 16'd2_500        // ~20us 图像行间隔 @125MHz (防 Mac UDP 缓冲溢出)
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        enable,
    input  wire [31:0] status_word,
    input  wire [31:0] counter_word,

    // 可选图像行流输入（125MHz 域，来自 eth_frame_dumper）
    input  wire        img_req,
    input  wire [15:0] img_frame_id,
    input  wire [7:0]  img_stream_id,
    input  wire [7:0]  img_flags,
    input  wire [15:0] img_row_y,
    output reg  [9:0]  img_rd_addr,
    input  wire [7:0]  img_rd_data,
    output reg         img_done,

    output reg  [7:0]  gmii_txd,
    output reg         gmii_txen,
    output reg  [31:0] pkt_cnt
);
    localparam [63:0]  IP_HEAD_CODE = 64'h55_55_55_55_55_55_55_d5;
    localparam [111:0] MAC_DATA     = {DES_MAC, BOARD_MAC, 16'h0800};

    localparam [3:0] S_IDLE=4'd0, S_CHK1=4'd1, S_CHK1B=4'd2, S_CHK2=4'd3, S_CHK3=4'd4, S_CHK4=4'd5,
                     S_CHK5=4'd6, S_HEAD=4'd7, S_MAC=4'd8, S_IPHDR=4'd9, S_DATA=4'd10,
                     S_FCS=4'd11, S_DELAY=4'd12, S_IGAP=4'd13;

    reg [3:0]  st;
    reg [15:0] cnt;
    reg [16:0] gap_cnt;
    reg [15:0] igap_cnt;
    reg        is_img;
    reg [31:0] hdr0, hdr1, hdr2, hdr3, hdr4, hdr5, hdr6;
    reg [31:0] sum_a, sum_b, sum_c, sum_d, sum;
    reg [31:0] seq_lat, status_lat, counter_lat;
    reg [15:0] fid_lat, rowy_lat;
    reg [7:0]  sid_lat, flg_lat;
    reg [15:0] ip_id;
    reg        crc_en_r;
    reg        crc_rst_r;

    wire [31:0] ip_hdr_word = (cnt[4:2] == 3'd0) ? hdr0 :
                              (cnt[4:2] == 3'd1) ? hdr1 :
                              (cnt[4:2] == 3'd2) ? hdr2 :
                              (cnt[4:2] == 3'd3) ? hdr3 :
                              (cnt[4:2] == 3'd4) ? hdr4 :
                              (cnt[4:2] == 3'd5) ? hdr5 : hdr6;

    // 遥测包 (MAX1, 20B) 与图像行头 (MAXI, 16B) 字节选择
    reg [7:0] hdr_pay_byte;
    always @(*) begin
        if (!is_img) begin
            case (cnt[4:0])
                5'd0:  hdr_pay_byte = 8'h4D; // 'M'
                5'd1:  hdr_pay_byte = 8'h41; // 'A'
                5'd2:  hdr_pay_byte = 8'h58; // 'X'
                5'd3:  hdr_pay_byte = 8'h31; // '1'
                5'd4:  hdr_pay_byte = seq_lat[31:24];
                5'd5:  hdr_pay_byte = seq_lat[23:16];
                5'd6:  hdr_pay_byte = seq_lat[15:8];
                5'd7:  hdr_pay_byte = seq_lat[7:0];
                5'd8:  hdr_pay_byte = status_lat[31:24];
                5'd9:  hdr_pay_byte = status_lat[23:16];
                5'd10: hdr_pay_byte = status_lat[15:8];
                5'd11: hdr_pay_byte = status_lat[7:0];
                5'd12: hdr_pay_byte = counter_lat[31:24];
                5'd13: hdr_pay_byte = counter_lat[23:16];
                5'd14: hdr_pay_byte = counter_lat[15:8];
                5'd15: hdr_pay_byte = counter_lat[7:0];
                default: hdr_pay_byte = 8'h00;
            endcase
        end else begin
            case (cnt[3:0])
                4'd0:  hdr_pay_byte = 8'h4D; // 'M'
                4'd1:  hdr_pay_byte = 8'h41; // 'A'
                4'd2:  hdr_pay_byte = 8'h58; // 'X'
                4'd3:  hdr_pay_byte = 8'h49; // 'I'
                4'd4:  hdr_pay_byte = fid_lat[15:8];
                4'd5:  hdr_pay_byte = fid_lat[7:0];
                4'd6:  hdr_pay_byte = sid_lat;
                4'd7:  hdr_pay_byte = flg_lat;
                4'd8:  hdr_pay_byte = rowy_lat[15:8];
                4'd9:  hdr_pay_byte = rowy_lat[7:0];
                4'd10: hdr_pay_byte = 8'h01; // width = 400 (0x0190)
                4'd11: hdr_pay_byte = 8'h90;
                4'd12: hdr_pay_byte = status_lat[31:24];
                4'd13: hdr_pay_byte = status_lat[23:16];
                4'd14: hdr_pay_byte = status_lat[15:8];
                default: hdr_pay_byte = status_lat[7:0];
            endcase
        end
    end

    wire [7:0] mac_byte   = MAC_DATA[(13 - cnt[3:0]) * 8 +: 8];
    wire [7:0] iphdr_byte = ip_hdr_word[(3 - cnt[1:0]) * 8 +: 8];

    // 直接吃已打拍的 gmii_txd / crc_en_r / crc_rst_r，CRC 前 0 级组合 MUX
    wire [31:0] crc_data;
    wire [31:0] crc_next;

    eth_crc u_crc (
        .Clk     (clk),
        .Reset   (crc_rst_r),
        .Data_in (gmii_txd),
        .Enable  (crc_en_r),
        .Crc     (crc_data),
        .CrcNext (crc_next)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; cnt <= 16'd0; gap_cnt <= 17'd0; igap_cnt <= 16'd0;
            is_img <= 1'b0; img_rd_addr <= 10'd0; img_done <= 1'b0;
            gmii_txd <= 8'd0; gmii_txen <= 1'b0; pkt_cnt <= 32'd0;
            hdr0 <= 32'd0; hdr1 <= 32'd0; hdr2 <= 32'd0; hdr3 <= BOARD_IP;
            hdr4 <= DES_IP; hdr5 <= {BOARD_PORT, DES_PORT}; hdr6 <= 32'd0;
            sum_a <= 32'd0; sum_b <= 32'd0; sum_c <= 32'd0; sum_d <= 32'd0; sum <= 32'd0;
            seq_lat <= 32'd0; status_lat <= 32'd0; counter_lat <= 32'd0;
            fid_lat <= 16'd0; rowy_lat <= 16'd0; sid_lat <= 8'd0; flg_lat <= 8'd0;
            ip_id <= 16'd0; crc_en_r <= 1'b0; crc_rst_r <= 1'b1;
        end else begin
            img_done <= 1'b0;
            case (st)
            S_IDLE: begin
                gmii_txen <= 1'b0;
                gmii_txd  <= 8'd0;
                crc_en_r  <= 1'b0;
                crc_rst_r <= 1'b1;
                if (enable && img_req) begin
                    is_img      <= 1'b1;
                    hdr0        <= {16'h4500, 16'd844};         // IP total len 20+8+816 = 844
                    hdr1        <= {ip_id + 16'd1, 16'h4000};
                    hdr2        <= {8'h40, 8'h11, 16'h0000};
                    hdr3        <= BOARD_IP;
                    hdr4        <= DES_IP;
                    hdr5        <= {BOARD_PORT, DES_PORT};
                    hdr6        <= {16'd824, 16'h0000};         // UDP len 8+816 = 824
                    ip_id       <= ip_id + 16'd1;
                    fid_lat     <= img_frame_id;
                    sid_lat     <= img_stream_id;
                    flg_lat     <= img_flags;
                    rowy_lat    <= img_row_y;
                    status_lat  <= status_word;
                    img_rd_addr <= 10'd0;
                    st          <= S_CHK1;
                end else if (enable && (gap_cnt >= GAP)) begin
                    gap_cnt     <= 17'd0;
                    is_img      <= 1'b0;
                    hdr0        <= {16'h4500, 16'd48};          // IP total len 20+8+20 = 48
                    hdr1        <= {ip_id + 16'd1, 16'h4000};
                    hdr2        <= {8'h40, 8'h11, 16'h0000};
                    hdr3        <= BOARD_IP;
                    hdr4        <= DES_IP;
                    hdr5        <= {BOARD_PORT, DES_PORT};
                    hdr6        <= {16'd28, 16'h0000};          // UDP len 8+20 = 28
                    seq_lat     <= seq_lat + 32'd1;
                    ip_id       <= ip_id + 16'd1;
                    status_lat  <= status_word;
                    counter_lat <= counter_word;
                    st          <= S_CHK1;
                end else begin
                    gap_cnt <= gap_cnt + 17'd1;
                end
            end
            S_CHK1: begin
                // 拆为 2 输入加法流水，消除 125MHz 10 级逻辑违例
                sum_a <= {16'd0, hdr0[15:0]} + {16'd0, hdr0[31:16]};
                sum_b <= {16'd0, hdr1[15:0]} + {16'd0, hdr1[31:16]};
                sum_c <= {16'd0, hdr2[31:16]} + {16'd0, hdr3[15:0]};
                sum_d <= {16'd0, hdr3[31:16]} + {16'd0, hdr4[15:0]};
                st    <= S_CHK1B;
            end
            S_CHK1B: begin
                sum_a <= sum_a + sum_b;
                sum_b <= sum_c + sum_d;
                sum_c <= {16'd0, hdr4[31:16]};
                st    <= S_CHK2;
            end
            S_CHK2: begin
                sum_a <= sum_a + sum_b;
                sum   <= sum_c;
                st    <= S_CHK3;
            end
            S_CHK3: begin
                sum <= sum_a + sum;
                st  <= S_CHK4;
            end
            S_CHK4: begin
                sum <= {16'd0, sum[15:0]} + {16'd0, sum[31:16]};
                st  <= S_CHK5;
            end
            S_CHK5: begin
                hdr2[15:0] <= ~(sum[15:0] + sum[31:16]);
                cnt        <= 16'd0;
                st         <= S_HEAD;
            end
            S_HEAD: begin                                  // 7x 0x55 + 0xD5
                gmii_txd  <= IP_HEAD_CODE[(7 - cnt[2:0]) * 8 +: 8];
                gmii_txen <= 1'b1;
                crc_en_r  <= 1'b0;
                if (cnt[2:0] == 3'd7) begin
                    crc_rst_r <= 1'b0;
                    cnt       <= 16'd0;
                    st        <= S_MAC;
                end else begin
                    crc_rst_r <= 1'b1;
                    cnt       <= cnt + 16'd1;
                end
            end
            S_MAC: begin                                   // 14 字节 MAC
                gmii_txd <= mac_byte;
                crc_en_r <= 1'b1;
                if (cnt[3:0] == 4'd13) begin cnt <= 16'd0; st <= S_IPHDR; end
                else cnt <= cnt + 16'd1;
            end
            S_IPHDR: begin                                 // 28 字节 IP+UDP 头
                gmii_txd <= iphdr_byte;
                crc_en_r <= 1'b1;
                if (cnt[4:0] == 5'd27) begin cnt <= 16'd0; st <= S_DATA; end
                else cnt <= cnt + 16'd1;
            end
            S_DATA: begin
                crc_en_r <= 1'b1;
                if (!is_img) begin
                    gmii_txd <= hdr_pay_byte;
                    if (cnt == 16'd19) begin cnt <= 16'd0; st <= S_FCS; end
                    else cnt <= cnt + 16'd1;
                end else begin
                    // cnt=0..15 发 MAXI 16B 头；cnt=14 预取 BSRAM[0]，cnt=16..815 发 BSRAM[0..799]
                    if (cnt < 16'd16)
                        gmii_txd <= hdr_pay_byte;
                    else
                        gmii_txd <= img_rd_data;

                    if (cnt == 16'd14)
                        img_rd_addr <= 10'd0;
                    else if (cnt >= 16'd15 && cnt < 16'd814)
                        img_rd_addr <= img_rd_addr + 10'd1;

                    if (cnt == 16'd815) begin cnt <= 16'd0; st <= S_FCS; end
                    else cnt <= cnt + 16'd1;
                end
            end
            S_FCS: begin
                crc_en_r <= 1'b0;
                case (cnt[1:0])
                    2'd0: gmii_txd <= {~crc_next[24], ~crc_next[25], ~crc_next[26], ~crc_next[27],
                                       ~crc_next[28], ~crc_next[29], ~crc_next[30], ~crc_next[31]};
                    2'd1: gmii_txd <= {~crc_data[16], ~crc_data[17], ~crc_data[18], ~crc_data[19],
                                       ~crc_data[20], ~crc_data[21], ~crc_data[22], ~crc_data[23]};
                    2'd2: gmii_txd <= {~crc_data[8],  ~crc_data[9],  ~crc_data[10], ~crc_data[11],
                                       ~crc_data[12], ~crc_data[13], ~crc_data[14], ~crc_data[15]};
                    default: gmii_txd <= {~crc_data[0], ~crc_data[1], ~crc_data[2], ~crc_data[3],
                                          ~crc_data[4], ~crc_data[5], ~crc_data[6], ~crc_data[7]};
                endcase
                if (cnt[1:0] == 2'd3) begin
                    cnt <= 16'd0;
                    st  <= S_DELAY;
                end else begin
                    cnt <= cnt + 16'd1;
                end
            end
            S_DELAY: begin
                gmii_txen <= 1'b0;
                gmii_txd  <= 8'd0;
                crc_en_r  <= 1'b0;
                crc_rst_r <= 1'b1;
                pkt_cnt   <= pkt_cnt + 32'd1;
                if (is_img) begin
                    igap_cnt <= 16'd0;
                    st       <= S_IGAP;
                end else begin
                    st <= S_IDLE;
                end
            end
            S_IGAP: begin
                if (igap_cnt == IMG_GAP) begin
                    img_done <= 1'b1;
                    igap_cnt <= igap_cnt + 16'd1;
                end else if (igap_cnt > IMG_GAP) begin
                    if (!img_req) st <= S_IDLE;
                end else begin
                    igap_cnt <= igap_cnt + 16'd1;
                end
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
