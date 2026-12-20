// =====================================================================
// eth_udp_tx —— 125MHz GMII 层以太网 UDP 广播发送（调试遥测用）
//   每 GAP 个时钟发一包：Ethernet(广播) + IPv4(broadcast) + UDP +
//   20 字节 payload：'MAX1' + seq(4) + status_word(4) + counter_word(4) + pad(4)
//   (总帧长 = 14 MAC + 20 IP + 8 UDP + 20 PAY + 4 FCS = 66B >= 64B IEEE 802.3 最小帧长)
//   目标端口 0x1234；全程单沿 posedge clk 驱动 eth_crc（无 ~clk 半周期路径，125MHz 轻松收敛）
// =====================================================================
`timescale 1ns / 1ps
module eth_udp_tx #(
    parameter [47:0] BOARD_MAC  = 48'h02_00_00_00_00_01,
    parameter [31:0] BOARD_IP   = {8'd10, 8'd0, 8'd0, 8'd2},
    parameter [15:0] BOARD_PORT = 16'h1234,
    parameter [47:0] DES_MAC    = 48'hff_ff_ff_ff_ff_ff,
    parameter [31:0] DES_IP     = {8'd255, 8'd255, 8'd255, 8'd255},
    parameter [15:0] DES_PORT   = 16'h1234,
    parameter [16:0] GAP        = 17'd120_000      // ~1ms @125MHz
)(
    input  wire        clk,
    input  wire        rst_n,
    input  wire        enable,
    input  wire [31:0] status_word,
    input  wire [31:0] counter_word,
    output reg  [7:0]  gmii_txd,
    output reg         gmii_txen,
    output reg  [31:0] pkt_cnt
);
    localparam [63:0]  IP_HEAD_CODE = 64'h55_55_55_55_55_55_55_d5;
    localparam [111:0] MAC_DATA     = {DES_MAC, BOARD_MAC, 16'h0800};

    localparam [3:0] S_IDLE=4'd0, S_CHK1=4'd1, S_CHK2=4'd2, S_CHK3=4'd3, S_CHK4=4'd4,
                     S_HEAD=4'd5, S_MAC=4'd6, S_IPHDR=4'd7, S_DATA=4'd8, S_FCS=4'd9, S_DELAY=4'd10;

    reg [3:0]  st;
    reg [15:0] cnt;
    reg [16:0] gap_cnt;
    reg [31:0] hdr0, hdr1, hdr2, hdr3, hdr4, hdr5, hdr6;
    reg [31:0] sum;
    reg [31:0] seq_lat, status_lat, counter_lat;
    reg [15:0] ip_id;
    reg [31:0] fcs_reg;

    wire [31:0] ip_hdr_word = (cnt[4:2] == 3'd0) ? hdr0 :
                              (cnt[4:2] == 3'd1) ? hdr1 :
                              (cnt[4:2] == 3'd2) ? hdr2 :
                              (cnt[4:2] == 3'd3) ? hdr3 :
                              (cnt[4:2] == 3'd4) ? hdr4 :
                              (cnt[4:2] == 3'd5) ? hdr5 : hdr6;

    reg [7:0] pay_byte;
    always @(*) begin
        case (cnt[4:0])
            5'd0:  pay_byte = 8'h4D;                       // 'M'
            5'd1:  pay_byte = 8'h41;                       // 'A'
            5'd2:  pay_byte = 8'h58;                       // 'X'
            5'd3:  pay_byte = 8'h31;                       // '1'
            5'd4:  pay_byte = seq_lat[31:24];
            5'd5:  pay_byte = seq_lat[23:16];
            5'd6:  pay_byte = seq_lat[15:8];
            5'd7:  pay_byte = seq_lat[7:0];
            5'd8:  pay_byte = status_lat[31:24];
            5'd9:  pay_byte = status_lat[23:16];
            5'd10: pay_byte = status_lat[15:8];
            5'd11: pay_byte = status_lat[7:0];
            5'd12: pay_byte = counter_lat[31:24];
            5'd13: pay_byte = counter_lat[23:16];
            5'd14: pay_byte = counter_lat[15:8];
            5'd15: pay_byte = counter_lat[7:0];
            default: pay_byte = 8'h00;                     // 4B pad -> 20B UDP payload (66B frame >= 64B)
        endcase
    end

    wire [7:0] mac_byte   = MAC_DATA[(13 - cnt[3:0]) * 8 +: 8];
    wire [7:0] iphdr_byte = ip_hdr_word[(3 - cnt[1:0]) * 8 +: 8];

    // 组合选择当前送入 eth_crc 的字节与使能（严格同步 posedge clk，无 ~clk 半周期路径）
    wire [7:0] crc_din = (st == S_MAC)   ? mac_byte   :
                         (st == S_IPHDR) ? iphdr_byte : pay_byte;
    wire       crc_en  = (st == S_MAC) || (st == S_IPHDR) || (st == S_DATA);
    wire       crc_rst = (st == S_IDLE) || (st == S_HEAD);

    wire [31:0] crc_data;
    wire [31:0] crc_next;

    eth_crc u_crc (
        .Clk     (clk),
        .Reset   (crc_rst),
        .Data_in (crc_din),
        .Enable  (crc_en),
        .Crc     (crc_data),
        .CrcNext (crc_next)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; cnt <= 16'd0; gap_cnt <= 17'd0;
            gmii_txd <= 8'd0; gmii_txen <= 1'b0; pkt_cnt <= 32'd0;
            hdr0 <= 32'd0; hdr1 <= 32'd0; hdr2 <= 32'd0; hdr3 <= BOARD_IP;
            hdr4 <= DES_IP; hdr5 <= {BOARD_PORT, DES_PORT}; hdr6 <= 32'd0;
            sum <= 32'd0; seq_lat <= 32'd0; status_lat <= 32'd0; counter_lat <= 32'd0;
            ip_id <= 16'd0; fcs_reg <= 32'd0;
        end else begin
            case (st)
            S_IDLE: begin
                gmii_txen <= 1'b0;
                gmii_txd  <= 8'd0;
                if (enable && (gap_cnt >= GAP)) begin
                    gap_cnt <= 17'd0;
                    hdr0 <= {16'h4500, 16'd48};                 // IP total len 20+8+20 = 48
                    hdr1 <= {ip_id + 16'd1, 16'h4000};
                    hdr2 <= {8'h40, 8'h11, 16'h0000};           // TTL 64, UDP, csum=0
                    hdr3 <= BOARD_IP;
                    hdr4 <= DES_IP;
                    hdr5 <= {BOARD_PORT, DES_PORT};
                    hdr6 <= {16'd28, 16'h0000};                 // UDP len 8+20 = 28, csum=0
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
                sum <= {16'd0, hdr0[15:0]} + {16'd0, hdr0[31:16]}
                     + {16'd0, hdr1[15:0]} + {16'd0, hdr1[31:16]}
                     + {16'd0, hdr2[15:0]} + {16'd0, hdr2[31:16]}
                     + {16'd0, hdr3[15:0]} + {16'd0, hdr3[31:16]}
                     + {16'd0, hdr4[15:0]} + {16'd0, hdr4[31:16]};
                st <= S_CHK2;
            end
            S_CHK2: begin
                sum <= {16'd0, sum[15:0]} + {16'd0, sum[31:16]};
                st <= S_CHK3;
            end
            S_CHK3: begin
                sum <= {16'd0, sum[15:0]} + {16'd0, sum[31:16]};
                st <= S_CHK4;
            end
            S_CHK4: begin
                hdr2[15:0] <= ~sum[15:0];
                cnt <= 16'd0;
                st <= S_HEAD;
            end
            S_HEAD: begin                                  // 7x 0x55 + 0xD5
                gmii_txd  <= IP_HEAD_CODE[(7 - cnt[2:0]) * 8 +: 8];
                gmii_txen <= 1'b1;
                if (cnt[2:0] == 3'd7) begin cnt <= 16'd0; st <= S_MAC; end
                else cnt <= cnt + 16'd1;
            end
            S_MAC: begin                                   // 14 字节 MAC
                gmii_txd <= mac_byte;
                if (cnt[3:0] == 4'd13) begin cnt <= 16'd0; st <= S_IPHDR; end
                else cnt <= cnt + 16'd1;
            end
            S_IPHDR: begin                                 // 28 字节 IP+UDP 头
                gmii_txd <= iphdr_byte;
                if (cnt[4:0] == 5'd27) begin cnt <= 16'd0; st <= S_DATA; end
                else cnt <= cnt + 16'd1;
            end
            S_DATA: begin                                  // 20 字节 payload (16B 数据 + 4B 填充)
                gmii_txd <= pay_byte;
                if (cnt[4:0] == 5'd19) begin
                    fcs_reg <= crc_next;                   // 锁存包含末字节的最终 CRC32
                    cnt     <= 16'd0;
                    st      <= S_FCS;
                end else begin
                    cnt <= cnt + 16'd1;
                end
            end
            S_FCS: begin
                case (cnt[1:0])
                    2'd0: gmii_txd <= {~fcs_reg[24], ~fcs_reg[25], ~fcs_reg[26], ~fcs_reg[27],
                                       ~fcs_reg[28], ~fcs_reg[29], ~fcs_reg[30], ~fcs_reg[31]};
                    2'd1: gmii_txd <= {~fcs_reg[16], ~fcs_reg[17], ~fcs_reg[18], ~fcs_reg[19],
                                       ~fcs_reg[20], ~fcs_reg[21], ~fcs_reg[22], ~fcs_reg[23]};
                    2'd2: gmii_txd <= {~fcs_reg[8],  ~fcs_reg[9],  ~fcs_reg[10], ~fcs_reg[11],
                                       ~fcs_reg[12], ~fcs_reg[13], ~fcs_reg[14], ~fcs_reg[15]};
                    default: gmii_txd <= {~fcs_reg[0], ~fcs_reg[1], ~fcs_reg[2], ~fcs_reg[3],
                                          ~fcs_reg[4], ~fcs_reg[5], ~fcs_reg[6], ~fcs_reg[7]};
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
                pkt_cnt   <= pkt_cnt + 32'd1;
                st        <= S_IDLE;
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
