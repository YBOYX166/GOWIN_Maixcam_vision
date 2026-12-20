// =====================================================================
// eth_udp_tx —— 125MHz GMII 层以太网 UDP 广播发送（调试遥测用）
//   每 GAP 个时钟发一包：Ethernet(广播) + IPv4(broadcast) + UDP +
//   16 字节 payload：'MAX1' + seq(4) + status_word(4) + counter_word(4)
//   目标端口 0x1234；GMII_TXD/TXEN 交给 gmii2rgmii.v 转成 RGMII 双沿
//   结构参照 sipeed tangmega-138kpro-example/udp_rgmii_send（GMII_send）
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
    localparam [63:0] IP_HEAD_CODE = 64'h55_55_55_55_55_55_55_d5;
    localparam [111:0] MAC_DATA = {DES_MAC, BOARD_MAC, 16'h0800};

    localparam [3:0] S_IDLE=4'd0, S_CHK1=4'd1, S_CHK2=4'd2, S_CHK3=4'd3, S_CHK4=4'd4,
                     S_HEAD=4'd5, S_MAC=4'd6, S_IPHDR=4'd7, S_DATA=4'd8, S_FCS=4'd9, S_DELAY=4'd10;

    reg [3:0]  st;
    reg [15:0] cnt;
    reg [16:0] gap_cnt;
    reg [31:0] hdr0, hdr1, hdr2, hdr3, hdr4, hdr5, hdr6;
    reg [31:0] sum;
    reg [31:0] seq_lat, status_lat, counter_lat;
    reg [15:0] ip_id;
    reg        crc_en;
    reg        crc_rst;
    wire [31:0] crc_data;
    wire [31:0] crc_next;

    eth_crc u_crc (
        .Clk     (~clk),
        .Reset   (crc_rst),
        .Data_in (gmii_txd),
        .Enable  (crc_en),
        .Crc     (crc_data),
        .CrcNext (crc_next)
    );

    wire [31:0] ip_hdr_word = (cnt[4:2] == 3'd0) ? hdr0 :
                              (cnt[4:2] == 3'd1) ? hdr1 :
                              (cnt[4:2] == 3'd2) ? hdr2 :
                              (cnt[4:2] == 3'd3) ? hdr3 :
                              (cnt[4:2] == 3'd4) ? hdr4 :
                              (cnt[4:2] == 3'd5) ? hdr5 : hdr6;

    reg [7:0] pay_byte;
    always @(*) begin
        case (cnt[3:0])
            4'd0:  pay_byte = 8'h4D;                       // 'M'
            4'd1:  pay_byte = 8'h41;                       // 'A'
            4'd2:  pay_byte = 8'h58;                       // 'X'
            4'd3:  pay_byte = 8'h31;                       // '1'
            4'd4:  pay_byte = seq_lat[31:24];
            4'd5:  pay_byte = seq_lat[23:16];
            4'd6:  pay_byte = seq_lat[15:8];
            4'd7:  pay_byte = seq_lat[7:0];
            4'd8:  pay_byte = status_lat[31:24];
            4'd9:  pay_byte = status_lat[23:16];
            4'd10: pay_byte = status_lat[15:8];
            4'd11: pay_byte = status_lat[7:0];
            4'd12: pay_byte = counter_lat[31:24];
            4'd13: pay_byte = counter_lat[23:16];
            4'd14: pay_byte = counter_lat[15:8];
            default: pay_byte = counter_lat[7:0];
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; cnt <= 16'd0; gap_cnt <= 17'd0;
            gmii_txd <= 8'd0; gmii_txen <= 1'b0; pkt_cnt <= 32'd0;
            hdr0 <= 32'd0; hdr1 <= 32'd0; hdr2 <= 32'd0; hdr3 <= BOARD_IP;
            hdr4 <= DES_IP; hdr5 <= {BOARD_PORT, DES_PORT}; hdr6 <= 32'd0;
            sum <= 32'd0; seq_lat <= 32'd0; status_lat <= 32'd0; counter_lat <= 32'd0;
            ip_id <= 16'd0; crc_en <= 1'b0; crc_rst <= 1'b1;
        end else begin
            case (st)
            S_IDLE: begin
                gmii_txen <= 1'b0;
                gmii_txd  <= 8'd0;
                crc_en    <= 1'b0;
                crc_rst   <= 1'b1;
                if (enable && (gap_cnt >= GAP)) begin
                    gap_cnt <= 17'd0;
                    hdr0 <= {16'h4500, 16'd44};                 // IP total len 20+8+16
                    hdr1 <= {ip_id + 16'd1, 16'h4000};
                    hdr2 <= {8'h40, 8'h11, 16'h0000};           // TTL 64, UDP, csum=0
                    hdr3 <= BOARD_IP;
                    hdr4 <= DES_IP;
                    hdr5 <= {BOARD_PORT, DES_PORT};
                    hdr6 <= {16'd24, 16'h0000};                 // UDP len 8+16
                    seq_lat     <= seq_lat + 32'd1;
                    ip_id       <= ip_id + 16'd1;
                    status_lat  <= status_word;
                    counter_lat <= counter_word;
                    crc_rst     <= 1'b0;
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
                gmii_txd <= MAC_DATA[(13 - cnt[3:0]) * 8 +: 8];
                crc_en   <= 1'b1;
                if (cnt[3:0] == 4'd13) begin cnt <= 16'd0; st <= S_IPHDR; end
                else cnt <= cnt + 16'd1;
            end
            S_IPHDR: begin                                 // 28 字节 IP+UDP 头
                gmii_txd <= ip_hdr_word[(3 - cnt[1:0]) * 8 +: 8];
                if (cnt[4:0] == 5'd27) begin cnt <= 16'd0; st <= S_DATA; end
                else cnt <= cnt + 16'd1;
            end
            S_DATA: begin                                  // 16 字节 payload
                gmii_txd <= pay_byte;
                if (cnt[3:0] == 4'd15) begin cnt <= 16'd0; st <= S_FCS; end
                else cnt <= cnt + 16'd1;
            end
            S_FCS: begin
                case (cnt[1:0])
                    2'd0: gmii_txd <= {~crc_data[24], ~crc_data[25], ~crc_data[26], ~crc_data[27],
                                       ~crc_data[28], ~crc_data[29], ~crc_data[30], ~crc_data[31]};
                    2'd1: gmii_txd <= {~crc_data[16], ~crc_data[17], ~crc_data[18], ~crc_data[19],
                                       ~crc_data[20], ~crc_data[21], ~crc_data[22], ~crc_data[23]};
                    2'd2: gmii_txd <= {~crc_data[8],  ~crc_data[9],  ~crc_data[10], ~crc_data[11],
                                       ~crc_data[12], ~crc_data[13], ~crc_data[14], ~crc_data[15]};
                    default: gmii_txd <= {~crc_data[0], ~crc_data[1], ~crc_data[2], ~crc_data[3],
                                          ~crc_data[4], ~crc_data[5], ~crc_data[6], ~crc_data[7]};
                endcase
                if (cnt[1:0] == 2'd0) crc_en <= 1'b0;
                if (cnt[1:0] == 2'd3) begin
                    cnt <= 16'd0;
                    st  <= S_DELAY;
                end else cnt <= cnt + 16'd1;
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
