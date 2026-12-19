// =====================================================================
// spi_pkt_rx —— 4096 字节定长包解析（含前导/魔数/字节序/CRC16/帧状态）
//
// 协议见 ../../README.md 第 3 节。
//
// 数据流：
//   raw_byte/raw_valid  ──► 前导 16×AA + 4 字节魔数
//                            └─► byte_unswap（按魔数判定的字节序反交换）
//                                 └─► 逻辑字节流：type seq idx len payload crc
//                                      ├─► CRC16/CCITT-FALSE（逐 bit，8 拍/字节）
//                                      └─► 字段解析 + 像素流 pix_byte/pix_valid
//
// 关键点：
//   - CRC 每字节用 8 个 150MHz 周期算完，而 SPI 每字节间隔约 46 个周期，
//     所以不需要额外的 CRC 流水/查表。
//   - 帧状态（frame_active / expected_idx / data_bytes / chunk_count）跨包
//     保持，只有 CS/新 HDR 才重置。
//   - 只有 HDR 合法、所有 DATA 的 idx 连续且 CRC 全对、END 对账一致时，
//     才输出 frame_done 单拍脉冲。
// =====================================================================
`timescale 1ns / 1ps

module spi_pkt_rx #(
    parameter [15:0] SRC_W       = 16'd400,
    parameter [15:0] SRC_H       = 16'd480,
    parameter [15:0] PAYLOAD_MAX = 16'd4068
) (
    input  wire        clk,
    input  wire        rst_n,

    input  wire        raw_valid,
    input  wire [7:0]  raw_byte,

    // 帧头（hdr_valid 单拍，字段同时有效）
    output reg         hdr_valid,
    output reg  [15:0] hdr_w,
    output reg  [15:0] hdr_h,
    output reg  [1:0]  hdr_fmt,
    output reg  [1:0]  hdr_bpp,
    output reg  [31:0] hdr_bytes,

    // 像素字节流
    output reg         pix_valid,
    output reg  [7:0]  pix_byte,

    // 帧结果
    output reg         frame_done,   // 单拍：一帧完整且校验通过
    output reg  [15:0] end_chunks,
    output reg         crc_err,      // 单拍：任一包 CRC 错
    output reg         frame_active,
    output reg         magic_seen,   // 单拍：4 字节魔数匹配
    output reg  [15:0] last_hdr_w,   // 最近一次 HDR 包里的宽（不管 hdr_ok）
    output reg  [15:0] last_hdr_h,   // 最近一次 HDR 包里的高

    output wire        unswap_ovf    // 字节反交换缓冲溢出（调试用）
);

    localparam [2:0] S_PRE  = 3'd0;
    localparam [2:0] S_MAG  = 3'd1;
    localparam [2:0] S_MCRC = 3'd2;
    localparam [2:0] S_HDR  = 3'd3;
    localparam [2:0] S_PAY  = 3'd4;
    localparam [2:0] S_CRC     = 3'd5;
    localparam [2:0] S_HDR_CHK = 3'd6;

    localparam [7:0] T_HDR  = 8'h01;
    localparam [7:0] T_DATA = 8'h02;
    localparam [7:0] T_END  = 8'h03;
    localparam [7:0] T_INFO = 8'h10;

    localparam [31:0] FRAME_PIX = SRC_W * SRC_H;

    reg [2:0]  state;
    reg [4:0]  pre_cnt;
    reg [1:0]  magic_idx;
    reg [31:0] magic_buf;
    reg [1:0]  swap_mode;

    // ---------------- 字节反交换 ----------------
    reg        norm_en;
    reg        norm_rst;
    wire       n_valid;
    wire [7:0] n_byte;
    wire       n_ready;
    wire       n_ovf;

    byte_unswap u_unswap (
        .clk       (clk),
        .rst_n     (rst_n),
        .rst       (norm_rst),
        .mode      (swap_mode),
        .in_valid  (raw_valid & norm_en),
        .in_byte   (raw_byte),
        .out_ready (n_ready),
        .out_valid (n_valid),
        .out_byte  (n_byte),
        .overflow  (n_ovf)
    );
    assign unswap_ovf = n_ovf;

    // ---------------- CRC 引擎 ----------------
    reg  [15:0] crc;
    reg  [7:0]  crc_work;
    reg  [2:0]  crc_bit;
    reg         crc_busy;
    reg         crc_done;
    reg         crc_init;
    reg         crc_start;
    reg  [7:0]  crc_data;
    reg         wait_crc;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            crc      <= 16'hFFFF;
            crc_busy <= 1'b0;
            crc_done <= 1'b0;
            crc_bit  <= 3'd0;
            crc_work <= 8'd0;
        end else begin
            crc_done <= 1'b0;
            if (crc_init) begin
                crc      <= 16'hFFFF;
                crc_busy <= 1'b0;
                crc_bit  <= 3'd0;
            end else if (crc_start) begin
                crc_work <= crc_data;
                crc_busy <= 1'b1;
                crc_bit  <= 3'd0;
            end else if (crc_busy) begin
                crc      <= {crc[14:0], 1'b0} ^
                            ((crc[15] ^ crc_work[7]) ? 16'h1021 : 16'h0000);
                crc_work <= {crc_work[6:0], 1'b0};
                if (crc_bit == 3'd7) begin
                    crc_busy <= 1'b0;
                    crc_done <= 1'b1;
                end else begin
                    crc_bit <= crc_bit + 1'b1;
                end
            end
        end
    end

    // ---------------- 字段 / 帧状态 ----------------
    reg [7:0]  h_type, h_seq;
    reg [7:0]  h_idx_lo, h_idx_hi;
    reg [7:0]  h_len_lo, h_len_hi;
    reg [3:0]  hdr_idx;

    reg [15:0] pay_target;
    reg [15:0] pay_last;
    reg        hdr_ok_r;
    reg        end_ok_r;
    reg [15:0] pay_cnt;
    reg [7:0]  pay_type;
    reg        data_good;

    reg [7:0]  w_lo, w_hi, h_lo, h_hi, h_fmt, h_bpp;
    reg [7:0]  b0, b1, b2, b3, fps_lo, fps_hi;
    reg [7:0]  chunks_lo, chunks_hi;

    reg        frame_bad;
    reg [15:0] expected_idx;
    reg [15:0] chunk_count;
    reg [31:0] data_bytes;
    reg [31:0] frame_bytes_r;

    reg        crc_rx_idx;
    reg [7:0]  crc_rx_hi;

    reg [1:0]  magic_feed_idx;

    // ---------------- 输入 skid（把字节反交换和解析状态机解耦） ----------------
    // n_ready 现在表示"skid 有空位"，不是解析器忙不忙。
    // 解析器从 in_valid_r/in_byte_r 取字节，关键路径不再经过 byte_unswap。
    reg        in_valid_r;
    reg [7:0]  in_byte_r;

    wire cons_ready = (state == S_CRC) ? (!wait_crc && !crc_busy) :
                      ((state == S_HDR) || (state == S_PAY)) ? (!wait_crc && !crc_busy) :
                      1'b0;
    assign n_ready = ~in_valid_r;
    wire in_accept = in_valid_r & cons_ready;

    wire [7:0]  magic_const = (magic_feed_idx == 2'd0) ? 8'hA5 :
                              (magic_feed_idx == 2'd1) ? 8'h5A :
                              (magic_feed_idx == 2'd2) ? 8'hC3 : 8'h3C;

    wire        crc_feed_magic = (state == S_MCRC) && !wait_crc && !crc_busy;

    reg [7:0] frame_seq;
    wire [15:0] cur_idx = {h_idx_hi, h_idx_lo};
    wire [15:0] cur_len = {h_len_hi, h_len_lo};

    wire [15:0] fw = {w_hi, w_lo};
    wire [15:0] fh = {h_hi, h_lo};
    wire [31:0] fb = {b3, b2, b1, b0};
    wire        bpp_ok = (h_fmt == 8'd0 && h_bpp == 8'd3) ||
                         (h_fmt == 8'd1 && h_bpp == 8'd2) ||
                         (h_fmt == 8'd2 && h_bpp == 8'd1);
    wire [31:0] exp_bytes = (h_bpp == 8'd3) ? FRAME_PIX * 3 :
                            (h_bpp == 8'd2) ? FRAME_PIX * 2 :
                            (h_bpp == 8'd1) ? FRAME_PIX : 32'd0;
    wire        hdr_ok = (fw == SRC_W) && (fh == SRC_H) &&
                         (h_fmt <= 8'd2) && bpp_ok && (fb == exp_bytes);

    wire        crc_match = ({crc_rx_hi, in_byte_r} == crc);
    wire [15:0] end_chunks_w = {chunks_hi, chunks_lo};

    // ---------------- skid 寄存器 ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            in_valid_r <= 1'b0;
            in_byte_r  <= 8'd0;
        end else if (state == S_PRE) begin
            in_valid_r <= 1'b0;          // 新包/坏包：清掉残留字节
        end else if (n_valid && n_ready) begin
            in_valid_r <= 1'b1;
            in_byte_r  <= n_byte;
        end else if (in_accept) begin
            in_valid_r <= 1'b0;
        end
    end

    // ---------------- 主状态机 ----------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state        <= S_PRE;
            pre_cnt      <= 5'd0;
            magic_idx    <= 2'd0;
            magic_buf    <= 32'd0;
            swap_mode    <= 2'd0;
            norm_en      <= 1'b0;
            norm_rst     <= 1'b0;
            wait_crc     <= 1'b0;
            crc_init     <= 1'b0;
            crc_start    <= 1'b0;
            crc_data     <= 8'd0;
            hdr_idx      <= 4'd0;
            h_type       <= 8'd0;
            h_seq        <= 8'd0;
            h_idx_lo     <= 8'd0;
            h_idx_hi     <= 8'd0;
            h_len_lo     <= 8'd0;
            h_len_hi     <= 8'd0;
            pay_target   <= 16'd0;
            pay_last     <= 16'd0;
            hdr_ok_r     <= 1'b0;
            end_ok_r     <= 1'b0;
            pay_cnt      <= 16'd0;
            pay_type     <= 8'd0;
            data_good    <= 1'b0;
            w_lo <= 8'd0; w_hi <= 8'd0; h_lo <= 8'd0; h_hi <= 8'd0;
            h_fmt <= 8'd0; h_bpp <= 8'd0;
            b0 <= 8'd0; b1 <= 8'd0; b2 <= 8'd0; b3 <= 8'd0;
            fps_lo <= 8'd0; fps_hi <= 8'd0;
            chunks_lo <= 8'd0; chunks_hi <= 8'd0;
            frame_bad    <= 1'b0;
            expected_idx <= 16'd0;
            chunk_count  <= 16'd0;
            data_bytes   <= 32'd0;
            frame_bytes_r <= 32'd0;
            frame_active <= 1'b0;
            magic_seen   <= 1'b0;
            last_hdr_w   <= 16'd0;
            last_hdr_h   <= 16'd0;
            hdr_valid    <= 1'b0;
            pix_valid    <= 1'b0;
            pix_byte     <= 8'd0;
            frame_done   <= 1'b0;
            end_chunks   <= 16'd0;
            crc_err      <= 1'b0;
            crc_rx_idx   <= 1'b0;
            crc_rx_hi    <= 8'd0;
            magic_feed_idx <= 2'd0;
        end else begin
            // 默认脉冲
            hdr_valid  <= 1'b0;
            magic_seen <= 1'b0;
            last_hdr_w <= last_hdr_w;
            last_hdr_h <= last_hdr_h;
            pix_valid  <= 1'b0;
            frame_done <= 1'b0;
            crc_err    <= 1'b0;
            crc_init   <= 1'b0;
            crc_start  <= 1'b0;
            norm_rst   <= 1'b0;

            if (crc_done)
                wait_crc <= 1'b0;

            case (state)
                // =====================================================
                // 等 16 个连续 0xAA 前导
                // =====================================================
                S_PRE: begin
                    norm_en <= 1'b0;
                    wait_crc <= 1'b0;
                    if (raw_valid) begin
                        if (raw_byte == 8'hAA) begin
                            if (pre_cnt == 5'd15) begin
                                pre_cnt   <= 5'd0;
                                magic_idx <= 2'd0;
                                magic_buf <= 32'd0;
                                crc_init  <= 1'b1;   // 预清 CRC
                                wait_crc  <= 1'b0;
                                state     <= S_MAG;
                            end else begin
                                pre_cnt <= pre_cnt + 1'b1;
                            end
                        end else begin
                            pre_cnt <= 5'd0;
                        end
                    end
                end

                // =====================================================
                // 4 字节魔数：判断字节序
                // =====================================================
                S_MAG: begin
                    if (raw_valid) begin
                        magic_buf <= {magic_buf[23:0], raw_byte};
                        if (magic_idx == 2'd3) begin
                            case ({magic_buf[23:0], raw_byte})
                                32'hA55A_C33C: swap_mode <= 2'd0;
                                32'h5AA5_3CC3: swap_mode <= 2'd1;
                                32'h3CC3_5AA5: swap_mode <= 2'd2;
                                default:      swap_mode <= 2'd0;
                            endcase
                            if (({magic_buf[23:0], raw_byte} == 32'hA55A_C33C) ||
                                ({magic_buf[23:0], raw_byte} == 32'h5AA5_3CC3) ||
                                ({magic_buf[23:0], raw_byte} == 32'h3CC3_5AA5)) begin
                                state         <= S_MCRC;
                                magic_seen    <= 1'b1;
                                magic_feed_idx<= 2'd0;
                                wait_crc      <= 1'b0;
                                norm_en       <= 1'b1;
                                norm_rst      <= 1'b1;
                            end else begin
                                state   <= S_PRE;
                                pre_cnt <= 5'd0;
                            end
                        end else begin
                            magic_idx <= magic_idx + 1'b1;
                        end
                    end
                end

                // =====================================================
                // CRC 先吃 4 字节规范化魔数（A5 5A C3 3C）
                // =====================================================
                S_MCRC: begin
                    if (crc_feed_magic) begin
                        crc_start <= 1'b1;
                        crc_data  <= magic_const;
                        wait_crc  <= 1'b1;
                        if (magic_feed_idx == 2'd3) begin
                            state    <= S_HDR;
                            hdr_idx  <= 4'd0;
                        end else begin
                            magic_feed_idx <= magic_feed_idx + 1'b1;
                        end
                    end
                end

                // =====================================================
                // 6 字节包头：type seq idx_lo idx_hi len_lo len_hi
                // =====================================================
                S_HDR: begin
                    if (in_accept) begin
                        crc_start <= 1'b1;
                        crc_data  <= in_byte_r;
                        wait_crc  <= 1'b1;

                        case (hdr_idx)
                            4'd0: h_type   <= in_byte_r;
                            4'd1: h_seq    <= in_byte_r;
                            4'd2: h_idx_lo <= in_byte_r;
                            4'd3: h_idx_hi <= in_byte_r;
                            4'd4: h_len_lo <= in_byte_r;
                            default: h_len_hi <= in_byte_r;
                        endcase

                        if (hdr_idx == 4'd5) begin
                            state <= S_HDR_CHK;
                        end else begin
                            hdr_idx <= hdr_idx + 1'b1;
                        end
                    end
                end

                // 单独 1 拍做包头长度与字节数校验，切开 in_byte_r -> 32bit 加法比较长路径
                S_HDR_CHK: begin
                    if (h_type == T_HDR && cur_len == 16'd12) begin
                        pay_type   <= T_HDR;
                        pay_target <= 16'd12;
                        pay_last   <= 16'd11;
                        pay_cnt    <= 16'd0;
                        state      <= S_PAY;
                    end else if (h_type == T_DATA && cur_len <= PAYLOAD_MAX) begin
                        pay_type   <= T_DATA;
                        pay_target <= cur_len;
                        pay_last   <= cur_len - 16'd1;
                        pay_cnt    <= 16'd0;
                        if (frame_active && !frame_bad &&
                            (h_seq == frame_seq) && (cur_idx == expected_idx) &&
                            (cur_len != 0) && (data_bytes + {16'd0,cur_len} <= frame_bytes_r)) begin
                            data_good <= 1'b1;
                        end else begin
                            data_good <= 1'b0;
                            frame_bad <= 1'b1;
                        end
                        state <= (cur_len == 16'd0) ? S_CRC : S_PAY;
                        if (cur_len == 16'd0)
                            crc_rx_idx <= 1'b0;
                    end else if (h_type == T_END && cur_len == 16'd2) begin
                        pay_type   <= T_END;
                        pay_target <= 16'd2;
                        pay_last   <= 16'd1;
                        pay_cnt    <= 16'd0;
                        state      <= S_PAY;
                    end else if (h_type == T_INFO && cur_len <= PAYLOAD_MAX) begin
                        pay_type   <= T_INFO;
                        pay_target <= cur_len;
                        pay_last   <= cur_len - 16'd1;
                        pay_cnt    <= 16'd0;
                        state      <= (cur_len == 16'd0) ? S_CRC : S_PAY;
                        if (cur_len == 16'd0)
                            crc_rx_idx <= 1'b0;
                    end else begin
                        frame_bad <= 1'b1;
                        wait_crc  <= 1'b0;
                        state     <= S_PRE;
                        pre_cnt   <= 5'd0;
                        norm_en   <= 1'b0;
                        norm_rst  <= 1'b1;
                    end
                end

                // =====================================================
                // payload
                // =====================================================
                S_PAY: begin
                    if (in_accept) begin
                        crc_start <= 1'b1;
                        crc_data  <= in_byte_r;
                        wait_crc  <= 1'b1;

                        if (pay_type == T_HDR) begin
                            case (pay_cnt)
                                16'd0:  w_lo  <= in_byte_r;
                                16'd1:  w_hi  <= in_byte_r;
                                16'd2:  h_lo  <= in_byte_r;
                                16'd3:  h_hi  <= in_byte_r;
                                16'd4:  h_fmt <= in_byte_r;
                                16'd5:  h_bpp <= in_byte_r;
                                16'd6:  b0    <= in_byte_r;
                                16'd7:  b1    <= in_byte_r;
                                16'd8:  b2    <= in_byte_r;
                                16'd9:  b3    <= in_byte_r;
                                16'd10: fps_lo<= in_byte_r;
                                default:fps_hi<= in_byte_r;
                            endcase
                        end else if (pay_type == T_END) begin
                            if (pay_cnt == 16'd0) chunks_lo <= in_byte_r;
                            else                  chunks_hi <= in_byte_r;
                        end else if (pay_type == T_DATA) begin
                            if (data_good && frame_active && !frame_bad) begin
                                pix_valid <= 1'b1;
                                pix_byte  <= in_byte_r;
                                data_bytes<= data_bytes + 1'b1;
                            end
                        end

                        if (pay_cnt == pay_last) begin
                            state      <= S_CRC;
                            crc_rx_idx <= 1'b0;
                        end else begin
                            pay_cnt <= pay_cnt + 1'b1;
                        end
                    end
                end

                // =====================================================
                // 2 字节 CRC + 包结果
                // =====================================================
                S_CRC: begin
                    if (in_accept) begin
                        if (!crc_rx_idx) begin
                            crc_rx_hi <= in_byte_r;
                            crc_rx_idx<= 1'b1;
                            hdr_ok_r  <= hdr_ok && (cur_idx == 16'd0);
                            end_ok_r  <= frame_active && !frame_bad &&
                                         (h_seq == frame_seq) && (cur_idx == expected_idx) &&
                                         (data_bytes == frame_bytes_r) &&
                                         (chunk_count == end_chunks_w);
                        end else begin
                            if (!crc_match) begin
                                crc_err   <= 1'b1;
                                frame_bad <= 1'b1;
                            end

                            case (pay_type)
                                T_HDR: begin
                                    if (crc_match) begin
                                        last_hdr_w   <= fw;
                                        last_hdr_h   <= fh;
                                    end
                                    if (crc_match && hdr_ok_r) begin
                                        frame_seq <= h_seq;
                                        hdr_valid    <= 1'b1;
                                        hdr_w        <= fw;
                                        hdr_h        <= fh;
                                        hdr_fmt      <= h_fmt[1:0];
                                        hdr_bpp      <= h_bpp[1:0];
                                        hdr_bytes    <= fb;
                                        frame_bytes_r<= fb;
                                        frame_active <= 1'b1;
                                        frame_bad    <= 1'b0;
                                        expected_idx <= 16'd1;
                                        chunk_count  <= 16'd0;
                                        data_bytes   <= 32'd0;
                                    end else begin
                                        frame_active <= 1'b0;
                                        frame_bad    <= 1'b1;
                                    end
                                end

                                T_DATA: begin
                                    if (crc_match) begin
                                        if (data_good) begin
                                            expected_idx <= expected_idx + 1'b1;
                                            chunk_count  <= chunk_count + 1'b1;
                                        end else begin
                                            frame_bad <= 1'b1;
                                        end
                                    end
                                end

                                T_END: begin
                                    if (crc_match && end_ok_r) begin
                                        frame_done <= 1'b1;
                                        end_chunks <= chunk_count;
                                    end else begin
                                        frame_bad <= 1'b1;
                                    end
                                    frame_active <= 1'b0;
                                end

                                default: begin
                                    // INFO：忽略
                                end
                            endcase

                            state    <= S_PRE;
                            pre_cnt  <= 5'd0;
                            norm_en  <= 1'b0;
                            norm_rst <= 1'b1;
                            wait_crc <= 1'b0;
                        end
                    end
                end

                default: state <= S_PRE;
            endcase
        end
    end

endmodule
