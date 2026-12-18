// =====================================================================
// byte_unswap —— MaixCDK 字节序补偿的可变反交换
//
//   mode=0 : 1 字节一组，直通（FIFO + skid）
//   mode=1 : 2 字节一组，组内反序
//   mode=2 : 4 字节一组，组内反序
//
// 输入是 SPI 原始字节（每次 valid 一个），输出是"逻辑字节流"，用
// valid/ready 握手。
//
// 为什么前面要加 8 字节 FIFO：
//   26MHz SPI 下字节间隔约 307ns，而下游 CRC 每字节要 8 个 100MHz 周期
//   （80ns）。4 字节一组反交换后，一组输出要 4×80=320ns，和输入字节
//   间隔几乎相等 —— 边界上会丢字节。FIFO 吸收这个抖动，组收集器再从
//   FIFO 里按需取字节，就不会 overflow。
// =====================================================================
`timescale 1ns / 1ps

module byte_unswap (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       rst,        // 单拍：清空 FIFO/分组状态
    input  wire [1:0] mode,       // 0=1字节 1=2字节 2=4字节
    input  wire       in_valid,
    input  wire [7:0] in_byte,
    input  wire       out_ready,

    output wire       out_valid,
    output wire [7:0] out_byte,
    output reg        overflow
);

    // ---------------- 输入 FIFO ----------------
    reg [7:0] fifo [0:7];
    reg [2:0] wptr, rptr;
    reg [3:0] count;

    // ---------------- 输出侧 ----------------
    reg [7:0] b0, b1, b2, b3;
    reg [2:0] gcnt;
    reg [1:0] emit_idx;
    reg       emitting;
    reg [7:0] skid;
    reg       skid_valid;

    wire [2:0] gsize = (mode == 2'd2) ? 3'd4 :
                       (mode == 2'd1) ? 3'd2 : 3'd1;

    // 组收集：从 FIFO 取一个字节
    wire pop_group = (mode != 2'd0) && !emitting && (count != 4'd0) &&
                     (gcnt < gsize);
    wire pop_skid  = (mode == 2'd0) && !skid_valid && (count != 4'd0);
    wire pop_en    = pop_group | pop_skid;

    wire can_write = (count < 4'd8) || (pop_en && (count != 4'd0));
    wire do_write  = in_valid && can_write;

    // 组内输出顺序
    wire [7:0] grp_byte = (mode == 2'd2) ?
                          ((emit_idx == 2'd0) ? b3 :
                           (emit_idx == 2'd1) ? b2 :
                           (emit_idx == 2'd2) ? b1 : b0) :
                          ((emit_idx == 2'd0) ? b1 : b0);

    assign out_valid = (mode == 2'd0) ? skid_valid : emitting;
    assign out_byte  = (mode == 2'd0) ? skid       : grp_byte;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wptr <= 3'd0; rptr <= 3'd0; count <= 4'd0;
            b0 <= 8'd0; b1 <= 8'd0; b2 <= 8'd0; b3 <= 8'd0;
            gcnt <= 3'd0; emit_idx <= 2'd0;
            emitting <= 1'b0; skid <= 8'd0; skid_valid <= 1'b0;
            overflow <= 1'b0;
        end else if (rst) begin
            wptr <= 3'd0; rptr <= 3'd0; count <= 4'd0;
            gcnt <= 3'd0; emit_idx <= 2'd0;
            emitting <= 1'b0; skid_valid <= 1'b0;
            overflow <= 1'b0;
        end else begin
            // ---------------- FIFO 写 ----------------
            if (do_write) begin
                fifo[wptr] <= in_byte;
                wptr <= wptr + 1'b1;
            end else if (in_valid) begin
                overflow <= 1'b1;
            end

            // ---------------- FIFO 读 / 组收集 ----------------
            if (pop_skid) begin
                skid       <= fifo[rptr];
                skid_valid <= 1'b1;
            end

            if (pop_group) begin
                case (gcnt)
                    3'd0: b0 <= fifo[rptr];
                    3'd1: b1 <= fifo[rptr];
                    3'd2: b2 <= fifo[rptr];
                    default: b3 <= fifo[rptr];
                endcase
                if (gcnt == gsize - 1'b1) begin
                    gcnt     <= 3'd0;
                    emitting <= 1'b1;
                    emit_idx <= 2'd0;
                end else begin
                    gcnt <= gcnt + 1'b1;
                end
            end

            if (pop_en) begin
                rptr <= rptr + 1'b1;
            end

            // count 同时处理读/写
            case ({do_write, pop_en})
                2'b10:   count <= count + 1'b1;
                2'b01:   count <= count - 1'b1;
                default: count <= count;
            endcase

            // ---------------- 输出握手 ----------------
            if (out_valid && out_ready) begin
                if (mode == 2'd0) begin
                    skid_valid <= 1'b0;
                end else if (emit_idx == gsize - 1'b1) begin
                    emitting <= 1'b0;
                end else begin
                    emit_idx <= emit_idx + 1'b1;
                end
            end
        end
    end

endmodule
