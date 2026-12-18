// =====================================================================
// rect_ctrl —— 顺序跑两路校正引擎（A 先，B 后），每来新帧跑一次
//   源：A 帧 bank0=0 / bank1=12000；B 帧 bank0=24000 / bank1=36000
//   目标：校正 A = 48000..59999，校正 B = 60000..71999（单 bank）
//   读口：与 LCD 共享，由 top 做仲裁；写口：仲裁器 C 口
// =====================================================================
`timescale 1ns / 1ps
module rect_ctrl (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         frame_ready_a,
    input  wire         ready_bank_a,
    input  wire         frame_ready_b,
    input  wire         ready_bank_b,

    output wire         rd_req,
    output wire [28:0]  rd_addr,
    input  wire         rd_ack,
    input  wire [255:0] rd_data,
    input  wire         rd_valid,

    output wire         wr_req,
    output wire [28:0]  wr_addr,
    output wire [255:0] wr_data,
    input  wire         wr_ack,

    output reg          busy,
    output reg          done_tog,
    output reg          rect_bank     // 刚完成的那一帧所在 bank
);
    localparam [28:0] RECT_A_BASE = 29'd48000;   // A 双 bank: 48000 / 60000
    localparam [28:0] RECT_B_BASE = 29'd72000;   // B 双 bank: 72000 / 84000

    // 校正用的 Q12 单应（标定结果 calibration/result.json）
    // A(左): [[4168,52,-144847],[65,4038,-6967],[0,0,3990]]
    // B(右): [[4287,23,-331986],[238,4043,-35753],[1,0,3845]]
    localparam signed [27:0] LA00=4168, LA01=52,  LA02=-144847,
                             LA10=65,   LA11=4038, LA12=-6967,
                             LA20=0,    LA21=0,    LA22=3990;
    localparam signed [27:0] RB00=4287, RB01=23,  RB02=-331986,
                             RB10=238,  RB11=4043, RB12=-35753,
                             RB20=1,    RB21=0,    RB22=3845;

    localparam S_IDLE=2'd0, S_RUNA=2'd1, S_RUNB=2'd2, S_WAITA=2'd3;
    reg [1:0] st;
    reg       start_a, start_b;
    reg [1:0] a_src_sel, b_src_sel;   // 0=bank0,1=bank1
    reg       last_a, last_b;
    reg       run_a_req;
    reg       dst_bank;          // 本次写入的 bank（与显示错开）
    wire [28:0] dst_a = RECT_A_BASE + (dst_bank ? 29'd12000 : 29'd0);
    wire [28:0] dst_b = RECT_B_BASE + (dst_bank ? 29'd12000 : 29'd0);
    wire      done_a, done_b, busy_a, busy_b;

    wire [28:0] src_a = (a_src_sel==2'd1) ? 29'd12000 : 29'd0;
    wire [28:0] src_b = 29'd24000 + ((b_src_sel==2'd1) ? 29'd12000 : 29'd0);

    wire        rect_a_rd_req, rect_b_rd_req, rect_a_wr_req, rect_b_wr_req;
    wire [28:0] rect_a_rd_addr, rect_b_rd_addr, rect_a_wr_addr, rect_b_wr_addr;
    wire [255:0] rect_a_wr_data, rect_b_wr_data;
    wire        rect_a_rd_ack, rect_b_rd_ack, rect_a_rd_valid, rect_b_rd_valid;
    wire        rect_a_wr_ack, rect_b_wr_ack;

    rectify_eng #(
        .H00(LA00), .H01(LA01), .H02(LA02),
        .H10(LA10), .H11(LA11), .H12(LA12),
        .H20(LA20), .H21(LA21), .H22(LA22)
    ) u_rect_a (
        .clk(clk), .rst_n(rst_n),
        .start(start_a), .src_base(src_a), .dst_base(dst_a),
        .busy(busy_a), .done(done_a),
        .rd_req(rect_a_rd_req), .rd_addr(rect_a_rd_addr), .rd_data(rd_data),
        .rd_valid(rect_a_rd_valid), .rd_ack(rect_a_rd_ack),
        .wr_req(rect_a_wr_req), .wr_addr(rect_a_wr_addr), .wr_data(rect_a_wr_data), .wr_ack(rect_a_wr_ack)
    );
    rectify_eng #(
        .H00(RB00), .H01(RB01), .H02(RB02),
        .H10(RB10), .H11(RB11), .H12(RB12),
        .H20(RB20), .H21(RB21), .H22(RB22)
    ) u_rect_b (
        .clk(clk), .rst_n(rst_n),
        .start(start_b), .src_base(src_b), .dst_base(dst_b),
        .busy(busy_b), .done(done_b),
        .rd_req(rect_b_rd_req), .rd_addr(rect_b_rd_addr), .rd_data(rd_data),
        .rd_valid(rect_b_rd_valid), .rd_ack(rect_b_rd_ack),
        .wr_req(rect_b_wr_req), .wr_addr(rect_b_wr_addr), .wr_data(rect_b_wr_data), .wr_ack(rect_b_wr_ack)
    );

    // 同一时刻只有一路引擎在跑：读/写口直接选当前那一路
    wire run_a = (st == S_RUNA) || (st == S_WAITA);
    assign rd_req  = run_a ? rect_a_rd_req  : rect_b_rd_req;
    assign rd_addr = run_a ? rect_a_rd_addr : rect_b_rd_addr;
    assign rect_a_rd_ack = rd_req & run_a & rd_ack;
    assign rect_b_rd_ack = rd_req & ~run_a & rd_ack;
    assign rect_a_rd_valid = rd_valid & run_a;
    assign rect_b_rd_valid = rd_valid & ~run_a;
    assign wr_req  = run_a ? rect_a_wr_req  : rect_b_wr_req;
    assign wr_addr = run_a ? rect_a_wr_addr : rect_b_wr_addr;
    assign wr_data = run_a ? rect_a_wr_data : rect_b_wr_data;
    assign rect_a_wr_ack = wr_ack & run_a;
    assign rect_b_wr_ack = wr_ack & ~run_a;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; start_a <= 1'b0; start_b <= 1'b0;
            a_src_sel <= 2'd0; b_src_sel <= 2'd0; last_a <= 1'b0; last_b <= 1'b0;
            busy <= 1'b0; done_tog <= 1'b0; run_a_req <= 1'b0; dst_bank <= 1'b0; rect_bank <= 1'b0;
        end else begin
            start_a <= 1'b0; start_b <= 1'b0;
            case (st)
            S_IDLE: begin
                busy <= 1'b0;
                if ((frame_ready_a && ready_bank_a != last_a) ||
                    (frame_ready_b && ready_bank_b != last_b)) begin
                    a_src_sel <= {1'b0, ready_bank_a};
                    b_src_sel <= {1'b0, ready_bank_b};
                    last_a <= ready_bank_a; last_b <= ready_bank_b;
                    start_a <= 1'b1; busy <= 1'b1;
                    st <= S_WAITA;
                end
            end
            S_WAITA: begin
                if (done_a) begin start_b <= 1'b1; st <= S_RUNB; end
            end
            S_RUNB: begin
                if (done_b) begin
                    rect_bank <= dst_bank; dst_bank <= ~dst_bank;
                    done_tog <= ~done_tog; st <= S_IDLE;
                end
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule
