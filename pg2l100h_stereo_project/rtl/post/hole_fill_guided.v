// =============================================================================
// hole_fill_guided.v — 成员 B: 硅片同步 BRAM 单行双乒乓边缘引导空洞补全 (v3 限跨度+来源标签版)
//
// 核心升级:
//   1) 100% 严格 1R1W 同步 BRAM 读 (fwd_buf 61b + out_buf 26b -> 零 Adm-4096!)
//   2) 新增有界补洞最大跨度 MAX_SPAN (默认 0 表示无限制以兼容历史位精确对拍; 实机顶层设为 24px,
//      彻底杜绝单点污染整行!)
//   3) 新增 2-bit 证据来源标签 out_src_tag (00=INVALID, 01=MED_VALID, 10=HOLE_FILLED)
//      与补洞后真实无效计数 out_fill_inv_cnt, 绝不把补全率混为传感器有效率!
// =============================================================================
module hole_fill_guided #(
    parameter IMG_W       = 640,
    parameter IMG_H       = 480,
    parameter LUMA_MARGIN = 8,
    parameter MAX_SPAN    = 0     // 0=不限跨度(严格对齐legacy黄金模型); >0=最大允许补洞像素跨度(如24)
)(
    input  wire        clk,
    input  wire        rst_n,

    input  wire        in_valid,
    input  wire        in_sof,
    input  wire        in_eol,
    input  wire [15:0] in_disp_q4,
    input  wire [7:0]  in_luma,

    output reg         out_valid,
    output reg         out_sof,
    output reg         out_eol,
    output reg  [15:0] out_disp_q4,
    output reg  [7:0]  out_luma,
    output reg  [1:0]  out_src_tag,     // 2'd0=INVALID, 2'd1=MED_VALID, 2'd2=HOLE_FILLED
    output reg  [19:0] out_fill_inv_cnt
);
    localparam [15:0] INVALID_Q4 = 16'hFFFF;

    // fwd_buf: {in_disp_q4[15:0], in_luma[7:0], nx_lv[0], nx_ld[15:0], nx_li[7:0], nx_ldist[11:0]} = 61 bit
    // out_buf: {filled_w[15:0], f_oi[7:0], src_tag_w[1:0]} = 26 bit
    (* syn_ramstyle = "block_ram" *) reg [60:0] fwd_buf [0:2*IMG_W-1];
    (* syn_ramstyle = "block_ram" *) reg [25:0] out_buf [0:2*IMG_W-1];

    reg [11:0] wr_x, wr_y;
    reg        wr_bank;
    reg        cur_lv;
    reg [15:0] cur_ld;
    reg [7:0]  cur_li;
    reg [11:0] cur_ldist;

    wire [11:0] wx_eff = (in_valid && in_sof) ? 12'd0 : wr_x;
    wire [11:0] wy_eff = (in_valid && in_sof) ? 12'd0 : wr_y;
    wire        in_ok  = (in_disp_q4 != INVALID_Q4);
    wire [11:0] nx_ldist = (wx_eff == 12'd0) ? (in_ok ? 12'd0 : 12'hFFF) :
                           (in_ok ? 12'd0 : ((cur_ldist == 12'hFFF) ? 12'hFFF : (cur_ldist + 12'd1)));
    wire        l_span_ok = (MAX_SPAN == 0) ? 1'b1 : (nx_ldist <= MAX_SPAN[11:0]);
    wire        nx_lv  = (wx_eff == 12'd0) ? in_ok : (in_ok ? 1'b1 : (cur_lv && l_span_ok));
    wire [15:0] nx_ld  = (wx_eff == 12'd0) ? (in_ok ? in_disp_q4 : INVALID_Q4) : (in_ok ? in_disp_q4 : cur_ld);
    wire [7:0]  nx_li  = (wx_eff == 12'd0) ? (in_ok ? in_luma    : 8'd0)       : (in_ok ? in_luma    : cur_li);

    // 反向扫描控制状态
    reg        bwd_act, bwd_src_bank, bwd_dst_bank;
    reg [11:0] bwd_x, bwd_y;
    reg        bwd_pend, bwd_pend_bank;
    reg [11:0] bwd_pend_y;

    reg        b1_v, b1_dst_bank;
    reg [11:0] b1_x, b1_y;
    reg [60:0] b1_entry;
    reg        bwd_rv;
    reg [15:0] bwd_rd;
    reg [7:0]  bwd_ri;
    reg [11:0] bwd_rdist;

    // 正向输出控制状态
    reg        out_act, out_src_bank;
    reg [11:0] out_x, out_y;
    reg        out_pend, out_pend_bank;
    reg [11:0] out_pend_y;

    reg        o1_v;
    reg [11:0] o1_x, o1_y;
    reg [25:0] o1_entry;

    wire fwd_row_done = in_valid && (wx_eff == IMG_W - 1);
    wire bwd_row_done = b1_v && (b1_x == 12'd0);

    wire [12:0] fwd_wr_addr = wr_bank      ? ({1'b0, wx_eff} + IMG_W[12:0]) : {1'b0, wx_eff};
    wire [12:0] fwd_rd_addr = bwd_src_bank ? ({1'b0, bwd_x}  + IMG_W[12:0]) : {1'b0, bwd_x};
    wire [12:0] out_wr_addr = b1_dst_bank  ? ({1'b0, b1_x}   + IMG_W[12:0]) : {1'b0, b1_x};
    wire [12:0] out_rd_addr = out_src_bank ? ({1'b0, out_x}  + IMG_W[12:0]) : {1'b0, out_x};

    wire [15:0] f_od = b1_entry[60:45];
    wire [7:0]  f_oi = b1_entry[44:37];
    wire        f_lv = b1_entry[36];
    wire [15:0] f_ld = b1_entry[35:20];
    wire [7:0]  f_li = b1_entry[19:12];

    wire        b1_is_first = (b1_x == IMG_W - 1);
    wire [11:0] rdist_cur   = b1_is_first ? 12'hFFF : ((bwd_rdist == 12'hFFF) ? 12'hFFF : (bwd_rdist + 12'd1));
    wire        r_span_ok   = (MAX_SPAN == 0) ? 1'b1 : (rdist_cur <= MAX_SPAN[11:0]);
    wire        rv_eff      = b1_is_first ? 1'b0       : (bwd_rv && r_span_ok);
    wire [15:0] rd_eff      = b1_is_first ? INVALID_Q4 : bwd_rd;
    wire [7:0]  ri_eff      = b1_is_first ? 8'd0       : bwd_ri;

    wire        f_ok = (f_od != INVALID_Q4);
    wire [7:0]  dl_w = (f_oi >= f_li)   ? (f_oi - f_li)   : (f_li - f_oi);
    wire [7:0]  dr_w = (f_oi >= ri_eff) ? (f_oi - ri_eff) : (ri_eff - f_oi);
    wire [8:0]  dl_m = {1'b0, dl_w} + LUMA_MARGIN[8:0];
    wire [8:0]  dr_m = {1'b0, dr_w} + LUMA_MARGIN[8:0];

    reg [15:0] filled_w;
    reg [1:0]  src_tag_w;
    always @(*) begin
        if (f_ok) begin
            filled_w  = f_od;
            src_tag_w = 2'd1; // MED_VALID
        end else if (f_lv && rv_eff) begin
            src_tag_w = 2'd2; // HOLE_FILLED
            if (dl_m < {1'b0, dr_w})
                filled_w = f_ld;
            else if (dr_m < {1'b0, dl_w})
                filled_w = rd_eff;
            else
                filled_w = (f_ld <= rd_eff) ? f_ld : rd_eff;
        end else if (f_lv) begin
            filled_w  = f_ld;
            src_tag_w = 2'd2;
        end else if (rv_eff) begin
            filled_w  = rd_eff;
            src_tag_w = 2'd2;
        end else begin
            filled_w  = INVALID_Q4;
            src_tag_w = 2'd0; // INVALID
        end
    end

    reg [19:0] inv_acc;

    always @(posedge clk) begin
        if (!rst_n) begin
            wr_x <= 12'd0; wr_y <= 12'd0; wr_bank <= 1'b0;
            cur_lv <= 1'b0; cur_ld <= INVALID_Q4; cur_li <= 8'd0; cur_ldist <= 12'hFFF;
            bwd_act <= 1'b0; bwd_src_bank <= 1'b0; bwd_dst_bank <= 1'b0;
            bwd_x <= 12'd0; bwd_y <= 12'd0;
            bwd_pend <= 1'b0; bwd_pend_bank <= 1'b0; bwd_pend_y <= 12'd0;
            b1_v <= 1'b0; b1_dst_bank <= 1'b0; b1_x <= 12'd0; b1_y <= 12'd0; b1_entry <= 61'd0;
            bwd_rv <= 1'b0; bwd_rd <= INVALID_Q4; bwd_ri <= 8'd0; bwd_rdist <= 12'hFFF;
            out_act <= 1'b0; out_src_bank <= 1'b0; out_x <= 12'd0; out_y <= 12'd0;
            out_pend <= 1'b0; out_pend_bank <= 1'b0; out_pend_y <= 12'd0;
            o1_v <= 1'b0; o1_x <= 12'd0; o1_y <= 12'd0; o1_entry <= 26'd0;
            out_valid <= 1'b0; out_sof <= 1'b0; out_eol <= 1'b0;
            out_disp_q4 <= INVALID_Q4; out_luma <= 8'd0; out_src_tag <= 2'd0;
            inv_acc <= 20'd0; out_fill_inv_cnt <= 20'd0;
        end else begin
            if (in_valid) begin
                fwd_buf[fwd_wr_addr] <= {in_disp_q4, in_luma, nx_lv, nx_ld, nx_li, nx_ldist};
                cur_lv <= nx_lv; cur_ld <= nx_ld; cur_li <= nx_li; cur_ldist <= nx_ldist;
                if (wx_eff == IMG_W - 1) begin
                    wr_x    <= 12'd0;
                    wr_y    <= (wy_eff == IMG_H - 1) ? 12'd0 : (wy_eff + 12'd1);
                    wr_bank <= ~wr_bank;
                end else begin
                    wr_x <= wx_eff + 12'd1;
                    wr_y <= wy_eff;
                end
            end

            b1_v <= bwd_act;
            if (bwd_act) begin
                b1_entry    <= fwd_buf[fwd_rd_addr];
                b1_x        <= bwd_x;
                b1_y        <= bwd_y;
                b1_dst_bank <= bwd_dst_bank;
                if (bwd_x == 12'd0) begin
                    bwd_dst_bank <= ~bwd_dst_bank;
                    if (bwd_pend) begin
                        bwd_src_bank <= bwd_pend_bank;
                        bwd_y        <= bwd_pend_y;
                        bwd_x        <= IMG_W[11:0] - 12'd1;
                        bwd_pend     <= fwd_row_done;
                        if (fwd_row_done) begin
                            bwd_pend_bank <= wr_bank;
                            bwd_pend_y    <= wy_eff;
                        end
                    end else if (fwd_row_done) begin
                        bwd_src_bank <= wr_bank;
                        bwd_y        <= wy_eff;
                        bwd_x        <= IMG_W[11:0] - 12'd1;
                    end else begin
                        bwd_act <= 1'b0;
                    end
                end else begin
                    bwd_x <= bwd_x - 12'd1;
                    if (fwd_row_done) begin
                        bwd_pend      <= 1'b1;
                        bwd_pend_bank <= wr_bank;
                        bwd_pend_y    <= wy_eff;
                    end
                end
            end else begin
                if (bwd_pend) begin
                    bwd_act      <= 1'b1;
                    bwd_src_bank <= bwd_pend_bank;
                    bwd_y        <= bwd_pend_y;
                    bwd_x        <= IMG_W[11:0] - 12'd1;
                    bwd_pend     <= fwd_row_done;
                    if (fwd_row_done) begin
                        bwd_pend_bank <= wr_bank;
                        bwd_pend_y    <= wy_eff;
                    end
                end else if (fwd_row_done) begin
                    bwd_act      <= 1'b1;
                    bwd_src_bank <= wr_bank;
                    bwd_y        <= wy_eff;
                    bwd_x        <= IMG_W[11:0] - 12'd1;
                end
            end

            if (b1_v) begin
                out_buf[out_wr_addr] <= {filled_w, f_oi, src_tag_w};
                if (f_ok) begin
                    bwd_rv    <= 1'b1;
                    bwd_rd    <= f_od;
                    bwd_ri    <= f_oi;
                    bwd_rdist <= 12'd0;
                end else if (b1_is_first) begin
                    bwd_rv    <= 1'b0;
                    bwd_rd    <= INVALID_Q4;
                    bwd_ri    <= 8'd0;
                    bwd_rdist <= 12'hFFF;
                end else begin
                    bwd_rdist <= rdist_cur;
                end
            end

            o1_v <= out_act;
            if (out_act) begin
                o1_entry <= out_buf[out_rd_addr];
                o1_x     <= out_x;
                o1_y     <= out_y;
                if (out_x == IMG_W - 1) begin
                    if (out_pend) begin
                        out_src_bank <= out_pend_bank;
                        out_y        <= out_pend_y;
                        out_x        <= 12'd0;
                        out_pend     <= bwd_row_done;
                        if (bwd_row_done) begin
                            out_pend_bank <= b1_dst_bank;
                            out_pend_y    <= b1_y;
                        end
                    end else if (bwd_row_done) begin
                        out_src_bank <= b1_dst_bank;
                        out_y        <= b1_y;
                        out_x        <= 12'd0;
                    end else begin
                        out_act <= 1'b0;
                    end
                end else begin
                    out_x <= out_x + 12'd1;
                    if (bwd_row_done) begin
                        out_pend      <= 1'b1;
                        out_pend_bank <= b1_dst_bank;
                        out_pend_y    <= b1_y;
                    end
                end
            end else begin
                if (out_pend) begin
                    out_act      <= 1'b1;
                    out_src_bank <= out_pend_bank;
                    out_y        <= out_pend_y;
                    out_x        <= 12'd0;
                    out_pend     <= bwd_row_done;
                    if (bwd_row_done) begin
                        out_pend_bank <= b1_dst_bank;
                        out_pend_y    <= b1_y;
                    end
                end else if (bwd_row_done) begin
                    out_act      <= 1'b1;
                    out_src_bank <= b1_dst_bank;
                    out_y        <= b1_y;
                    out_x        <= 12'd0;
                end
            end

            out_valid <= o1_v;
            if (o1_v) begin
                out_sof     <= (o1_x == 12'd0) && (o1_y == 12'd0);
                out_eol     <= (o1_x == IMG_W - 1);
                out_disp_q4 <= o1_entry[25:10];
                out_luma    <= o1_entry[9:2];
                out_src_tag <= o1_entry[1:0];
                if (o1_x == 12'd0 && o1_y == 12'd0) begin
                    inv_acc          <= (o1_entry[25:10] == INVALID_Q4) ? 20'd1 : 20'd0;
                    out_fill_inv_cnt <= (o1_entry[25:10] == INVALID_Q4) ? 20'd1 : 20'd0;
                end else begin
                    inv_acc          <= inv_acc + ((o1_entry[25:10] == INVALID_Q4) ? 20'd1 : 20'd0);
                    out_fill_inv_cnt <= inv_acc + ((o1_entry[25:10] == INVALID_Q4) ? 20'd1 : 20'd0);
                end
            end else begin
                out_sof <= 1'b0;
                out_eol <= 1'b0;
            end
        end
    end
endmodule
