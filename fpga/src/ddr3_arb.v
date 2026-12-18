// =====================================================================
// ddr3_arb —— DDR3 用户接口仲裁：读优先，两路写（A/B）轮询
//   cmd: 3'b000=写, 3'b001=读；burst=1 (BL8)；一拍 256bit
// =====================================================================
`timescale 1ns / 1ps
module ddr3_arb (
    input  wire         clk,
    input  wire         rst_n,

    input  wire         wr_req_a,
    input  wire [28:0]  wr_addr_a,
    input  wire [255:0] wr_data_a,
    output reg          wr_ack_a,

    input  wire         wr_req_b,
    input  wire [28:0]  wr_addr_b,
    input  wire [255:0] wr_data_b,
    output reg          wr_ack_b,

    input  wire         rd_req,
    input  wire [28:0]  rd_addr,
    output reg          rd_ack,
    output reg  [255:0] rd_data,
    output reg          rd_valid,

    input  wire         cmd_ready,
    input  wire         wr_data_rdy,
    input  wire [255:0] ip_rd_data,
    input  wire         ip_rd_valid,
    output reg  [2:0]   cmd,
    output reg          cmd_en,
    output reg  [28:0]  addr,
    output reg          wr_en,
    output reg          wr_end,
    output reg  [255:0] wdata,
    output wire [31:0]  wmask,
    output wire         burst,
    output wire         sr_req,
    output wire         ref_req
);
    assign wmask  = 32'd0;
    assign burst  = 1'b1;
    assign sr_req = 1'b0;
    assign ref_req= 1'b0;

    localparam IDLE=3'd0, RD_CMD=3'd1, WR_CMD=3'd2, RD=3'd3, WR=3'd4;
    reg [2:0] st;
    reg       wr_sel;      // 0=A,1=B
    reg       wr_pref;     // 两路都请求时轮询

    wire any_wr = wr_req_a | wr_req_b;
    wire sel_a = wr_req_a & (~wr_req_b | ~wr_pref);
    wire sel_b = wr_req_b & (~wr_req_a | wr_pref);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= IDLE; cmd <= 3'd0; cmd_en <= 1'b0; addr <= 29'd0;
            wr_en <= 1'b0; wr_end <= 1'b0; wdata <= 256'd0;
            wr_ack_a <= 1'b0; wr_ack_b <= 1'b0;
            rd_ack <= 1'b0; rd_data <= 256'd0; rd_valid <= 1'b0;
            wr_sel <= 1'b0; wr_pref <= 1'b0;
        end else begin
            wr_ack_a <= 1'b0; wr_ack_b <= 1'b0;
            rd_ack <= 1'b0; rd_valid <= 1'b0;

            case (st)
                IDLE: begin
                    cmd_en <= 1'b0; wr_en <= 1'b0; wr_end <= 1'b0;
                    if (rd_req) begin
                        cmd <= 3'b001; addr <= rd_addr; cmd_en <= 1'b1;
                        st <= RD_CMD;
                    end else if (any_wr) begin
                        if (sel_a) begin
                            wr_sel <= 1'b0; cmd <= 3'b000; addr <= wr_addr_a; wdata <= wr_data_a;
                        end else begin
                            wr_sel <= 1'b1; cmd <= 3'b000; addr <= wr_addr_b; wdata <= wr_data_b;
                        end
                        cmd_en <= 1'b1;
                        wr_en  <= 1'b1;
                        wr_end <= 1'b1;
                        st <= WR_CMD;
                    end
                end

                RD_CMD: begin
                    if (cmd_ready) begin
                        cmd_en <= 1'b0; rd_ack <= 1'b1; st <= RD;
                    end
                end

                WR_CMD: begin
                    // cmd and write data are accepted independently: drop each
                    // enable as soon as its own ready is seen, so the command is
                    // not accepted a second time while waiting for the data.
                    if (cmd_ready) cmd_en <= 1'b0;
                    if (wr_data_rdy) begin wr_en <= 1'b0; wr_end <= 1'b0; end
                    if ((!cmd_en || cmd_ready) && (!wr_en || wr_data_rdy)) begin
                        cmd_en <= 1'b0; wr_en <= 1'b0; wr_end <= 1'b0;
                        if (wr_sel) wr_ack_b <= 1'b1; else wr_ack_a <= 1'b1;
                        wr_pref <= ~wr_pref;
                        st <= WR;
                    end
                end

                RD: begin
                    if (ip_rd_valid) begin
                        rd_data <= ip_rd_data; rd_valid <= 1'b1; st <= IDLE;
                    end
                end

                WR: st <= IDLE;
                default: st <= IDLE;
            endcase
        end
    end
endmodule
