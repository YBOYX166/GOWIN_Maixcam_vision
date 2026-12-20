// =====================================================================
// mdio_master —— MDIO clause22 读写 + 自动识别 YT8531 PHY 并配置 RGMII 延时
//   MDC=2.5MHz (125MHz/50)。实测该 PHY 的读数据比标准早 1 bit，采样用
//   bit 47..62（标准 48..63）；写数据同样放 47..62。
//   流程: 扫 addr 0..31 读 reg2(ID1) -> reg3(ID2) -> reg0(BMCR)
//         -> 扩展寄存器(0x1E=地址, 0x1F=数据):
//            读 0xA003(当前 RGMII 配置) / 0xA001
//            写 0xA001 |= 0x0100 (RXC 1.9ns delay)
//            写 0xA003: RX delay=13(1.95ns), GE TX delay=13
//            回读确认
// =====================================================================
`timescale 1ns / 1ps
module mdio_master (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start_en,
    output reg         mdc,
    output reg         mdio_o,
    output reg         mdio_oe,
    input  wire        mdio_i,
    output reg         found,
    output reg  [4:0]  found_addr,
    output reg  [15:0] id1, id2, bmcr,
    output reg  [15:0] r_a003, r_a001, r_a003_after, r_a001_after,
    output reg  [15:0] bmcr2, bmsr2, t1000c, lpabil, t1000s,
    output reg         done,
    output wire [7:0]  dbg,
    output wire [15:0] last_rx
);
    localparam [5:0] HALF = 6'd24;

    // -------- 单次事务引擎 --------
    reg        txn_start, txn_write, txn_busy, txn_done;
    reg [4:0]  txn_addr, txn_reg;
    reg [15:0] txn_wdata, txn_rdata;
    reg [5:0]  bi, cnt;
    reg [15:0] rxshift;

    reg drv_oe, drv_val;
    always @(*) begin
        drv_oe  = 1'b1;
        drv_val = 1'b0;
        if (bi < 6'd32) begin
            drv_oe = 1'b1; drv_val = 1'b1;                 // preamble
        end else if (bi == 6'd32) begin
            drv_oe = 1'b1; drv_val = 1'b0;                 // ST=0
        end else if (bi == 6'd33) begin
            drv_oe = 1'b1; drv_val = 1'b1;                 // ST=1
        end else if (bi == 6'd34) begin
            drv_oe = 1'b1; drv_val = txn_write ? 1'b0 : 1'b1;   // OP bit1
        end else if (bi == 6'd35) begin
            drv_oe = 1'b1; drv_val = txn_write ? 1'b1 : 1'b0;   // OP bit0
        end else if (bi <= 6'd40) begin
            drv_oe = 1'b1; drv_val = txn_addr[5'd40 - bi];      // PHYAD
        end else if (bi <= 6'd45) begin
            drv_oe = 1'b1; drv_val = txn_reg[5'd45 - bi];       // REGAD
        end else if (bi == 6'd46) begin
            drv_oe = txn_write; drv_val = 1'b1;             // TA1: 写=1, 读=释放
        end else if (bi == 6'd47) begin
            drv_oe = txn_write; drv_val = 1'b0;             // TA2: 写=0, 读=释放
        end else if (bi >= 6'd48 && bi <= 6'd63) begin
            if (txn_write) begin
                drv_oe = 1'b1; drv_val = txn_wdata[5'd63 - bi]; // 48..63 数据
            end else begin
                drv_oe = 1'b0; drv_val = 1'b0;                  // 读: 释放
            end
        end else begin
            drv_oe = 1'b0; drv_val = 1'b0;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            txn_busy <= 1'b0; txn_done <= 1'b0; mdc <= 1'b0;
            mdio_o <= 1'b0; mdio_oe <= 1'b0; bi <= 6'd0; cnt <= 6'd0;
            rxshift <= 16'd0; txn_rdata <= 16'd0;
        end else begin
            txn_done <= 1'b0;
            if (!txn_busy) begin
                mdc <= 1'b0; mdio_oe <= 1'b0; mdio_o <= 1'b0;
                if (txn_start) begin
                    txn_busy <= 1'b1; bi <= 6'd0; cnt <= 6'd0; rxshift <= 16'd0;
                    mdio_oe <= 1'b1; mdio_o <= 1'b1;
                end
            end else begin
                if (cnt == HALF) begin
                    mdc <= 1'b1; cnt <= cnt + 6'd1;
                    if (bi >= 6'd48 && bi <= 6'd63) rxshift <= {rxshift[14:0], mdio_i};
                end else if (cnt == 6'd49) begin
                    mdc <= 1'b0; cnt <= 6'd0;
                    if (bi == 6'd63) begin
                        txn_busy <= 1'b0;
                        txn_done <= 1'b1;
                        txn_rdata <= rxshift;
                        mdio_oe  <= 1'b0;
                    end else begin
                        bi <= bi + 6'd1;
                    end
                end else begin
                    cnt <= cnt + 6'd1;
                    if (cnt == 6'd0) begin
                        mdio_oe <= drv_oe; mdio_o <= drv_val;
                    end
                end
            end
        end
    end

    // -------- 脚本化流程 --------
    localparam [2:0] Q_SCAN=3'd0, Q_LAUNCH=3'd1, Q_WAIT=3'd2, Q_WAITRST=3'd3, Q_WAITSCAN=3'd4;
    reg [2:0]  st;
    reg [5:0]  pc;
    reg [4:0]  sc_addr;
    reg [15:0] ext_val, ext_val2;
    reg [21:0] wcnt;
    reg        start_req;
    reg [15:0] bmcr2, bmsr2, t1000c, lpabil, t1000s;

    reg [4:0]  t_reg;
    reg        t_wr;
    reg [15:0] t_wdata;
    always @(*) begin
        t_reg = 5'd2; t_wr = 1'b0; t_wdata = 16'd0;
        case (pc)
            6'd0:  t_reg = 5'd2;
            6'd1:  t_reg = 5'd3;
            6'd2:  t_reg = 5'd0;
            6'd3:  begin t_reg = 5'd0; t_wr = 1'b1; t_wdata = 16'h8000; end
            6'd5:  begin t_reg = 5'd9; t_wr = 1'b1; t_wdata = 16'h0300; end
            6'd6:  begin t_reg = 5'd0; t_wr = 1'b1; t_wdata = 16'h1200; end
            6'd7:  begin t_reg = 5'd30; t_wr = 1'b1; t_wdata = 16'hA003; end
            6'd8:  t_reg = 5'd31;
            6'd9:  begin t_reg = 5'd30; t_wr = 1'b1; t_wdata = 16'hA001; end
            6'd10: t_reg = 5'd31;
            6'd11: begin t_reg = 5'd30; t_wr = 1'b1; t_wdata = 16'hA001; end
            6'd12: begin t_reg = 5'd31; t_wr = 1'b1; t_wdata = ext_val2 | 16'h0100; end
            6'd13: begin t_reg = 5'd30; t_wr = 1'b1; t_wdata = 16'hA003; end
            6'd14: begin t_reg = 5'd31; t_wr = 1'b1; t_wdata = (ext_val & 16'hC3F0) | 16'h340D; end
            6'd15: begin t_reg = 5'd30; t_wr = 1'b1; t_wdata = 16'hA003; end
            6'd16: t_reg = 5'd31;
            6'd17: begin t_reg = 5'd30; t_wr = 1'b1; t_wdata = 16'hA001; end
            6'd18: t_reg = 5'd31;
            6'd19: t_reg = 5'd0;
            6'd20: t_reg = 5'd1;
            6'd21: t_reg = 5'd9;
            6'd22: t_reg = 5'd5;
            6'd23: t_reg = 5'd10;
            default: t_reg = 5'd2;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= Q_SCAN; pc <= 6'd0; sc_addr <= 5'd0; wcnt <= 22'd0;
            found <= 1'b0; found_addr <= 5'd0; id1 <= 16'd0; id2 <= 16'd0; bmcr <= 16'd0;
            r_a003 <= 16'd0; r_a001 <= 16'd0; r_a003_after <= 16'd0; r_a001_after <= 16'd0;
            bmcr2 <= 16'd0; bmsr2 <= 16'd0; t1000c <= 16'd0; lpabil <= 16'd0; t1000s <= 16'd0;
            ext_val <= 16'd0; ext_val2 <= 16'd0; done <= 1'b0; start_req <= 1'b0;
            txn_start <= 1'b0; txn_write <= 1'b0; txn_addr <= 5'd0; txn_reg <= 5'd0; txn_wdata <= 16'd0;
        end else begin
            txn_start <= 1'b0;
            done <= 1'b0;
            if (txn_busy) start_req <= 1'b0;
            if (start_en) begin
                case (st)
                Q_SCAN: begin
                    if (!txn_busy && !txn_done && !start_req) begin
                        txn_write <= 1'b0; txn_reg <= 5'd2; txn_addr <= sc_addr;
                        txn_start <= 1'b1; start_req <= 1'b1; st <= Q_WAIT;
                    end
                end
                Q_LAUNCH: begin
                    if (!txn_busy && !txn_done && !start_req) begin
                        txn_write <= t_wr; txn_reg <= t_reg; txn_addr <= sc_addr; txn_wdata <= t_wdata;
                        txn_start <= 1'b1; start_req <= 1'b1; st <= Q_WAIT;
                    end
                end
                Q_WAIT: begin
                    if (txn_done) begin
                        case (pc)
                        6'd0: begin
                            if (txn_rdata != 16'h0000 && txn_rdata != 16'hFFFF) begin
                                found <= 1'b1; found_addr <= sc_addr; id1 <= txn_rdata; pc <= 6'd1; st <= Q_LAUNCH;
                            end else if (sc_addr == 5'd31) begin
                                pc <= 6'd0; sc_addr <= 5'd0; wcnt <= 22'd0; st <= Q_WAITSCAN;
                            end else begin
                                sc_addr <= sc_addr + 5'd1; st <= Q_SCAN;
                            end
                        end
                        6'd1: begin id2 <= txn_rdata; pc <= 6'd2; st <= Q_LAUNCH; end
                        6'd2: begin bmcr <= txn_rdata; pc <= 6'd3; st <= Q_LAUNCH; end
                        6'd3: begin pc <= 6'd4; wcnt <= 22'd0; st <= Q_WAITRST; end
                        6'd8: begin r_a003 <= txn_rdata; ext_val <= txn_rdata; pc <= 6'd9; st <= Q_LAUNCH; end
                        6'd10: begin r_a001 <= txn_rdata; ext_val2 <= txn_rdata; pc <= 6'd11; st <= Q_LAUNCH; end
                        6'd16: begin r_a003_after <= txn_rdata; pc <= 6'd17; st <= Q_LAUNCH; end
                        6'd18: begin r_a001_after <= txn_rdata; pc <= 6'd19; st <= Q_LAUNCH; end
                        6'd19: begin bmcr2 <= txn_rdata; pc <= 6'd20; st <= Q_LAUNCH; end
                        6'd20: begin bmsr2 <= txn_rdata; pc <= 6'd21; st <= Q_LAUNCH; end
                        6'd21: begin t1000c <= txn_rdata; pc <= 6'd22; st <= Q_LAUNCH; end
                        6'd22: begin lpabil <= txn_rdata; pc <= 6'd23; st <= Q_LAUNCH; end
                        6'd23: begin t1000s <= txn_rdata; pc <= 6'd24; done <= 1'b1; st <= Q_WAIT; end
                        default: begin
                            pc <= pc + 6'd1;
                            st <= Q_LAUNCH;
                        end
                        endcase
                    end
                end
                Q_WAITRST: begin
                    wcnt <= wcnt + 22'd1;
                    if (wcnt == 22'h3FFFFF) begin
                        pc <= 6'd5; st <= Q_LAUNCH;
                    end
                end
                Q_WAITSCAN: begin
                    wcnt <= wcnt + 22'd1;
                    if (wcnt == 22'h3FFFFF) begin
                        wcnt <= 22'd0; sc_addr <= 5'd0; pc <= 6'd0; st <= Q_SCAN;
                    end
                end
                default: st <= Q_SCAN;
                endcase
            end
        end
    end

    assign dbg = {pc[2:0], txn_busy, txn_done, start_req, start_en, mdio_oe};
    assign last_rx = txn_rdata;
endmodule
