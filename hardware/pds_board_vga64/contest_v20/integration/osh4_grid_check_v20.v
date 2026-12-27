// Non-metric installation test. Uses the same strict parser and geometry
// guard as the depth image, with no output pixels, DDR traffic or grid ID.
module osh4_grid_check_v20 #(
    parameter [31:0] GRID_CRC=0,parameter [7:0] EPOCH=1
)(
    input wire clk,rst,
    input wire lut_v,lut_sop,lut_eop,input wire [7:0] lut_byte,
    output wire lut_ack,installed,grid_error
);
    wire bad,valid;
    wire [23:0] addr;
    wire [7:0] data;
    udp_packet_framer #(.STRICT_LUT_V9(1),.LUT_EPOCH_V9(EPOCH)) parser(
        .clk(clk),.rst_n(!rst),.tx_start(1'b0),.tx_msg_type(8'd0),.tx_frame_id(8'd0),
        .tx_row_id(16'd0),.tx_payload_len(16'd0),.tx_pay_byte(8'd0),
        .udp_rx_valid(lut_v),.udp_rx_sop(lut_sop),.udp_rx_eop(lut_eop),
        .udp_rx_byte(lut_byte),.rx_pkt_err(bad),
        .lut_wr_en(valid),.lut_wr_addr(addr),.lut_wr_data(data),.lut_ack_req(lut_ack));
    hd_grid_guard_v20 #(.BUF_ROWS(32),.LOOKAHEAD_Y(12),.LOOKBACK_Y(12),
                       .IMG_W(1280),.IMG_H(720),.EXPECT_CRC(GRID_CRC)) verify_grid(
        .clk(clk),.rst_n(!rst),.byte_valid(valid),.chunk_last(lut_ack),.packet_bad(bad),
        .byte_address(addr),.byte_data(data),.idle(1'b1),
        .installed(installed),.fault(grid_error));
endmodule
