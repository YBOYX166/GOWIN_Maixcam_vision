// 115200 8N1, 100MHz
`timescale 1ns / 1ps
module uart_tx (
    input  wire       clk,
    input  wire       rst_n,
    input  wire [7:0] data,
    input  wire       send,
    output reg        tx,
    output reg        busy
);
    localparam DIV = 10'd868;
    reg [9:0]  cnt;
    reg [3:0]  bitn;
    reg [7:0]  sh;
    reg [1:0]  st;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tx <= 1'b1; busy <= 1'b0; cnt <= 10'd0; bitn <= 4'd0; sh <= 8'd0; st <= 2'd0;
        end else begin
            case (st)
                2'd0: begin
                    tx <= 1'b1;
                    if (send) begin sh <= data; busy <= 1'b1; tx <= 1'b0; cnt <= 10'd0; st <= 2'd1; end
                end
                2'd1: begin // start bit
                    if (cnt == DIV - 1) begin cnt <= 10'd0; bitn <= 4'd0; tx <= sh[0]; st <= 2'd2; end
                    else cnt <= cnt + 1'b1;
                end
                2'd2: begin // 8 data
                    if (cnt == DIV - 1) begin
                        cnt <= 10'd0;
                        if (bitn == 4'd7) begin tx <= 1'b1; st <= 2'd3; end
                        else begin bitn <= bitn + 1'b1; sh <= {1'b0, sh[7:1]}; tx <= sh[1]; end
                    end else cnt <= cnt + 1'b1;
                end
                2'd3: begin // stop
                    if (cnt == DIV - 1) begin cnt <= 10'd0; busy <= 1'b0; tx <= 1'b1; st <= 2'd0; end
                    else cnt <= cnt + 1'b1;
                end
                default: st <= 2'd0;
            endcase
        end
    end
endmodule
