// =====================================================================
// tb_spi_slave —— 150MHz 过采样 SPI 从机自检
//   模式 0：SCK 空闲低，数据在上升沿采样
//   依次发 A5 5A 00 FF 55，检查 data/valid。
// =====================================================================
`timescale 1ns / 1ps

module tb_spi_slave;

    reg clk = 0;
    always #5.0 clk = ~clk;

    reg rst_n = 0;
    reg sck = 0;
    reg mosi = 0;
    reg cs_n = 1;

    wire [7:0] data;
    wire       valid;

    spi_slave dut (
        .clk   (clk),
        .rst_n (rst_n),
        .sck   (sck),
        .mosi  (mosi),
        .cs_n  (cs_n),
        .data  (data),
        .valid (valid)
    );

    // valid 延迟一拍观察，避免和 data 的非阻塞赋值竞争
    reg       valid_q = 0;
    reg [7:0] data_q  = 0;
    integer   got     = 0;
    always @(posedge clk) begin
        valid_q <= valid;
        if (valid_q) begin
            data_q <= data;
            got    <= got + 1;
        end
    end

    task send_bit;
        input b;
        begin
            mosi = b;
            #10 sck = 1;
            #20 sck = 0;
            #10;
        end
    endtask

    task send_byte;
        input [7:0] b;
        integer i;
        begin
            for (i = 7; i >= 0; i = i - 1)
                send_bit(b[i]);
        end
    endtask

    integer errors = 0;
    reg [7:0] exp [0:4];

    initial begin
        exp[0] = 8'hA5;
        exp[1] = 8'h5A;
        exp[2] = 8'h00;
        exp[3] = 8'hFF;
        exp[4] = 8'h55;

        repeat (10) @(posedge clk);
        rst_n = 1;
        #100;

        cs_n = 0;
        #100;
        send_byte(8'hA5);
        #100;
        send_byte(8'h5A);
        #100;
        send_byte(8'h00);
        #100;
        send_byte(8'hFF);
        #100;
        send_byte(8'h55);
        #200;
        cs_n = 1;
        #200;

        if (got != 5) begin
            $display("  [FAIL] got=%0d, expected 5", got);
            errors = errors + 1;
        end
        if (data_q !== 8'h55) begin
            $display("  [FAIL] last data=%02x, expected 55", data_q);
            errors = errors + 1;
        end

        if (errors == 0)
            $display("RESULT: PASS");
        else
            $display("RESULT: FAIL (%0d errors)", errors);
        $finish;
    end

endmodule
