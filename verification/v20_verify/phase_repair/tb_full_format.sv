`timescale 1ns/1ns
// All 720 rows and every byte clock, without access to internal registers.
module tb_full_format;
    reg pclk=0,rst=1,vs=0,href=0;
    always #1 pclk=!pclk;
    wire strict,ta,tb;
    wire [1:0] verdict;
    hd_sensor_format_v20 legacy(pclk,rst,vs,href,ta,strict);
    hd_sensor_format_v20 #(.REPORT_SHORT(1)) candidate(pclk,rst,vs,href,tb,verdict);
    task automatic sync_frame(input [1:0] expected);
        begin
            vs=1;repeat(4)@(negedge pclk);vs=0;
            if(strict!==expected[0] || verdict!==expected || ta!==tb)
                $fatal(1,"unexpected format %b %b vs %b",strict,verdict,expected);
        end
    endtask
    task automatic raster(input integer shorts,input [1:0] expected);
        integer y,n;
        begin
            repeat(30*3024)@(negedge pclk);
            for(y=0;y<720;y=y+1)begin
                n=(y==719 && shorts>0) ? 2558 : (y==21 && shorts>1) ? 2559 : 2560;
                href=1;repeat(n)@(negedge pclk);
                href=0;repeat(3024-n)@(negedge pclk);
            end
            sync_frame(expected);
        end
    endtask
    initial begin
        repeat(4)@(negedge pclk);rst=0;repeat(6)@(negedge pclk);
        sync_frame(0);
        raster(0,2'b11);
        raster(1,2'b10);
        raster(2,2'b00);
        $display("PASS format 3 x 720 physical rows, strict and one-short verdicts");
        $finish;
    end
endmodule
