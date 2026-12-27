`timescale 1ns/1ps
// Independent readback of the actual PDS-generated grid ROM.  No model of
// the ROM contents is connected to the device. Only a clock and addresses.
module tb_syn_rom;
    reg clk=0;
    always #20 clk=!clk;
    reg [14:0] address=0;
    wire [7:0] data;
    osh4_grid_rom_v20 rom(.clk(clk),.address(address),.data(data));
    integer f, k;
    initial begin
        f=$fopen("contents.bin","wb");
        if(!f)$fatal(1,"open");
        repeat(12)@(negedge clk);
        for(k=0;k<30108;k=k+1)begin
            address=k[14:0];
            @(posedge clk);
            #10;
            if((^data)===1'bx)$fatal(1,"output unknown at address %0d",k);
            $fwrite(f,"%c",data);
            @(negedge clk);
        end
        $fclose(f);
        $display("PASS all ROM words defined");
        $finish;
    end
    initial #2000000 $fatal(1,"timeout");
endmodule
