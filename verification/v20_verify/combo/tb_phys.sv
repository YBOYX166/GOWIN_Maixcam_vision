`timescale 1ns/1fs
// Primitive-level digital check only, sampling at a nominal 2 ns PHY delay.
module tb_phys;
    parameter integer COUNT=1414*16;
    reg clk=0,rst=1;
    always #18.518519 clk=!clk;
    wire txc,txctl;
    wire [3:0] txd;
    reg [8:0] sample=0;
    reg [8:0] bytes[0:COUNT-1];
`ifdef CHECK_PLL
    wire core,tx,locked;
    osh4_clocks_v20 clocks(.clk(clk),.core(core),.tx(tx),.locked(locked));
    localparam LIMIT=256;
`else
    reg core=0,tx=0;
    wire locked=1;
    always #9.259259 core=!core;
    always #4 tx=!tx;
    localparam LIMIT=COUNT;
`endif
    osh4_rgmii_v20 rgmii(.tx(tx),.trst(rst),.en(sample[8]),.octet(sample[7:0]),
                         .txc(txc),.txctl(txctl),.txd(txd));
    realtime first_t,first_c,period_t,period_c;
    integer sent,j,k;
    reg [3:0] lo;
    reg valid;
    initial begin
        $readmemh("physical.mem",bytes);
        wait(locked===1'b1);
        repeat(32)@(negedge tx);
        rst=0;sent=0;j=0;
        fork
            begin
                @(posedge core);first_c=$realtime;
                repeat(250)@(posedge core);
                period_c=($realtime-first_c)/250.0;
                if(period_c<18.50 || period_c>18.54)$fatal(1,"bad 54 MHz: %f ns",period_c);
            end
            begin
                @(posedge txc);first_t=$realtime;
                repeat(250)@(posedge txc);
                period_t=($realtime-first_t)/250.0;
                if(period_t<7.99 || period_t>8.01)$fatal(1,"bad 125 MHz: %f ns",period_t);
            end
            begin
                for(k=0;k<LIMIT;k=k+1)begin @(negedge tx);sample=bytes[k];end
                @(negedge tx);sample=0;
            end
            begin
                while(j<LIMIT)begin
                    @(posedge txc);#2;lo=txd;valid=txctl;
                    @(negedge txc);#2;
                    if(valid || sent)begin
                        sent=1;
                        if(valid!==txctl || {valid,txd,lo}!==bytes[j] || locked!==1)
                            $fatal(1,"byte %0d valid %b/%b data %h expected %h",j,valid,txctl,{txd,lo},bytes[j]);
                        j=j+1;
                    end
                end
            end
        join
        $display("PASS %0d RGMII symbols, core=%.6fns mac=%.6fns",j,period_c,period_t);
        $finish;
    end
    initial #250000 $fatal(1,"PLL or TX timeout");
endmodule
