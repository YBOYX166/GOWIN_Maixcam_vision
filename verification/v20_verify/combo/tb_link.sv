`timescale 1ns/1ps
// Private parameters live only in the generated work directory. Feed a
// dummy payload into the actual board MAC and sample the physical nibbles.
module tb_link;
    `include "link.vh"
    reg tx=0,rst=1,start=0;
    always #4 tx=!tx;
    wire txc,txctl,done,en;
    wire [3:0] txd;
    wire [7:0] octet;
    osh4_mac_v20 #(.SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),
        .SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(16'd52010)) mac(
        .tx(tx),.trst(rst),.start(start),.tail(128'd0),.tag_addr(),.tag_word(32'd0),
        .addr(),.word(40'h123456789a),.busy(),.done(done),.en(en),.data(octet));
    osh4_rgmii_v20 link(.tx(tx),.trst(rst),.en(en),.octet(octet),
        .txc(txc),.txctl(txctl),.txd(txd));
    integer fd,count=0;
    reg [3:0] low;
    reg valid;
    initial begin
        fd=$fopen("link.bin","wb");
        repeat(20)@(negedge tx);rst=0;
        repeat(20)@(negedge tx);start=1;
        @(negedge tx);start=0;
        wait(done);
        repeat(20)@(negedge tx);
        if(count!=1402)$fatal(1,"length");
        $fclose(fd);$finish;
    end
    always begin
        @(posedge txc);#2;valid=txctl;low=txd;
        @(negedge txc);#2;
        if(!rst && valid!==txctl)$fatal(1,"RGMII control");
        if(!rst && valid)begin
            $fwrite(fd,"%c",{txd,low});count=count+1;
        end
    end
    initial #30000 $fatal(1,"timeout");
endmodule
