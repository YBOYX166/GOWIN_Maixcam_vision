// Small asynchronous transfer. Input is the actual compact encoder output.
// Dummy LIVE lengths/ordinals earn grants through the unchanged OSH4 mux.
`timescale 1ns/1ps
module tb_tx;
    reg clk=0, tx=0, rst=1, trst=1, link=1, abort=0;
    always #9.259 clk=~clk;
    always #4 tx=~tx;
    localparam N=9*1348;
    reg [7:0] buf8[0:N-1];
    integer wr=0, fd, waits=0;
    wire valid=wr<N;
    wire [7:0] value=buf8[wr];
    wire sop=wr%1348==0, eop=wr%1348==1347;
    wire ready, rx_fault, tx_fault, tx_pause, tx_en;
    wire [7:0] octet;
    wire [31:0] packets;
    ohx1_tx_v20 #(.SRC_MAC(48'h020000000001),.DST_MAC(48'h020000000002),
       .SRC_IP(32'hc0000201),.DST_IP(32'hc0000202)) dut(.*);
    reg live_en=0;
    reg [7:0] lv=0;
    wire live_pause, en, fault;
    wire [7:0] data;
    wire [31:0] sent, used, cut;
    wire [7:0] frame_stills;
    osh4_mux_v20 mux(.tx(tx),.trst(trst),
        .live_en(live_en),.still_en(tx_en),.live_octet(lv),.still_octet(octet),
        .live_pause(live_pause),.still_pause(tx_pause),.tx_en(en),.octet(data),
        .fault(fault),.live_packets(sent),.still_packets(used),
        .cut_packets(cut),.frame_stills(frame_stills));
    always @(posedge clk) if(!rst && valid)begin
        if(ready)wr<=wr+1; else waits<=waits+1;
    end
    integer busy=0, j=0, n=0, clocks=0, gap=0, pos=0, count=0, quiet=0;
    initial begin
        fd=$fopen("gmii.bin","wb");
        $readmemh("selected.hex",buf8);
        repeat(6)@(negedge tx); trst=0;
        @(negedge clk); rst=0;
    end
    always @(posedge tx) if(!trst)begin
        clocks=clocks+1;
        if(clocks>200000 || fault || rx_fault || cut!=0 || tx_fault)$fatal(1,"tx fault");
        live_en<=0;
        if(gap>0)gap=gap-1;
        else if(!busy)begin
            if(!live_pause && n<82)busy=1;
        end else begin
            live_en<=1;
            lv<=j==58 ? n>>8 : j==59 ? n : 0;
            if(j==1401)begin
                busy=0; j=0; gap=30; n=n+1;
            end else j=j+1;
        end
        if(en)begin
            if(pos==0 && count>0 && quiet<12)$fatal(1,"short gap");
            quiet=0;
            $fwrite(fd,"%c",data);
            pos=pos+1;
        end else begin
            quiet=quiet+1;
            if(pos!=0)begin
                if(pos!=1402)$fatal(1,"torn packet");
                count=count+1;
                pos=0;
            end
        end
        if(used==9 && packets==9 && sent==82)begin
            if(wr!=N || waits==0 || frame_stills!=9)$fatal(1,"bad accounting");
            $fclose(fd);
            $display("PASS dual clock + mux LIVE=%0d OHX1=%0d pressure=%0d",sent,used,waits);
            $finish;
        end
    end
endmodule
