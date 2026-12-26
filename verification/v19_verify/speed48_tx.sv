`timescale 1ns/1ps
// Four real ordinary OSR3 packets, then cancel the partial frame. The dummy
// prefix is only a MAC format witness and contains no live endpoints.
module speed48_tx;
    reg clk=0,tx=0,rst=1,opening=0,abort_frame=0,valid=0,sof=0,eol=0;
    always #125 clk=~clk;
    always #27 tx=~tx;
    reg [55:0] sample=56'h430400789a5678;
    localparam [399:0] HEADER={64'h55555555555555d5,96'd0,32'h08004500,16'd1452,40'd0,8'd17,
                              112'd0,16'd1432,16'd0};
    wire active,complete,failed,tx_en;
    wire [7:0] octet;
    wire [31:0] commits,rejects,overruns;
    osr3_queue_v19 #(.CAL_ID(32'd1),.PREFIX(HEADER),.STEP(22'd1000),.F_B(32'd1200000000),
        .PERIOD(2304),.HIGH(26),.AW(5),.EPOCH(99)) dut(
        clk,rst,opening,1'b0,abort_frame,32'd7,16'd0,valid,sof,eol,sample,512'd0,
        active,complete,failed,commits,rejects,overruns,tx,rst,1'b1,tx_en,octet);
    integer i,ticks=0,previous=0,packets=0,octets=0;
    reg [255:0] header;
    always @(negedge tx)begin
        ticks=ticks+1;
        if(!rst && dut.mac_fault)$fatal(1,"MAC fault");
        if(tx_en)begin
            if(!octets)begin
                if(previous && ticks-previous!=2304)$fatal(1,"packet gap=%0d",ticks-previous);
                previous=ticks;
            end
            if(octets>=50 && octets<82)header={header[247:0],octet};
            octets=octets+1;
        end else if(octets)begin
            if(octets!=1478 || header!=={32'h4f535233,32'd7,packets[15:0],16'd1067,
                  16'd640,16'd480,32'd1,16'd99,16'd0,32'd0,32'h0e060905})
                $fatal(1,"wrong ordinary E99 packet %0d bytes=%0d",packets,octets);
            octets=0;packets=packets+1;
        end
    end

    reg [5:0] slots=0;
    wire drain,grant;
    osr3_pacer_v19 #(.PERIOD(2304),.HIGH(26),.AW(5)) emergency(
        tx,rst,1'b0,slots^(slots>>1),6'd0,grant,drain);
    initial begin
        wait(!rst);@(negedge tx);slots=25;
        @(negedge tx);if(drain)$fatal(1,"drain too early"); slots=26;
        @(negedge tx);if(!drain)$fatal(1,"drain suppressed"); slots=25;
        @(negedge tx);if(!drain)$fatal(1,"missing hysteresis"); slots=24;
        @(negedge tx);if(drain)$fatal(1,"drain retained");
    end
    initial begin
        repeat(8)@(negedge clk);rst=0;repeat(4)@(negedge clk);
        opening=1;@(negedge clk);opening=0;
        for(i=0;i<1152;i=i+1)begin
            valid=1;sof=i==0;eol=i==639;
            @(negedge clk);
            if(failed || !active || complete)$fatal(1,"rejected valid ordinary data");
        end
        valid=0;abort_frame=1;@(negedge clk);abort_frame=0;
        repeat(8000)@(negedge tx);
        if(packets!=4 || octets || rejects!=1 || commits || active || overruns)
            $fatal(1,"terminal after abort or incorrect accounting");
        $display("PASS speed48 tx packets=4 ticks=2304 bytes=1478 E99 abort=1 commits=0");
        $finish;
    end
    initial begin #2000000;$fatal(1,"timeout");end
endmodule
