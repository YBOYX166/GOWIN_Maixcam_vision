`timescale 1ns/1ps
// Exercise the exact row owner with the peer absent, stale, or malformed.
module tb_dvp_causes;
    reg clk=0,rst=1,allow=1,offer=0,lv=0,rv=0,le=0,re=0,core_error=0;
    reg [31:0] lf=2,rf=3,id=0;
    reg [9:0] ly=0,ry=0;
    always #5 clk=~clk;
    wire [31:0] current,accepted,lost;
    wire [7:0] sticky;
    wire lp,rp,launch,fire,sof,eol,commit,cancel,active;
    wire [9:0] rd;
    wire [19:0] pos;
    wire [15:0] cause;
    dvp_tagged_pair_v20 #(.W(16),.H(4),.TIMEOUT(8)) rows(
        clk,rst,allow,offer,32'd2,32'd3,id,16'sd0,lv,rv,lf,rf,ly,ry,le,re,
        1'b0,1'b0,lp,rp,rd,1'b1,1'b1,1'b0,core_error,launch,fire,sof,eol,commit,cancel,
        current,accepted,lost,active,sticky,pos,cause);
    wire event_v;
    wire [175:0] packet;
    dvp_abort_v20 diag(clk,rst,cancel,current,32'hfeed1234,32'hfeed4567,pos,cause,
        16'h0000,event_v,packet,,,);
    task automatic check(input [15:0] expected);
        begin
            #1;
            if(!cancel || fire || commit || cause!==expected)
                $fatal(1,"id=%0d cancel=%b cause=%h expected=%h",id,cancel,cause,expected);
            @(negedge clk);
            if(!event_v || packet[147:132]!==expected || packet[47:16]!==id ||
                packet[79:48] !== (expected[5] ? 32'hfeed1234 : 32'd0) ||
                packet[111:80] !== (expected[6] ? 32'hfeed4567 : 32'd0))
                $fatal(1,"snapshot %h",packet);
            offer=0;lv=0;rv=0;le=0;re=0;allow=1;core_error=0;lf=2;rf=3;ly=0;ry=0;
        end
    endtask
    integer i;
    initial begin
        repeat(4) @(negedge clk);rst=0;
        for(i=1;i<=8;i=i+1) begin
            @(negedge clk);id=i;offer=1;
            @(negedge clk);offer=0;
            case(i)
                1: begin allow=0;check(16'h0001);end
                2: begin offer=1;check(16'h0004);end
                3: begin lv=1;repeat(8) @(negedge clk);check(16'h0028);end
                4: begin core_error=1;check(16'h0010);end
                5: begin lv=1;rv=1;lf=4;check(16'h0862);end
                6: begin lv=1;rv=1;ry=1;check(16'h0062);end
                7: begin lv=1;rv=1;re=1;check(16'h0162);end
                8: begin
                    lv=1;rv=1;lf=1;#1;
                    if(!lp || rp || cancel || fire) $fatal(1,"stale row not skipped");
                    @(negedge clk);lf=2;rf=4;check(16'h1062);
                end
            endcase
        end
        if(lost!=9 || accepted!=0 || sticky!=8'h7c) $fatal(1,"wrong loss accounting");
        $display("PASS 8 cancellation causes, stale descriptor and empty-eye masking");
        $finish;
    end
endmodule
