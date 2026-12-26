// Fill the actual 16-line ring. W=1,H=17 exercises the last line and
// a real Gray-coded read-credit return with no force or state edits.
module pin42_drain(
    input wire clk,rst,take,input wire [31:0] seqno,
    input wire [9:0] row,input wire ending,bad,input wire [7:0] lum
);
    integer first_rows,first_bad,first_good,second_rows,second_good;
    always @(posedge clk)
        if(rst) begin
            first_rows<=0;first_bad<=0;first_good<=0;second_rows<=0;second_good<=0;
        end else if(take) begin
            if (seqno!==1 && seqno!==2) $fatal(1,"%m leaked row %0d",seqno);
            if (ending) begin
                if (bad) begin
                    if (seqno!==1 || first_good!=0 || first_bad!=0) $fatal(1,"%m bad marker");
                    first_bad<=first_bad+1;
                end else begin
                    if (row!==17) $fatal(1,"%m missing rows");
                    if (seqno==1) begin
                        if(first_bad!=0 || first_rows!=17) $fatal(1,"%m false good");
                        first_good<=first_good+1;
                    end else begin
                        if(second_rows!=17) $fatal(1,"%m partial recovery");
                        second_good<=second_good+1;
                    end
                end
            end else begin
                if(bad!==0 || row!==(seqno==1 ? first_rows:second_rows) ||
                   lum!==(row[0] ? 8'hff:8'h00)) $fatal(1,"%m malformed data descriptor");
                if(seqno==1) first_rows<=first_rows+1;else second_rows<=second_rows+1;
            end
        end
endmodule

module tb_pin42_full;
    reg clk=0,pc=0,rst=0,want=0;
    reg [9:0] pins=0;
    always #135 pc=!pc;
    always #392 clk=!clk;
    wire cr;
    reset_v8 rc(pc,rst,cr);
    wire av0,av1,ov0,ov1,vs0,vs1,le0,le1,bad0,bad1;
    wire pop0=want && av0,pop1=want && av1;
    wire [31:0] seq0,seq1;
    wire [9:0] row0,row1,q;
    wire [7:0] y0,y1;
    pin42_front #(.DATA_BITS(8)) sample(pc,cr,pins[9],pins[8],pins[7:0],q[9],q[8],q[7:0]);
    camera_lines_v9 #(.W(1),.H(17)) a(pc,cr,pins[9],pins[8],pins[7:0],vs0,ov0,
        clk,rst,pop0,10'd0,av0,seq0,row0,le0,bad0,y0);
    camera_lines_v9 #(.W(1),.H(17)) b(pc,cr,q[9],q[8],q[7:0],vs1,ov1,
        clk,rst,pop1,10'd0,av1,seq1,row1,le1,bad1,y1);
    pin42_drain s0(clk,rst,pop0,seq0,row0,le0,bad0,y0);
    pin42_drain s1(clk,rst,pop1,seq1,row1,le1,bad1,y1);

    task automatic send(input [9:0] v);
        begin @(negedge pc); pins=v;end
    endtask
    task automatic sync_frame;
        begin repeat(3) send(10'h200); repeat(4) send(0);end
    endtask
    task automatic row(input integer n);
        begin
            repeat(2) send({2'b01,{8{n[0]}}});
            repeat(10) send(0);
        end
    endtask

    integer mode,i;
    reg f0,f1;
    initial begin
        for(mode=0;mode<4;mode=mode+1)begin
            @(negedge clk);rst=1;want=0;pins=0;
            repeat(4) @(negedge clk);rst=0;
            repeat(7) send(0);
            sync_frame();
            for(i=0;i<16;i=i+1)row(i);
            if(a.full!==1 || b.full!==1 || av0!==1 || av1!==1)
                $fatal(1,"16-slot setup");
            if(mode>0)begin
                @(negedge clk);want=1;
                @(posedge clk);want<=0;
                // One earlier read credit reaches stage rs1, then rs2.
                @(posedge pc);
                if(mode>=2) @(posedge pc);
            end
            send(10'h100);
            @(posedge pc); f0=a.full;
            send(10'h100);
            @(posedge pc); f1=b.full;
            repeat(9) send(0);
            if(f0!==(mode<2) || f1!==(mode==0)) $fatal(1,"credit phase %d %b/%b",mode,f0,f1);
            if(mode!=3)begin
                @(negedge clk);want=1;
                repeat(80) @(negedge clk);
            end else if(a.full!==1 || b.full!==1)
                $fatal(1,"terminal not at full boundary");
            sync_frame();
            @(negedge clk);want=1;
            repeat(80) @(negedge clk);
            for(i=0;i<17;i=i+1) row(i);
            sync_frame();
            repeat(40) @(negedge clk);
            if(ov0!==(mode!=2) || ov1!==((mode==0)||(mode==3)) ||
               s0.first_bad!==(mode<2) || s1.first_bad!==(mode==0) ||
               s0.first_good!==(mode==2) || s1.first_good!==((mode==1)||(mode==2)) ||
               s0.first_rows!==(mode<2 ? 16:17) || s1.first_rows!==(mode==0 ? 16:17) ||
               s0.second_good!==1 || s1.second_good!==1 || av0!==0 || av1!==0)
                $fatal(1,"unexpected verdict mode=%0d ov=%b/%b rows=%0d/%0d bad=%0d/%0d good=%0d/%0d",
                    mode,ov0,ov1,s0.first_rows,s1.first_rows,s0.first_bad,s1.first_bad,s0.first_good,s1.first_good);
            $display("PASS FULL mode=%0d first_byte_full=%b/%b overflow=%b/%b rows=%0d/%0d bad=%0d/%0d good=%0d/%0d next_good=%0d/%0d",
                mode,f0,f1,ov0,ov1,s0.first_rows,s1.first_rows,s0.first_bad,s1.first_bad,
                s0.first_good,s1.first_good,s0.second_good,s1.second_good);
        end
        $finish;
    end
    initial begin #3000000; $fatal(1,"FIFO timeout");end
endmodule
