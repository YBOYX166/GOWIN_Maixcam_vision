// One-byte-boundary experiment with a stopped PCLK. A final sampled VSYNC
// still needs one more rising edge to reach the delayed consumer. With no
// edge, only reset may clear it. No surrogate clock or frame is generated.
module tb_pin42_pause;
    reg clk=0,pc=0,rst=0;
    reg [9:0] pins=0;
    always #392 clk=!clk;
    wire cr;
    reset_v8 rc(pc,rst,cr);
    wire av0,av1,ov0,ov1,vs0,vs1,le0,le1,bad0,bad1;
    wire [31:0] seq0,seq1;
    wire [9:0] row0,row1,q;
    wire [7:0] y0,y1;
    pin42_front p(pc,cr,pins[9],pins[8],pins[7:0],q[9],q[8],q[7:0]);
    camera_lines_v9 #(.W(1),.H(1)) a(pc,cr,pins[9],pins[8],pins[7:0],vs0,ov0,
        clk,rst,av0,10'd0,av0,seq0,row0,le0,bad0,y0);
    camera_lines_v9 #(.W(1),.H(1)) b(pc,cr,q[9],q[8],q[7:0],vs1,ov1,
        clk,rst,av1,10'd0,av1,seq1,row1,le1,bad1,y1);
    integer lines0,lines1,end0,end1,mode;
    always @(posedge clk)
        if(rst) begin lines0<=0;lines1<=0;end0<=0;end1<=0;end
        else begin
            if(av0) begin
                if(bad0!==0 || seq0!==1 || row0!=={9'd0,le0}) $fatal(1,"base marker");
                if(le0) end0<=end0+1;
                else begin
                    if(y0!==127) $fatal(1,"base byte parity");
                    lines0<=lines0+1;
                end
            end
            if(av1) begin
                if(bad1!==0 || seq1!==1 || row1!=={9'd0,le1}) $fatal(1,"pin marker");
                if(le1) end1<=end1+1;
                else begin
                    if(y1!==127) $fatal(1,"pin byte parity");
                    lines1<=lines1+1;
                end
            end
        end
    task automatic tick(input [9:0] data);
        begin pins=data;#135 pc=1;#135 pc=0;end
    endtask
    task automatic reopen;
        begin
            @(negedge clk);rst=1;
            repeat(5) @(negedge clk);
            if(cr!==1 || q[9:8]!==0) $fatal(1,"asynchronous clear");
            rst=0;
            // Deliberately store both controls high on the last reset edge.
            repeat(4) tick(10'h3ff);
            if(cr!==0 || q[9:8]!==0 || b.seen!==0) $fatal(1,"invalid first slot");
        end
    endtask
    initial begin
        for(mode=0;mode<2;mode=mode+1) begin
            reopen();
            tick(10'h200); // first legal sample immediately after release
            if(vs0!==1 || vs1!==0) $fatal(1,"first VSYNC delay");
            tick(0);
            if(vs1!==1 || b.poison!==0) $fatal(1,"first VSYNC not accepted");
            tick(10'h107);tick(10'h1e0); // one RGB565 green pixel
            tick(0);
            tick(10'h200);
            repeat(18) @(negedge clk);
            if(lines0!==1 || lines1!==1 || end0!==1 || end1!==0 ||
               vs0!==0 || vs1!==1 || ov0!==0 || ov1!==0)
                $fatal(1,"stopped PCLK lost pending edge");
            if(mode==0)begin
                tick(0);
                repeat(18) @(negedge clk);
                if(end0!==1 || end1!==1 || b.count!==2 || vs1!==0)
                    $fatal(1,"pending end did not complete");
                $display("PASS PAUSE resume pending=1/0 after_edge=1/1");
            end else begin
                reopen();
                repeat(12) tick(10'h1a5);
                repeat(6) tick(0);
                repeat(18) @(negedge clk);
                if(a.count!==0 || b.count!==0 || a.seen!==0 || b.seen!==0 ||
                   lines0!==0 || lines1!==0 || end0!==0 || end1!==0)
                    $fatal(1,"stale terminal after asynchronous reset");
                $display("PASS PAUSE reset pending=1/0 after_reset=0/0");
            end
        end
        $finish;
    end
    initial begin #500000; $fatal(1,"pause timeout");end
endmodule
