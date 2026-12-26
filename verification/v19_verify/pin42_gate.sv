// Two deterministic phases straddle the real 5/16-HREF acquisition edge.
// Preserve the independent raw HREF synchronizers. No DLL or SCCB model.
// Only the first servo CHECK is observed, not the following correction.
module pin42_gate_phase #(parameter N=50, K=1185, REF=409, STAGE=408)
    (output reg done);
    localparam SHIFT=34, DELAY=K*270+SHIFT;
    reg clk=0,pc1=0,pc2=0,rst=0;
    reg [9:0] left=0,right=0;
    always #392 clk=!clk;
    always #135 pc1=!pc1;
    initial begin #SHIFT;forever #135 pc2=!pc2;end
    // Transport the complete stream; a delayed continuous assignment would
    // swallow transitions shorter than the camera offset.
    always @(left) right <= #(DELAY) left;
    pin42_reference #(1,2) a(clk,rst,pc1,pc2,left,right,1'b1);
    pin42_candidate #(1,2) b(clk,rst,pc1,pc2,left,right,1'b1);
    wire line0=a.line_valid && a.line_left<=a.line_right+4 && a.line_right<=a.line_left+4;
    wire line1=b.line_valid && b.line_left<=b.line_right+4 && b.line_right<=b.line_left+4;
    wire valid0,valid1,eye0,eye1,locked0,locked1,fault0,fault1;
    wire [15:0] value0,value1,corrections0,corrections1;
    vts_servo_fine_v9 v0(clk,!rst,1'b1,a.pair_valid,line0,
        a.pair_dt_cyc,a.line_left,a.line_right,valid0,eye0,value0,
        1'b0,1'b0,1'b0,locked0,fault0,corrections0);
    vts_servo_fine_v9 v1(clk,!rst,1'b1,b.pair_valid,line1,
        b.pair_dt_cyc,b.line_left,b.line_right,valid1,eye1,value1,
        1'b0,1'b0,1'b0,locked1,fault1,corrections1);
    initial begin
        #17 rst=1;repeat(5) @(negedge clk);rst=0;
    end
    initial begin
        done=0;
        repeat(N) @(negedge pc1);
        left=10'h200;repeat(6) @(negedge pc1);left=0;
        repeat(40) @(negedge pc1);
        repeat(2)begin
            left=10'h1ff;repeat(2) @(negedge pc1);left=0;
            repeat(3790) @(negedge pc1);
        end
        if({a.line_left,a.line_right,b.line_left,b.line_right}!=={4{32'd1306}} ||
           a.pair_id!==1 || b.pair_id!==1 ||
           a.pair_dt_cyc!==-REF || b.pair_dt_cyc!==-STAGE || a.pair_dline!==0 || b.pair_dline!==0)
            $fatal(1,"unexpected timing %0d/%0d dt %0d/%0d",a.line_left,a.line_right,a.pair_dt_cyc,b.pair_dt_cyc);
        if(valid0!==(REF==409) || valid1!==(STAGE==409) ||
           v0.streak!==(REF==408) || v1.streak!==(STAGE==408) ||
           (valid0 && (eye0!==0 || value0!==985)) || (valid1 && (eye1!==0 || value1!==985)) ||
           {locked0,locked1,fault0,fault1,corrections0,corrections1}!==0)
            $fatal(1,"unexpected initial correction");
        $display("PASS GATE HREF=1306/1306 dt=%0d/%0d dline=0/0 streak=%0d/%0d request=%b/%b",
            a.pair_dt_cyc,b.pair_dt_cyc,v0.streak,v1.streak,valid0,valid1);
        done=1;
    end
endmodule

module tb_pin42_gate;
    wire done0,done1;
    pin42_gate_phase #(50,1185,409,408) p0(done0);
    pin42_gate_phase #(51,1186,408,409) p1(done1);
    initial begin wait(done0 && done1); $finish;end
    initial begin #4000000; $fatal(1,"gate timeout");end
endmodule
