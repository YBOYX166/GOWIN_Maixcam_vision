`timescale 1ns/1ps
// Event-level timestamps in 27 MHz ticks. No products of slow simulation time
// and sensor time: actual age and both 64-bit sensor stamps are explicit.
module speed48_rate;
    reg clk=0,rst=1,enabled=1,line_valid=1,pair_valid=0;
    reg [31:0] left=1142,right=1143;
    reg [63:0] stamp_l=64'hfffffffffff90000,stamp_r=64'hfffffffffff90001,now_tick=0;
    wire line_ok,qualified;
    always #1 clk=~clk;
    speed48_monitor mon(clk,rst,enabled,line_valid,pair_valid,left,right,stamp_l,stamp_r,
                        now_tick,line_ok,qualified);
    // Place the actual board inhibition expression here for all three builds.
    /*speed48_inhibit*/
    reg request=0,available=0;
    wire offer,permit,held;
    pair_boundary_v9 #(.LIMIT(14000)) ticket(
        .clk(clk),.rst(rst),.allow(qualified),.request(request),.active(1'b0),.available(available),
        .left_seq(32'd1),.right_seq(32'd1),.pair_id(32'd1),.stamp(stamp_l),.phase(16'd0),
        .dt(32'd0),.line_l(left),.line_r(right),.offer(offer),.permit(permit),.held(held));
    task automatic push(input integer a,input integer b,input integer expected);
        begin
            @(negedge clk);stamp_l=stamp_l+a;stamp_r=stamp_r+b;
            now_tick=stamp_l+128;pair_valid=1;@(negedge clk);pair_valid=0;
            @(negedge clk);
            if(qualified!==expected[0])$fatal(1,"bad cadence %d/%d need %d",a,b,expected);
        end
    endtask
    task automatic reacquire;
        begin
            repeat(3)push(562198,562198,0);
            push(562198,562198,1);
        end
    endtask
    initial begin
        repeat(3)@(negedge clk);
`ifdef EXPECT_ENABLED
        if(speed48_model!==1)$fatal(1,"digital switch");
`else
        if(speed48_model!==0)$fatal(1,"unexpected enable");
`endif
        rst=0;push(562198,562198,0);reacquire();
        push(560516,560516,1);push(563890,563890,1);
        push(560515,560515,0);reacquire();
        push(563891,563891,0);reacquire();
        push(562198,562000,1); // applied skew is independently servo-gated
        push(562198,642512,0);push(642512,562198,0);reacquire();
        repeat(5)push(642512,642512,0);
        reacquire();
        left=1147;right=1143;@(negedge clk);if(!qualified)$fatal(1,"edge");
        left=1148;@(negedge clk);if(qualified || line_ok)$fatal(1,"high line");
        left=1138;right=1139;@(negedge clk);if(line_ok)$fatal(1,"low line");
        left=1139;right=1144;@(negedge clk);if(line_ok)$fatal(1,"cross-eye mismatch");
        left=1306;right=1306;@(negedge clk);if(line_ok)$fatal(1,"42Hz impostor");
        left=1143;right=1143;push(562198,562198,0);reacquire();
        enabled=0;@(negedge clk);if(qualified || permit)$fatal(1,"withdraw");
        enabled=1;push(562198,562198,0);reacquire();
        request=1;@(negedge clk);request=0;
        repeat(13998)@(negedge clk);
        if(!held || !permit || offer)$fatal(1,"premature expiry");
        @(negedge clk);if(!held || permit || !offer)$fatal(1,"expiry missed");
        @(negedge clk);if(held)$fatal(1,"expired ticket still held");
        now_tick=stamp_l+565038;
        @(negedge clk);if(qualified || permit)$fatal(1,"stale");
        $display("PASS speed48 rate, skew window, u64 wrap, ticket, timeout");
        $finish;
    end
    initial begin #50000;$fatal(1,"timeout");end
endmodule
