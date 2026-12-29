`timescale 1ns/1ns
// SCCB is outside this test. Keep both sensors initialized and acknowledge
// VTS requests. The actual clocks, format checks, phase servo, two pairing
// machines, DVP stores and ingress retirement logic run from the source RTL.
module hd_init_v20 #(
    parameter MODE=0, FRAME_SYNC=1, CLK_FREQ=0, POR_CYCLES=0, RST_CYCLES=0, AE_CYCLES=0
)(
    input wire clk, rst, vsync1, vsync2, vts_valid, vts_eye,
    input wire [15:0] vts_value,
    inout wire [2:0] i2c_scl,i2c_sda,
    output wire cam1_ok,cam2_ok,ae_locked,init_done,flip_verified,startup_fault,
    output wire vts_ready,vts_failed,output reg vts_done,
    output wire [15:0] first_bad_addr,output wire [3:0] err_flags
);
    assign {cam1_ok,cam2_ok,ae_locked,init_done,flip_verified}={5{!rst}};
    assign {startup_fault,vts_failed,first_bad_addr,err_flags}=0;
    assign vts_ready=!rst;
    always @(posedge clk)vts_done<=!rst && vts_valid;
endmodule

module tb_phase_path #(parameter integer FAST=0);
    localparam integer HT=3024, SKIP=750-5;
    // Exact 94.4 : 54 : 27 frequency ratios. The B edge has an independent
    // phase. 745 omitted rows affect elapsed time but not the two measured
    // intervals before each VSYNC. Round the jump to the nearest 27 MHz tick.
    localparam integer JUMP=(SKIP*HT*270+472)/944;
    reg pa=0,pb=0,clk=0,core=0,rst=1,va=0,vb=0,ha=0,hb=0;
    always #135 pa=!pa;
    initial begin #11; forever #135 pb=!pb;end
    always #472 clk=!clk;
    always #236 core=!core;

    wire init_ok,phase_ok;
    wire [31:0] status;
    tri [2:1] scl,sda;
    hd_sensor_v20 #(.MODE(2),.POR_TICKS(4),.RECOVER_SHORT(FAST)) sensor(
        .clk(clk),.rst(rst),.pclk_a(pa),.pclk_b(pb),
        .vs_a(va),.vs_b(vb),.href_a(ha),.href_b(hb),
        .i2c_scl(scl),.i2c_sda(sda),.init_ok(init_ok),.phase_ok(phase_ok),.status(status));

    // These three core flops reproduce osh4_pipeline_v20 with a sealed
    // grid, healthy link and an open streaming session.
    reg [2:0] gate;
    always @(posedge core)
        if(rst)gate<=0;else gate<={gate[1:0],phase_ok};
    wire valid,sof,eol,finish,cancel;
    wire [1:0] overflow;
    wire [31:0] fid,issued,broken,refused;
    wire [7:0] left,right;
    reg [7:0] d1=0,d2=0;
    hd_ingress_v20 #(.FMT(1),.AW(3)) eyes(
        .clk(core),.rst(rst),.enable(gate[2]),.session_id(32'd1),
        .pclk_a(pa),.vs_a(va),.href_a(ha),.a(d1),
        .pclk_b(pb),.vs_b(vb),.href_b(hb),.b(d2),
        .s_ready(1'b1),.core_abort(1'b0),.s_valid(valid),.s_sof(sof),.s_eol(eol),
        .s_end(finish),.s_cancel(cancel),.s_frame_id(fid),.s_raw_l(left),.s_raw_r(right),
        .overflow(overflow),.issued(issued),.broken(broken),.refused(refused));

    integer id=0,row_count=0,col_count=0,mid_a=2560;
    reg [127:0] started=0,committed=0,canceled=0,malformed=0;
    function [7:0] luma(input [7:0] value);
        integer v;
        begin
            v={value[7:3],value[7:5]}+2*{value[2:0],value[7:5],value[2:1]}+
              {value[4:0],value[4:2]};
            luma=v>>2;
        end
    endfunction
    always @(posedge core)begin
        if(rst)begin
            started=0;committed=0;canceled=0;malformed=0;row_count=0;col_count=0;
        end else begin
            if(|overflow || sensor.servo_fault)$fatal(1,"unexpected overflow or servo fault");
            if(sof)begin
                if(started[fid] || !gate[2] || fid!=id)$fatal(1,"wrong SOF %0d vs %0d",fid,id);
                started[fid]=1;row_count=0;col_count=0;
            end
            if(valid)begin
                if(!started[fid] || canceled[fid] || committed[fid] ||
                   left!==luma(fid[7:0]) || right!==luma(~fid[7:0]))
                    $fatal(1,"foreign or late pixel on frame %0d",fid);
                if(eol!==(col_count==1279))$fatal(1,"line length");
                if(eol)begin col_count=0;row_count=row_count+1;end
                else col_count=col_count+1;
            end
            if(cancel)begin
                if(!started[fid] || committed[fid] || canceled[fid])$fatal(1,"bad cancel");
                canceled[fid]=1;
            end
            if(finish)begin
                if(!started[fid] || canceled[fid] || committed[fid] || malformed[fid] ||
                    row_count!=3 || col_count!=0)$fatal(1,"invalid terminal %0d",fid);
                committed[fid]=1;
            end
        end
    end

    task automatic clocks(input integer n);
        repeat(n)@(negedge pa);
    endtask
    task automatic reset_path;
        begin
            rst=1;ha=0;hb=0;va=0;vb=0;id=0;
            clocks(48);rst=0;clocks(80);
            if(phase_ok || started || committed || issued)$fatal(1,"stale after reset");
        end
    endtask
    task automatic row(input integer width_a,input integer width_b,input integer middle);
        integer k;
        begin
            clocks(128);
            ha=1;hb=1;
            for(k=0;k<2562;k=k+1)begin
                if(k==width_a)ha=0;
                if(k==width_b)hb=0;
                // Once the first true line has retired, omit rows 1..717.
                // Do not drive the pixel, poison, terminal or lock state.
                if(middle && k==2300 && started[id])begin
                    if(eyes.y!==1 || eyes.x!==0)$fatal(1,"unsafe skip %0d",id);
                    eyes.y=718;
                end
                @(negedge pa);
            end
            ha=0;hb=0;
            clocks(HT-128-2562);
        end
    endtask
    task automatic frame(input integer wa,input integer wb,input integer extra,input integer skew);
        begin
            id=id+1;
            if(id>=128)$fatal(1,"test bound");
            malformed[id]=(wa!=2560 || wb!=2560 || mid_a!=2560);
            if(id>1)begin
                sensor.stamps.mono_time=sensor.stamps.mono_time+JUMP+extra;
                eyes.stamp.mono_time=eyes.stamp.mono_time+2*(JUMP+extra);
            end
            d1=id;d2=~id;
            va=1;
            if(skew)clocks(skew);
            vb=1;clocks(64);va=0;vb=0;
            clocks(HT-64-skew);
            row(2560,2560,0);
            if(sensor.monitor_a.rows!==1 || sensor.monitor_b.rows!==1 ||
               eyes.first.y!==1 || eyes.second.y!==1)$fatal(1,"first row not complete");
            sensor.monitor_a.rows=718;sensor.monitor_b.rows=718;
            eyes.first.y=718;eyes.second.y=718;
            row(mid_a,2560,1);
            mid_a=2560;
            row(wa,wb,0);
            clocks(HT);
            if($test$plusargs("verbose"))
                $display("id=%0d fmt=%0d phase=%0d admit=%0d cancel=%0d previous_end=%0d streak=%0d",
                         id,sensor.a2,phase_ok,started[id],canceled[id],committed[id-1],
                         sensor.control.streak);
            if(started[id] && malformed[id] && !canceled[id])
                $fatal(1,"malformed exposure not canceled %0d",id);
        end
    endtask
    task automatic good(input integer n);
        repeat(n)frame(2560,2560,0,0);
    endtask
    task automatic check_isolated(input integer bad_id);
        integer i;
        begin
            if(!canceled[bad_id] || committed[bad_id])$fatal(1,"damaged exposure escaped");
            for(i=bad_id+1;i<=bad_id+5;i=i+1)
                if(started[i]!==FAST[0] || committed[i]!==FAST[0])
                    $fatal(1,"unexpected recovery %0d",i);
            if(!committed[bad_id+6])$fatal(1,"no recovery %0d",bad_id);
            $display("ISOLATED fast=%0d bad=%0d next_end_id=%0d collateral=%0d",
                     FAST,bad_id,bad_id+(FAST ? 1 : 6),FAST ? 0 : 5);
        end
    endtask
    task automatic require_unlock;
        begin
            if(phase_ok!==0 || started[id] || gate[2]!==0)
                $fatal(1,"lost lock still enabled %0d",id);
        end
    endtask
    task automatic recover(input integer n);
        begin
            good(n);
            if(!committed[id-1] || !phase_ok)$fatal(1,"did not relock %0d",id);
        end
    endtask
    initial begin
        reset_path();
        good(10);
        if(started[5:1] || !committed[6] || !committed[9])$fatal(1,"failed warm-up");
        frame(2560,2558,0,0);
        good(7);
        check_isolated(11);
        // Single odd byte loss in the other eye, with a trailing good row.
        mid_a=2559;frame(2560,2560,0,0);
        good(7);
        check_isolated(19);

        // A sustained fault cannot consume another grace interval.
        frame(2560,2558,0,0);
        frame(2560,2558,0,0);
        good(1);require_unlock();
        recover(9);
        // Separated errors in alternating eyes still require four clean pairs.
        frame(2560,2559,0,0);good(1);
        frame(2559,2560,0,0);good(1);require_unlock();
        frame(2560,2559,0,0);good(1);require_unlock();
        recover(9);

        // These events coincide with an otherwise eligible one-row exception.
        frame(2560,2558,0,0);frame(2560,2560,5000,0);
        require_unlock();
        if(sensor.period_ok!==0)$fatal(1,"period jump hidden");
        recover(10);
        frame(2559,2560,0,0);frame(2560,2560,0,2400);
        require_unlock();
        if(sensor.period_ok!==1 || $signed(sensor.dt)>-649)
            $fatal(1,"expected large skew without period loss");
        recover(12);

        // Never extend the exception to two eyes, a long row, or a larger loss.
        frame(2559,2558,0,0);good(1);require_unlock();recover(9);
        frame(2560,2561,0,0);good(1);require_unlock();recover(9);
        frame(2557,2560,0,0);good(1);require_unlock();recover(9);
        frame(2558,2560,0,0);good(1);
        if(phase_ok!==FAST[0])$fatal(1,"reset fixture did not cover held lock");
        reset_path();
        good(2);frame(2560,2558,0,0);good(1);require_unlock();
        recover(10);
        mid_a=2559;frame(2558,2560,0,0);good(1);require_unlock();
        recover(9);
        // With valid format the same skew must drive the real correction FSM.
        frame(2560,2560,0,2400);
        require_unlock();
        if(sensor.adjustments!==1)$fatal(1,"missing VTS correction %0d",sensor.adjustments);
        recover(10);
        $display("PASS fast=%0d repeated alternating period skew dual long severe reset startup double",FAST);
        $finish;
    end
    initial begin repeat(2700000)@(posedge pa);$fatal(1,"runaway");end
endmodule
