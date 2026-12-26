`timescale 1ns/1ps
// The source fixture is assembled in memory from the V10 two-bus SCCB
// test and the Guard42 clock peer. No internal DUT signal is forced.
module dim_gain_tb #(parameter integer EXTENDED=0);
    localparam LEGACY=0,SHORT_TIMEOUT=0;
    wire boot_fault,issue_gain;
    wire [19:0] cmd_e;
    wire [9:0] cmd_g;
    `include "peer.vh"

    reg launch=0,fire=0,eol=0,commit=0,phase_gate=1,observed=0;
    reg [31:0] id=32'hfffffff3,observed_id;
    reg [7:0] l,r;
    wire pause,meter_offer;
    wire [19:0] next_e;
    wire [9:0] next_g;
    wire proposed_bad=next_g!=372 || next_e!=15680;
    wire [15:0] y_l,y_r;
    wire [7:0] sat_l,sat_r,decision,attempts;
    wire allowed=locked && ready && flip && !vreq && !errs && phase_gate;
    // Original streak and cooldown, reduced area for the protocol test.
    exposure_meter_v10 #(.X0(0),.X1(16),.Y0(0),.Y1(2)) meter(
        clk,rst,launch,1'b0,fire,eol,commit,l,r,le,lg,allowed,
        pause,meter_offer,next_e,next_g,y_l,y_r,sat_l,sat_r,decision,attempts);
    assign cmd_e=apply ? ne : next_e;
    assign cmd_g=apply ? ng : next_g;
    wire in_flight,accepted,rb,effective,refused,ignored,fault;
    wire [3:0] reason;
    wire [31:0] requests,accepts,verified,applied;
    dim_gain_v19 #(.CEILING(372),.TIMEOUT(200000)) guard(
        clk,rst,apply || meter_offer,allowed,cmd_e,cmd_g,id,
        vreq,ready,locked,flip,ca && cb,errs,phase_gate && locked,v_failed,
        le,lg,observed,observed_id,issue_gain,in_flight,
        accepted,rb,effective,refused,ignored,fault,reason,requests,accepts,verified,applied);

    task frames(input integer n,input [7:0] left,right);
        integer t,k;
        begin
            l=left;r=right;
            for(t=0;t<n;t=t+1)begin
                id=id+1'b1;launch=1;@(negedge clk);launch=0;
                for(k=0;k<32;k=k+1)begin
                    fire=1;eol=(k%16)==15;@(negedge clk);
                end
                fire=0;eol=0;commit=1;@(negedge clk);commit=0;
                @(negedge clk);
            end
        end
    endtask
    task observe(input [31:0] tag);
        begin
            observed_id=tag;observed=1;@(negedge clk);observed=0;
        end
    endtask
    task confirm(input integer count,input [9:0] value);
        integer b;
        begin
            @(negedge clk);
            if(!accepted || accepts!=count || ready || locked || !in_flight || lg!=value)
                $fatal(1,"missing acceptance or early lock");
            phase_gate=0;
            wait(rb || fault);@(negedge clk);
            if(fault || !ready || verified!=count || applied!=count-1 || !in_flight)
                $fatal(1,"readback or early effectiveness");
            for(b=1;b<=2;b=b+1)begin
                if({live[b][3],live[b][4]}!=={6'd0,value} || live[b][5]!==3 ||
                   {live[b][0],live[b][1],live[b][2]}!==24'd15680 || launches[b]!=count+1)
                    $fatal(1,"unequal eyes or changed exposure");
            end
            observe(id+1'b1);
            if(effective || applied!=count-1)$fatal(1,"phase not relocked");
            phase_gate=1;observe(id);
            if(effective || applied!=count-1)$fatal(1,"stale frame counted");
            id=id+1'b1;observe(id);
            if(!effective || in_flight || applied!=count)$fatal(1,"effective count");
            observe(id);
            if(effective || applied!=count)$fatal(1,"duplicate counted");
            $display("PAIR %0d %0d %0d %0d",count,lg,le,id);
        end
    endtask
    initial begin
        start();
        frames(6,8,83);
        if(requests || attempts)$fatal(1,"only one eye dark");
        frames(5,12,13);
        if(requests || attempts)$fatal(1,"early dark trigger");
        frames(1,12,13);
        if(requests!=1 || attempts!=1 || proposed_bad || id!==32'hffffffff)
            $fatal(1,"six frame rise");
        if(!EXTENDED)begin
            @(negedge clk);
            if(!refused || reason!=3 || in_flight || fault || accepts || verified || applied ||
               lg!=248 || le!=15680 || launches[1]!=1 || launches[2]!=1)
                $fatal(1,"legacy false acceptance");
            $display("LEGACY %0d %0d %0d %0d %0d",attempts,accepts,verified,applied,lg);
        end else begin
            confirm(1,372);
            frames(25,180,30);
            if(requests!=1 || attempts!=1)$fatal(1,"cooldown or bright streak");
            frames(1,180,30);confirm(2,279);
            frames(26,30,180);confirm(3,209);
            // Force only eye 2's high-byte readback wrong in the peer.
            bad=1;victim=2;apply=1;ne=15680;ng=313;@(negedge clk);apply=0;
            wait(fault);wait(d.st==d.S_DONE);@(negedge clk);
            if(reason!=5 || fb!=2 || addr!=16'h350a || exp!=1 || got!=0 ||
               retries!=2 || ready || locked || !errs[3] || requests!=4 ||
               accepts!=4 || verified!=3 || applied!=3)$fatal(1,"high byte not quarantined");
            $display("MISMATCH %0d %04x %0d %0d %0d %0d",fb,addr,retries,accepts,verified,applied);
        end
        $finish;
    end
    initial begin #4000000;$fatal(1,"SCCB test timeout");end
endmodule
