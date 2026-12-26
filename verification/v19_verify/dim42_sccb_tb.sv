`timescale 1ns/1ps
// Accelerated SCCB pins, VSYNC and HREF. The sealed phase servo, pair
// boundary, line reader and meter operate together. The tiny two-row
// source emulates valid descriptors, not an image or a silicon measurement.
module dim42_sccb_tb #(parameter integer CANDIDATE=1);
    localparam LEGACY=0, SHORT_TIMEOUT=0, CLK_FREQ=1000000;
    wire boot_fault,ctrl_apply,vts_req,vts_eye;
    wire [15:0] vts_value,vts_app;
    wire [19:0] ctrl_e;
    wire [9:0] ctrl_g;
    integer scenario,corrupt_slot=-1,corruptions=0,offset=18;
    integer rb_n[1:2];
    `include "peer.vh"

    wire rst_n=!rst,cam1_ok=ca,cam2_ok=cb,init_done=done;
    wire ae_locked=locked,flip_hw_ok=flip,vts_ready=ready;
    wire vts_done=v_done,vts_failed=v_failed,vts_locked,vts_fault;
    wire [3:0] init_err_flags=errs;
    wire [31:0] line_left,line_right;
    wire line_valid;
    reg c1_vs_tog=0,c2_vs_tog=0;
    always @(posedge vs[1])if(!rst)c1_vs_tog<=~c1_vs_tog;
    always @(posedge vs[2])if(!rst)c2_vs_tog<=~c2_vs_tog;
    wire cam1_href=phase>=100 && phase<500 && phase%100<8;
    wire cam2_href=phase>=118 && phase<518 && (phase-18)%100<8;
    `include "board_gate.vh"

    wire launch,fire,sof,eol,commit,cancel,active,pause,adjust;
    wire permit,offer,held,pop_l,pop_r;
    wire [31:0] ls,rs,tag,hl,hr,current_id,ok,lost;
    wire [63:0] stamp;
    wire signed [15:0] skew;
    wire signed [31:0] delta;
    wire [9:0] rd;
    wire [7:0] faults;
    reg source_on=0;
    // Synthetic fabric always has credit. Mirror the original pause wiring.
    pair_boundary_v9 wait_slot(clk,rst,stream_ok && !pause,pair_ready && source_on,
        active,1'b1,c1_fcnt,c2_fcnt,pair_id,pair_tL,pair_dline,pair_dt_cyc,
        line_left,line_right,permit,offer,ls,rs,tag,stamp,skew,delta,hl,hr,held);
    reg [31:0] lf=0,rf=0;
    reg [9:0] row=0;
    reg data_v=0;
    wire terminal=row==2;
    wire row_v=data_v && (!terminal || pair_ready);
    line_pair_v9 #(.W(16),.H(2)) rows(
        clk,rst,permit,offer,ls,rs,tag,skew,row_v,row_v,lf,rf,row,row,
        terminal,terminal,1'b0,1'b0,pop_l,pop_r,rd,
        1'b1,1'b1,fire && eol && row==1,1'b0,
        launch,fire,sof,eol,commit,cancel,current_id,ok,lost,active,faults);
    always @(posedge clk)begin
        if(rst || cancel)data_v<=0;
        else if(launch)begin data_v<=1;lf<=ls;rf<=rs;row<=0;end
        else if(pop_l && pop_r)begin
            if(terminal)data_v<=0;
            else row<=row+1'b1;
        end
    end
    reg [7:0] l=80,r=80;
    wire [19:0] next_e;
    wire [9:0] next_g;
    wire [15:0] yl,yr;
    wire [7:0] sl,sr,decision,attempts;
    exposure_meter_v10 #(.X0(0),.X1(16),.Y0(0),.Y1(2)) meter(
        clk,rst,launch,cancel,fire,eol,commit,l,r,le,lg,
        stream_ok && ready && !vts_req && !vreq,
        pause,adjust,next_e,next_g,yl,yr,sl,sr,decision,attempts);
    // Manual injection is limited to exercising rejection and VTS priority.
    assign ctrl_apply=adjust || apply;
    assign ctrl_e=apply ? ne:next_e;
    assign ctrl_g=apply ? ng:next_g;

    integer stage=0,n_req=0,n_accept=0,n_verify=0,n_effect=0;
    integer n_lock=0,n_quiet=0,n_wait=0;
    reg [31:0] last_id=0,request_id=0;
    reg [9:0] goal=0;
    wire [31:0] advance=current_id-request_id;
    task automatic verify_eyes(input integer gain);
        integer b;
        begin
            if(le!==15680 || lg!==gain || !ready || !locked || !flip || !ca || !cb || errs)
                $fatal(1,"incomplete camera confirmation");
            for(b=1;b<=2;b=b+1)begin
                if({live[b][0],live[b][1],live[b][2]}!==24'd15680 ||
                   {live[b][3],live[b][4]}!==gain || live[b][5]!==3 ||
                   {live[b][8],live[b][9]}!==16'd984 || rb_n[b]%8!=0)
                    $fatal(1,"unpaired exposure or timing eye=%0d",b);
            end
        end
    endtask

    // Independent observation of acceptance, paired readback, servo relock
    // and the next *committed* pair. No forcing of controller internals.
    always @(posedge clk)if(!rst)begin
        if((launch || fire || commit) &&
           (stream_ok!==1 || pause!==0 || errs!==0 || !vts_locked ||
            (lg>248 && (lg!=372 || le!=15680))))
            $fatal(1,"unqualified image accepted");
        if(source_on && pair_ready && !stream_ok)n_wait=n_wait+1;
        if(stage==1 || stage==2)begin
            if(launch || fire || commit || adjust)$fatal(1,"transaction leaked");
            if(!vts_locked)n_quiet=n_quiet+1;
        end
        if(commit)begin
            if(!decision[7] || !decision[0] || current_id==last_id)
                $fatal(1,"invalid commit");
            last_id=current_id;
            if(decision[6])begin
                if(stage!=0)$fatal(1,"reentrant request");
                n_req=n_req+1;
                request_id=current_id;
            end
            if(lg==372 && !decision[2])$fatal(1,"boost ceiling missing");
            if(lg==248 && decision[2]!==!(CANDIDATE && decision[4]))
                $fatal(1,"old ceiling flag drift");
        end
        if(adjust)begin
            if(stage || !pause || n_req!=n_accept+1 || next_e!==15680 ||
               (next_g==372 && (!CANDIDATE || lg!=248 || le!=15680)) ||
               (lg==372 && next_g!=248))$fatal(1,"illegal commanded step");
            goal=next_g;stage=1;n_quiet=0;n_lock=0;
        end else if(stage==1)begin
            if(locked!==0 || flip!==0 || ready!==0 || le!==15680 || lg!==goal ||
               attempts!==n_req)$fatal(1,"no controller acceptance");
            n_accept=n_accept+1;stage=2;
        end else if(stage==2 && ready && locked && flip && !errs)begin
            verify_eyes(goal);
            if(vts_locked || !n_quiet || rb_n[1]!=rb_n[2] ||
               rb_n[1]!=8*(1+n_accept+(scenario==4)))
                $fatal(1,"unverified readback");
            n_verify=n_verify+1;stage=3;
        end else if(stage==3)begin
            if(pair_valid)n_lock=n_lock+1;
            if(commit)begin
                verify_eyes(goal);
                if(!advance || advance[31] || n_lock<4 || !n_wait)
                    $fatal(1,"no verified fresh pair after relock");
                n_effect=n_effect+1;stage=0;
                $display("ACTIVE %0d gain=%0d exposure=%0d read=%0d retry=%0d",n_effect,lg,le,rb_n[1],retries);
            end
        end
    end

    task automatic frames(input integer count,input [7:0] left,right);
        integer j,guard;
        begin
            l=left;r=right;source_on=1;
            for(j=0;j<count;j=j+1)begin
                guard=0;
                while(commit!==1'b1 && guard<40000)begin
                    @(negedge clk);guard=guard+1;
                end
                if(commit!==1'b1)
                    $fatal(1,"no commit active=%d faults=%h id=%d ok=%d stage=%d row=%d frame=%d",
                           active,faults,current_id,ok,stage,row,pair_id);
                @(posedge clk);@(negedge clk);@(negedge clk);
            end
        end
    endtask
    task automatic refused(input integer e,input integer g);
        integer old;
        begin
            old=lg;apply=1;ne=e;ng=g;@(negedge clk);apply=0;
            if(!ready || !locked || !flip || le!==15680 || lg!==old || errs)
                $fatal(1,"unexpected controller acceptance e=%0d g=%0d",e,g);
        end
    endtask
    task automatic verified(input integer target,input integer g);
        begin
            wait(n_effect==target);@(negedge clk);
            verify_eyes(g);
            if(n_req!=target || n_accept!=target || n_verify!=target ||
               attempts!=target || stage)$fatal(1,"counts at activation");
        end
    endtask
    task automatic quarantined;
        integer before_n;
        begin
            wait(d.st==d.S_DONE && errs!=0);@(negedge clk);
            before_n=ok;
            repeat(5*601)begin
                @(negedge clk);
                if(stream_ok!==0 || launch || fire || commit || adjust || ok!=before_n)
                    $fatal(1,"fault isolation");
            end
            if(n_accept!=1 || n_req!=1 || attempts!=1 ||
               n_effect!=(scenario==10) || n_verify!=n_effect)
                $fatal(1,"incorrect effect accounting");
        end
    endtask

    initial begin
        if(!$value$plusargs("CASE=%d",scenario))$fatal(1,"missing case");
        rb_n[1]=0;rb_n[2]=0;
        start();
        repeat(5000)@(negedge clk);
        if(stream_ok!==1)$fatal(1,"no stream after boot dt=%d line=%d,%d id=%d lock=%d faults=%h",
                                  pair_dt_cyc,line_left,line_right,pair_id,vts_locked,errs);
        verify_eyes(248);
        if(line_left!=100 || line_right!=100 || pair_dt_cyc!=-18 || rb_n[1]!=8 || rb_n[2]!=8)
            $fatal(1,"bad initial lock");
        if(scenario<=1)begin
            refused(15680,249);refused(15680,255);refused(15680,256);
            refused(15680,371);refused(15680,373);refused(15680,1023);
            refused(15679,372);refused(15681,372);refused(15,248);refused(15680,15);
            if(!CANDIDATE)refused(15680,372);
            // A concurrent servo operation has priority over gain update.
            vreq=1;eye=1;vts=990;apply=1;ne=15680;ng=372;
            @(negedge clk);apply=0;vreq=0;
            wait(v_done);@(negedge clk);
            if(v_failed || !locked || lg!=248 || {live[2][8],live[2][9]}!==16'd990)
                $fatal(1,"VTS priority");
            vts=984;vreq=1;@(negedge clk);vreq=0;
            wait(v_done);@(negedge clk);verify_eyes(248);
            frames(6,12,60);frames(6,60,12);frames(6,90,100);
            if(n_req || attempts)$fatal(1,"one eye or neutral triggered");
            $display("BASE paired=18 uv=248 priority=1");
        end
        frames(5,12,13);
        if(n_req || attempts)$fatal(1,"premature rise");
        if(scenario>=2 && scenario<=7)begin
            bad=1;victim=scenario==2 ? 1:2;
            case(scenario)
                5:corrupt_slot=1;
                6:corrupt_slot=5;
                7:corrupt_slot=6;
                default:corrupt_slot=3;
            endcase
        end
        frames(1,12,13);
        if(scenario==8)reject=1;
        if(scenario==9)freeze=1;
        if(!CANDIDATE)begin
            if(n_req || attempts || lg!=248)$fatal(1,"legacy exceeded ceiling");
            frames(6,180,20);verified(1,186);
            frames(25,12,13);verified(2,248);
            $display("LEGACY ceiling=248 resume=248");
        end else begin
            @(negedge clk);
            if(n_req!=1 || n_accept!=1 || goal!=372 || n_effect || !stage)
                $fatal(1,"no unique boost");
            case(scenario)
                1:begin
                    verified(1,372);
                    refused(15680,279);refused(15680,247);refused(15680,372);refused(15664,248);
                    frames(24,180,20);
                    if(n_req!=1)$fatal(1,"short cooldown");
                    frames(1,180,20);verified(2,248);
                    frames(25,20,180);verified(3,186);
                    frames(25,12,13);verified(4,248);
                    frames(25,12,13);verified(5,372);
                    frames(26,12,13);
                    if(n_req!=5 || n_effect!=5 || lg!=372)$fatal(1,"illegal repeated boost");
                    $display("CANDIDATE ceiling=372 restore=248 no_intermediate=1");
                end
                4:begin
                    verified(1,372);
                    if(retries!==1 || corruptions!=1 || fb!=2 || addr!=16'h350a || errs)
                        $fatal(1,"lost retry isolation");
                    $display("TRANSIENT attempts=1 events=1 launches=%0d",launches[2]);
                end
                8:begin
                    quarantined();
                    if(locked || !errs[1] || ready || cb)$fatal(1,"NACK escaped");
                    $display("NACK eye=2 effects=%0d",n_effect);
                end
                9:begin
                    quarantined();
                    if(locked || !errs[2] || ready || !pending[2])$fatal(1,"missing VSYNC escaped");
                    $display("TIMEOUT eye=2 effects=%0d",n_effect);
                end
                10:begin
                    verified(1,372);
                    wait(phase==540);bad=1;victim=1;corrupt_slot=9;offset=65;
                    wait(vts_req);@(negedge clk);offset=18;
                    wait(v_failed);quarantined();
                    if(!errs[3] || !vts_fault || locked || ready || corruptions!=1)
                        $fatal(1,"timing verification not enforced");
                    $display("VTS eye=1 reg=380f effects=%0d",n_effect);
                end
                default:begin
                    quarantined();
                    if(fb!=victim || !errs[3] || retries!=(scenario==7 ? 0:2) ||
                       corruptions!=(scenario==7 ? 1:3) || slot(addr)!=corrupt_slot ||
                       (scenario==7 ? flip : locked))$fatal(1,"missing readback error");
                    $display("REJECT eye=%0d reg=%04x expected=%02x got=%02x retries=%0d effects=%0d",
                             fb,addr,exp,got,retries,n_effect);
                end
            endcase
        end
        $finish;
    end
    initial begin #2000000;$fatal(1,"timeout phase=%d id=%d ok=%d stage=%d controller=%d",
                                   phase,pair_id,ok,stage,d.st);end
endmodule
