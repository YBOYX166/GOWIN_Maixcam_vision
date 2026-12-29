`timescale 1ns/1ps
// One shared stimulus and two unrelated PCLKs. The golden receivers use the
// real legacy parser on an independently delayed pin vector (0 or 2 edges).
module checked_eye #(
    parameter integer W=640,H=6,REG_IN=1,AW=4,EYE=0
)(
    input wire clk,rst,pc,input wire [9:0] pins,
    input wire pop,pop0,input wire [9:0] rd,rd0,
    output wire av,av0,output wire [31:0] fid,fid0,
    output wire [9:0] row,row0,output wire last,last0,bad,bad0,
    output wire [7:0] light,output wire [31:0] detail,
    output wire toggle
);
    reg [19:0] hist;
    always @(posedge pc) hist<={hist[9:0],pins};
    wire [9:0] golden=REG_IN ? hist[19:10] : pins;
    wire ov,ov0,toggle0;
    wire [7:0] light0;
    camera_lines_v9 #(.W(W),.H(H),.AW(AW)) baseline(
        pc,rst,golden[9],golden[8],golden[7:0],toggle0,ov0,
        clk,rst,pop0,rd0,av0,fid0,row0,last0,bad0,light0);
    dvp_camera_v20 #(.W(W),.H(H),.AW(AW),.REGISTERED(REG_IN)) guarded(
        pc,rst,pins[9],pins[8],pins[7:0],toggle,ov,
        clk,rst,pop,rd,av,fid,row,last,bad,light,detail);
    always @(posedge pc) if(!rst) begin
        if(guarded.sampled!==golden) $fatal(1,"unaligned pins eye=%0d",EYE);
        if({toggle,ov,guarded.lines.push,guarded.lines.wp} !==
           {toggle0,ov0,baseline.push,baseline.wp}) $fatal(1,"PCLK event eye=%0d",EYE);
    end
    reg holding=0;
    reg [75:0] saved;
    always @(posedge clk) begin
        if(rst) holding<=0;
        else begin
            if(av!==av0 || ov!==0) $fatal(1,"availability/overflow eye=%0d",EYE);
            if(av && {fid,row,last,bad,light}!=={fid0,row0,last0,bad0,light0})
                $fatal(1,"descriptor/luma eye=%0d",EYE);
            if(holding && (!av || saved!=={detail,fid,row,last,bad}))
                $fatal(1,"slot changed before pop eye=%0d",EYE);
            if(av && !bad && (detail[31:24]!==0 || detail[21:12]!==row ||
                detail[11:0]!==(last ? 0 : 2*W))) $fatal(1,"good tag eye=%0d",EYE);
            holding<=av && !pop;
            saved<={detail,fid,row,last,bad};
        end
    end
endmodule

module tb_dvp_guard #(
    parameter integer W=640,H=6,REG_IN=1,GOOD_ONLY=0,PHASE=2,FAST=0
);
    localparam N=GOOD_ONLY ? 1 : 20;
    reg clk=0,pa=0,pb=0,rst=1;
    always #5 clk=~clk;
    initial begin #1;forever #(FAST ? 3.42 : 6.0) pa=~pa;end
    initial begin #(PHASE);forever #(FAST ? 3.47 : 7.0) pb=~pb;end
    reg [9:0] pins_a=0,pins_b=0;
    wire lv,rv,lv0,rv0,le,re,lb,rb,le0,re0,lb0,rb0,lp,rp,lp0,rp0,ta,tb;
    wire [9:0] rd,rd0,ly,ry,ly0,ry0;
    wire [31:0] lf,rf,lf0,rf0,la,ra;
    wire [7:0] a,b;
    checked_eye #(.W(W),.H(H),.REG_IN(REG_IN),.EYE(0)) eye_a(
        clk,rst,pa,pins_a,lp,lp0,rd,rd0,lv,lv0,lf,lf0,ly,ly0,le,le0,lb,lb0,a,la,ta);
    checked_eye #(.W(W),.H(H),.REG_IN(REG_IN),.EYE(1)) eye_b(
        clk,rst,pb,pins_b,rp,rp0,rd,rd0,rv,rv0,rf,rf0,ry,ry0,re,re0,rb,rb0,b,ra,tb);

    reg request=0;
    reg [31:0] requested_id=0;
    wire permit,offer,held,active,active0;
    wire [31:0] tl,tr,id;
    wire signed [15:0] phase;
    pair_boundary_v9 boundary(.clk(clk),.rst(rst),.allow(1'b1),.request(request),
        .active(active),.available(1'b1),.left_seq(requested_id),.right_seq(requested_id),
        .pair_id(requested_id),.stamp(64'd0),.phase(16'sd0),.dt(32'd0),
        .line_l(32'd1306),.line_r(32'd1306),.permit(permit),.offer(offer),
        .a(tl),.b(tr),.f(id),.ts(),.skew(phase),.delta(),.l(),.r(),.held(held));
    wire launch,fire,sof,eol,commit,cancel,launch0,fire0,sof0,eol0,commit0,cancel0;
    wire [31:0] fid,accepted,lost,fid0,accepted0,lost0;
    wire [7:0] fault,fault0;
    wire [19:0] position;
    wire [15:0] cause;
    integer cycles=0,pixels=0,total=0,good=0,aborts=0,events=0,held_ticks=0;
    wire ready=(cycles%11!=4 && cycles%11!=7);
    wire core_done=fire && pixels==W*H-1;
    wire core_error=active && fid==19 && pixels==2*W+5;
    line_pair_v9 #(.W(W),.H(H)) baseline(
        clk,rst,permit,offer,tl,tr,id,phase,lv0,rv0,lf0,rf0,ly0,ry0,le0,re0,lb0,rb0,
        lp0,rp0,rd0,1'b1,ready,core_done,core_error,launch0,fire0,sof0,eol0,commit0,cancel0,
        fid0,accepted0,lost0,active0,fault0);
    dvp_tagged_pair_v20 #(.W(W),.H(H)) subject(
        clk,rst,permit,offer,tl,tr,id,phase,lv,rv,lf,rf,ly,ry,le,re,lb,rb,
        lp,rp,rd,1'b1,ready,core_done,core_error,launch,fire,sof,eol,commit,cancel,
        fid,accepted,lost,active,fault,position,cause);
    wire event_v,first_v;
    wire [175:0] packet,first_packet;
    wire [31:0] recorded;
    dvp_abort_v20 tap(clk,rst,cancel,fid,la,ra,position,cause,
        core_error ? 16'h0400 : 16'h0000,event_v,packet,first_v,first_packet,recorded);

    function automatic [15:0] word_at(input integer f,y,x,eye);
        word_at=((f*6551+y*23891+x*4051+eye*4277) ^ (x<<4) ^ (y<<9));
    endfunction
    function automatic [7:0] y8(input integer f,y,x,eye);
        reg [15:0] p;
        integer r,g,bv;
        begin
            p=word_at(f,y,x,eye);
            r={p[15:11],p[15:13]};
            g={p[10:5],p[10:9]};
            bv={p[4:0],p[4:2]};
            y8=(r+2*g+bv)>>2;
        end
    endfunction
    function automatic integer prefix(input integer f);
        case(f)
            2: prefix=2*W;
            4: prefix=3*W;
            5: prefix=W;
            7: prefix=2*W;
            9,11,13: prefix=(H-1)*W;
            15: prefix=H*W;
            17: prefix=0;
            19: prefix=2*W+5;
            default: prefix=-1;
        endcase
    endfunction
    task automatic check_eye(input [31:0] tag,input [7:0] reason,
                             input integer row,bytes);
        if(tag[31:24]!==reason || tag[21:12]!==row || tag[11:0]!==bytes)
            $fatal(1,"wrong first error id=%0d tag=%h expected=%h row=%0d bytes=%0d",
                packet[47:16],tag,reason,row,bytes);
    endtask
    task automatic inspect(input [175:0] data);
        integer n;
        reg [31:0] l,r;
        reg [15:0] flags;
        begin
            n=data[47:16];l=data[79:48];r=data[111:80];flags=data[147:132];
            if(data[175:164]!==12'hc21 || data[15:0]!==16'h4da5 ||
                data[131:122]!==prefix(n)/W || data[121:112]!==prefix(n)%W)
                $fatal(1,"bad abort framing or position %h",data);
            if(n==19) begin
                if(flags[4:0]!==5'h10 || data[163:148]!==16'h0400)
                    $fatal(1,"did not distinguish core error");
            end else if(flags[6:0]!==7'h62 || flags[12:11]!==0)
                $fatal(1,"cause=%h id=%0d",flags,n);
            case(n)
                2: check_eye(l,8'h30,2,2*W-1);
                4: check_eye(r,8'h50,3,2*W+1);
                5: check_eye(l,8'h20,1,2*W-18);
                7: check_eye(r,8'h30,2,7);
                9: check_eye(r,8'h30,H-1,2*W-1);
                11: check_eye(l,8'h50,H-1,2*W+1);
                13: begin check_eye(l,8'h04,H-1,0);check_eye(r,8'h04,H-1,0);end
                15: check_eye(l,8'h08,H,1);
                17: begin check_eye(l,8'h20,0,2*W-2);check_eye(r,8'h30,0,2*W-1);end
                19: begin end
                default: $fatal(1,"unexpected cancellation %0d",n);
            endcase
            if(n!=19 && {flags[10:9]}!=={(|r[31:24]),(|l[31:24])})
                $fatal(1,"wrong DVP eye bits id=%0d",n);
        end
    endtask
    reg prev_cancel=0;
    reg [31:0] prev_id;
    reg [175:0] initial_error;
    integer started=0;
    always @(posedge clk) if(!rst) begin
        cycles<=cycles+1;
        if(held) held_ticks<=held_ticks+1;
        if({lp,rp,rd,launch,fire,sof,eol,commit,cancel,fid,accepted,lost,active,fault} !==
            {lp0,rp0,rd0,launch0,fire0,sof0,eol0,commit0,cancel0,fid0,accepted0,lost0,active0,fault0})
            $fatal(1,"pair cycle mismatch at %0d",cycles);
        if(event_v!==prev_cancel) $fatal(1,"abort event phase");
        if(event_v) begin
            if(packet[47:16]!==prev_id || !first_v) $fatal(1,"wrong abort ID");
            inspect(packet);
            if(events==0) initial_error=packet;
            if(first_packet!==initial_error) $fatal(1,"sticky first error changed");
            events<=events+1;
        end
        prev_cancel<=cancel;
        prev_id<=fid;
        if(launch) begin
            if(id!==started+1) $fatal(1,"skipped incoming exposure %0d",id);
            started<=started+1;
            pixels<=0;
        end
        if(fire) begin
            if((prefix(fid)>=0 && pixels>=prefix(fid)) || pixels>=W*H)
                $fatal(1,"bad row or stale suffix leaked id=%0d pixel=%0d",fid,pixels);
            if(sof!==(pixels==0) || eol!==(pixels%W==W-1) ||
                a!==y8(fid,pixels/W,pixels%W,0) || b!==y8(fid,pixels/W,pixels%W,1))
                $fatal(1,"pixel mismatch id=%0d pixel=%0d a=%h b=%h",fid,pixels,a,b);
            pixels<=pixels+1;
            total<=total+1;
        end
        if(cancel) begin
            if(fire || commit || pixels!==prefix(fid))
                $fatal(1,"abort prefix id=%0d actual=%0d expected=%0d",fid,pixels,prefix(fid));
            aborts<=aborts+1;
        end
        if(commit) begin
            if(pixels!==W*H || prefix(fid)!=-1) $fatal(1,"false commit id=%0d",fid);
            good<=good+1;
        end
    end

    task automatic drive(input integer eye,input bit vs,h,input [7:0] value);
        if(eye==0) begin @(negedge pa);pins_a={vs,h,value};end
        else begin @(negedge pb);pins_b={vs,h,value};end
    endtask
    task automatic draw(input integer eye,f,y);
        integer n,j;
        reg [15:0] pixel;
        begin
            n=2*W;
            if(f==2 && !eye && y==2) n=n-1;
            if(f==4 && eye && y==3) n=n+1;
            if(f==5 && !eye && y==1) n=n-18;
            if(f==9 && eye && y==H-1) n=n-1;
            if(f==11 && !eye && y==H-1) n=n+1;
            if(f==17 && y==0) n=n-(eye ? 1 : 2);
            for(j=0;j<n;j=j+1) begin
                if(f==7 && eye && y==2 && j==7) drive(eye,0,0,8'hcc);
                pixel=word_at(f,y,j>>1,eye);
                drive(eye,0,1,j[0] ? pixel[7:0] : pixel[15:8]);
            end
            repeat(1+(f+y+eye)%8) drive(eye,0,0,8'h5a);
        end
    endtask
    task automatic delimiter(input integer f);
        begin
            fork
                begin drive(0,1,0,0);repeat(3)drive(0,1,0,0);drive(0,0,0,0);end
                begin drive(1,1,0,0);repeat(3)drive(1,1,0,0);drive(1,0,0,0);end
                begin
                    @(negedge clk);requested_id=f;request=f<=N;
                    @(negedge clk);request=0;
                end
            join
            repeat(10) @(negedge clk);
            if(ta!==f[0] || tb!==f[0]) $fatal(1,"missing VS toggle id=%0d",f);
        end
    endtask
    integer f,y;
    initial begin
        repeat(16) @(negedge clk);
        rst=0;
        for(f=1;f<=N;f=f+1) begin
            delimiter(f);
            for(y=0;y<(f==13 ? H-1 : H);y=y+1) begin
                fork draw(0,f,y);draw(1,f,y);join
            end
            if(f==15) draw(0,f,H);
            repeat(2*W+12) @(negedge clk);
        end
        delimiter(N+1);
        repeat(100) @(negedge clk);
        if(active || started!=N || good!=(GOOD_ONLY ? 1 : 10) || aborts!=N-good ||
           events!=aborts || recorded!=aborts || accepted!=good || lost!=aborts ||
           (!GOOD_ONLY && (held_ticks==0 || fault!==8'h48)) ||
           (GOOD_ONLY && (fault!==0 || first_v)))
            $fatal(1,"counts start=%0d good=%0d cancel=%0d events=%0d lost=%0d fault=%h held=%0d",
                started,good,aborts,events,lost,fault,held_ticks);
        $display("PASS REGISTERED=%0d %0dx%0d phase=%0d fast=%0d good=%0d abort=%0d pixels=%0d clocks=%0d",
            REG_IN,W,H,PHASE,FAST,good,aborts,total,cycles);
        $finish;
    end
    initial begin #(200*W*(H+3)*N+100000);$fatal(1,"timeout");end
endmodule
