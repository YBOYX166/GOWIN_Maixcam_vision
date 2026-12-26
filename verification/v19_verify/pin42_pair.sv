// Integer simulation time, not electrical STA. Period ratio 270:784 is
// exactly (1/78.4 MHz):(1/27 MHz). Sources change on their local falling edge.
module pin42_score #(parameter W=9,H=3) (
    input wire clk,rst,launch,fire,sof,eol,commit,cancel,
    input wire [31:0] id,input wire [7:0] left,right
);
    integer offset,fired,passed,rejected;
    reg [23:0] pass_mask,fail_mask;
    function automatic [7:0] lum(input integer eye,frame,y,x);
        integer v,r,g,b;
        begin
            v=(frame*1783+y*839+x*267+eye*32'h5b69+16'h1234)&65535;
            r=v>>11;g=(v>>5)&63;b=v&31;
            lum=(8*r+r/4+2*(4*g+g/16)+8*b+b/4)/4;
        end
    endfunction
    always @(posedge clk) begin
        if (rst) begin
            offset<=0;fired<=0;passed<=0;rejected<=0;pass_mask<=0;fail_mask<=0;
        end else begin
            if (launch) offset<=0;
            if (fire) begin
                if (offset>=W*H || sof!==(offset==0) || eol!==((offset%W)==W-1))
                    $fatal(1,"%m unexpected SOF/EOL at %0d",offset);
                if (left!==lum(0,id,offset/W,offset%W) || right!==lum(1,id,offset/W,offset%W))
                    $fatal(1,"%m pixel mismatch id=%0d at %0d L=%0h R=%0h",id,offset,left,right);
                offset<=offset+1;fired<=fired+1;
            end
            if (commit || cancel) begin
                if (commit===cancel || id<1 || id>14 || pass_mask[id] || fail_mask[id])
                    $fatal(1,"%m ambiguous retirement %0d",id);
                if (commit) begin
                    if (offset!=W*H) $fatal(1,"%m short commit id=%0d count=%0d",id,offset);
                    pass_mask[id]<=1;passed<=passed+1;
                end else begin fail_mask[id]<=1;rejected<=rejected+1;end
            end
        end
    end
endmodule

// Compare PCLK state at the same relative input byte, not at the same wall
// time. Synchronized read credit can differ and is stressed in pin42_full.sv.
module pin42_delay # (parameter integer BITS=128)(
    input wire pc,cr,full0,full1,
    input wire [BITS-1:0] plain,stage,
    input wire [9:0] pins,q
);
    reg [BITS-1:0] before_stage;
    reg [9:0] prev;
    integer compared;
    reg warm;
    always @(posedge pc or posedge cr)
        if (cr) begin warm<=0;compared<=0;end
        else begin
            if (full0!==0 || full1!==0) $fatal(1,"%m capacity assumption failed");
            if (warm) begin
                if (stage!==before_stage || q!==prev)
                    $fatal(1,"%m not one PCLK at %0d %h %h",compared,before_stage,stage);
                compared<=compared+1;
            end else if (q[9:8]!==0) $fatal(1,"%m stale control during reset exit");
            warm<=1;before_stage<=plain;prev<=pins;
        end
endmodule

module tb_pin42;
    parameter W=9,H=3,ROW=156,PHASE=204;
    reg clk=0,pc1=0,rst=0;
    reg [9:0] left=0,right_raw=0;
    reg pc2=0;
    wire [9:0] right;
    // A delayed continuous clock assignment would filter out half-periods
    // shorter than PHASE. Generate a separate equal-frequency oscillator.
    initial begin #(PHASE);forever #135 pc2=!pc2;end
    assign #(PHASE) right=right_raw;
    always #135 pc1=!pc1;
    always #392 clk=!clk;
    // Deliberate short sink stalls, independent of sensor phase.
    reg [7:0] cadence;
    always @(posedge clk) if(rst) cadence<=0;else cadence<=cadence+1;
    wire ready=(cadence[3:0]!=4 && cadence[3:0]!=5);
    pin42_reference #(W,H) a(clk,rst,pc1,pc2,left,right,ready);
    pin42_candidate #(W,H) b(clk,rst,pc1,pc2,left,right,ready);
    pin42_score #(W,H) s0(clk,rst,a.launch,a.fire,a.sof,a.eol,a.commit,a.cancel,a.current_id,a.a,a.b);
    pin42_score #(W,H) s1(clk,rst,b.launch,b.fire,b.sof,b.eol,b.commit,b.cancel,b.current_id,b.a,b.b);
    // State and outgoing writes include the exact packed RGB565 luminance.
    `define WR(Q) {Q.count,Q.wp,Q.wg,Q.x,Q.y,Q.hi,Q.v1,Q.h1,Q.half,Q.seen,Q.poison,Q.notified,Q.vs_toggle,Q.overflow,Q.push,Q.light}
    pin42_delay #(91) m1(pc1,a.cr1,a.cam_a.full,b.cam_a.full,
        `WR(a.cam_a),`WR(b.cam_a),left,{b.qv1,b.qh1,b.qd1});
    pin42_delay #(91) m2(pc2,a.cr2,a.cam_b.full,b.cam_b.full,
        `WR(a.cam_b),`WR(b.cam_b),right,{b.qv2,b.qh2,b.qd2});
    `undef WR
    integer pairs0,pairs1,d0,d1,skew_down,skew_up,skew_equal;
    reg [63:0] base_l[0:19],base_r[0:19];
    reg signed [31:0] base_dt[0:19];
    reg [63:0] dl,dr;
    always @(negedge clk) begin
        if(rst) begin
            pairs0=0;pairs1=0;d0=0;d1=0;skew_down=0;skew_up=0;skew_equal=0;
        end else begin
            if({a.line_left,a.line_right,a.line_valid}!=={b.line_left,b.line_right,b.line_valid})
                $fatal(1,"independent HREF changed");
            if(a.pair_valid) begin
                pairs0=pairs0+1;
                if(a.pair_id!==pairs0 || pairs0>=20) $fatal(1,"base timestamp index");
                base_l[pairs0]=a.pair_tL;base_r[pairs0]=a.pair_tR;base_dt[pairs0]=a.pair_dt_cyc;
            end
            if(b.pair_valid) begin
                pairs1=pairs1+1;
                if(b.pair_id!==pairs1 || pairs1>pairs0 || b.pair_dline!==0 || b.stale_drops!==0)
                    $fatal(1,"candidate timestamp index or stale frame");
                dl=b.pair_tL-base_l[pairs1];dr=b.pair_tR-base_r[pairs1];
                if((dl!==0 && dl!==1) || (dr!==0 && dr!==1) ||
                   b.pair_dt_cyc!==(base_dt[pairs1]+dl[31:0]-dr[31:0]))
                    $fatal(1,"CDC shift dl=%0d dr=%0d",dl,dr);
                d0=d0+(dl==0)+(dr==0);d1=d1+(dl==1)+(dr==1);
                if(dl>dr) skew_up=skew_up+1;
                else if(dl<dr) skew_down=skew_down+1;
                else skew_equal=skew_equal+1;
            end
        end
    end

    task automatic put(input bit v,l,r,input [7:0] d,e);
        begin
            @(negedge pc1);left={v,l,d};right_raw={v,r,e};
        end
    endtask
    task automatic quiet(input integer n);
        repeat(n) put(0,0,0,8'ha6,8'h3c);
    endtask
    task automatic sof_pulse(input integer id);
        begin
            repeat(2) put(1,0,0,0,0);
            put(1,0,(id==12),8'h13,8'h27); // HREF while VSYNC is high
            repeat(3) put(1,0,0,0,0);
            quiet(36);
        end
    endtask
    task automatic frame(input integer id);
        integer y,j,nl,nr,last,a16,b16;
        begin
            sof_pulse(id);
            for (y=0;y<H;y=y+1) begin
                nl=W*2;nr=W*2;
                if(y==H-1) case(id)
                    2:nl=nl-1; // clipped byte
                    4:nr=nr-2; // clipped whole pixel
                    6:nl=nl+1; // extra byte
                    8:nr=nr+2; // extra whole pixel
                endcase
                last=nl>nr ? nl:nr;
                for(j=0;j<last;j=j+1)begin
                    a16=(id*1783+y*839+(j/2)*267+16'h1234)&65535;
                    b16=(a16+16'h5b69)&65535;
                    put(0,j<nl,j<nr,j%2 ? a16[7:0]:a16[15:8],j%2 ? b16[7:0]:b16[15:8]);
                end
                // ID10 has no HREF-low interval before the next VSYNC.
                // ID13 has the minimum legal single falling interval.
                if(y==H-1 && id==10) quiet(0);
                else if(y==H-1 && id==13) quiet(1);
                else quiet(ROW-last);
            end
        end
    endtask
    integer id,N;
    reg [23:0] expected_good,expected_bad;
    initial begin
        #17 rst=1;
        repeat(5) @(negedge clk);rst=0;
        quiet(10);sof_pulse(0);
        repeat(7) put(0,1,1,8'hfe,8'hcd);
        // Asynchronous reset after an odd byte and before its deferred use.
        @(posedge pc1); @(posedge pc2); #23;
        if(a.cam_a.half!==1 || a.cam_b.half!==1 || b.cam_a.half!==0 || b.cam_b.half!==0)
            $fatal(1,"odd reset setup");
        rst=1;
        repeat(6) put(1,1,1,8'hff,8'hff);
        repeat(12) put(0,1,1,8'h01,8'h02);
        @(negedge clk);rst=0;
        repeat(10) put(0,1,1,8'h10,8'h20);
        quiet(10);
        if(a.cam_a.seen!==0 || b.cam_a.seen!==0 || a.tv2!==0 || b.tv2!==0 ||
           a.cam_b.wp!==0 || b.cam_b.wp!==0) $fatal(1,"reset-half-line leak");
        N=W==640 ? 1:14;
        expected_good=0;expected_bad=0;
        for(id=1;id<=N;id=id+1) begin
            if(id%2 || id==14) expected_good[id]=1;else expected_bad[id]=1;
            frame(id);
        end
        sof_pulse(N+1);
        repeat(170) @(negedge clk);
        if(s0.pass_mask!==expected_good || s1.pass_mask!==expected_good ||
           s0.fail_mask!==expected_bad || s1.fail_mask!==expected_bad ||
           a.ok!==s0.passed || b.ok!==s1.passed || a.lost!==s0.rejected || b.lost!==s1.rejected ||
           a.overflow!==0 || b.overflow!==0 || a.stale_drops!==0 || b.stale_drops!==0 ||
           s0.fired!==s1.fired || pairs0!=N+1 || pairs1!=pairs0 ||
           m1.compared<2*W*H || m2.compared<2*W*H)
            $fatal(1,"comparison good %h/%h bad %h/%h counts %0d,%0d %0d,%0d pairs %0d/%0d",
               s0.pass_mask,s1.pass_mask,s0.fail_mask,s1.fail_mask,a.ok,b.ok,a.lost,b.lost,pairs0,pairs1);
        if(W==640 && !(b.line_left>=1305 && b.line_left<=1306)) $fatal(1,"HREF");
        $display("PASS PAIR w=%0d h=%0d phase=%0d compare=%0d/%0d pairs=%0d HREF=%0d/%0d commit=%0d reject=%0d pixel_fires=%0d shifted_0_1=%0d/%0d skew_minus_equal_plus=%0d/%0d/%0d",
           W,H,PHASE,m1.compared,m2.compared,pairs0,b.line_left,b.line_right,b.ok,b.lost,s1.fired,d0,d1,skew_down,skew_equal,skew_up);
        $finish;
    end
    initial begin #24000000; $fatal(1,"pair timeout");end
endmodule
