`timescale 1ps/1ps

module dvp_eye #(
    parameter integer EYE=1,HIGH=5297,LOW=5296,PHASE=50
)(
    input wire core,
    output reg done
);
    reg pclk=0,reset=1;
    reg [9:0] pins=0;
    wire [9:0] aligned;
    osh4_dvp_io_v20 capture(pclk,pins,aligned);
    initial begin
        #(PHASE);
        forever begin pclk=1; #(HIGH); pclk=0; #(LOW); end
    end

    // Check every edge at the point where real consumers sample their
    // input. The first two samples are undefined while the receivers reset.
    integer edges=0;
    reg [19:0] history;
    reg [9:0] ones=0,zeros=0;
    always @(posedge pclk) begin
        if(edges>=2 && aligned!==history[19:10])
            $fatal(1,"eye=%0d shifted data/VS/HREF at edge=%0d",EYE,edges);
        history={history[9:0],pins};
        edges=edges+1;
        ones=ones|pins;
        zeros=zeros|~pins;
    end

    wire vs_toggle,overflow,valid,last,bad,fmt_good,fmt_toggle;
    wire [31:0] frame_id;
    wire [9:0] row;
    wire [7:0] luma;
    reg [10:0] column=0;
    reg pop=0;
    hd_sensor_format_v20 fmt(pclk,reset,aligned[9],aligned[8],fmt_toggle,fmt_good);
    hd_dvp_rows_v20 #(.FMT(1),.AW(3)) parser(
        .pclk(pclk),.arst(reset),.vsync(aligned[9]),.href(aligned[8]),.data(aligned[7:0]),
        .vs_toggle(vs_toggle),.overflow(overflow),.clk(core),.rst(reset),.pop(pop),
        .column(column),.valid(valid),.frame_id(frame_id),.row(row),
        .terminal(last),.bad(bad),.luma(luma)
    );

    function automatic [15:0] pattern(input integer f,y,x);
        pattern=(x*4051 + y*23891 + f*5531 + EYE*4277) ^ (x << 4);
    endfunction
    function automatic [7:0] light(input [15:0] word);
        integer r,g,b;
        begin
            r={word[15:11],word[15:13]};
            g={word[10:5],word[10:9]};
            b={word[4:0],word[4:2]};
            light=(r+2*g+b)>>2;
        end
    endfunction
    task automatic sample(input reg vs,h,input reg [7:0] d);
        begin
            @(negedge pclk);
            pins={vs,h,d};
        end
    endtask

    integer n,y,b,k,total,descriptors=0;
    reg [15:0] word;
    initial begin
        done=0;
        repeat(16)sample(0,0,0);
        reset=0;
        // Two truncated lines (odd/even), a long line, then an early VS.
        // Every following frame starts with valid data in the same lane.
        // The final VS is only a delimiter for the fourth short frame.
        for(n=1;n<=5;n=n+1)begin
            repeat(16)sample(0,0,8'h5a);
            repeat(8)sample(1,0,8'hff);
            repeat(24)sample(0,0,8'ha5);
            if(n<=4)begin
                for(y=0;y<(n==4 ? 3 : 4);y=y+1)begin
                    total=y<3 ? 2560 : n==1 ? 2558 : n==2 ? 2559 : 2561;
                    for(b=0;b<total;b=b+1)begin
                        word=pattern(n,y,b>>1);
                        sample(0,1,b[0]?word[7:0]:word[15:8]);
                    end
                    repeat(3024-total)sample(0,0,8'h69);
                end
            end
        end
        // Give the slower core enough cycles to read the final row.
        repeat(3072)sample(0,0,0);
        if((ones&zeros)!==10'h3ff || overflow!==0 || descriptors!=16 ||
           fmt_good!==0 || fmt_toggle!==1 || vs_toggle!==1)
            $fatal(1,"eye=%0d desc=%0d format=%b toggles=%b %b overflow=%b",
                   EYE,descriptors,fmt_good,fmt_toggle,vs_toggle,overflow);
        $display("eye=%0d edges=%0d columns=%0d rejects=4",EYE,edges,12*1280);
        done=1;
    end
    integer f,expected;
    initial begin
        @(negedge reset);
        for(f=1;f<=4;f=f+1)begin
            for(expected=0;expected<=3;expected=expected+1)begin
                while(valid!==1)@(negedge core);
                if(frame_id!==f || last!==(expected==3) || bad!==(expected==3))
                    $fatal(1,"eye=%0d wrong tag %d %d %d %d",EYE,f,frame_id,last,bad);
                if(expected<3)begin
                    if(row!==expected)$fatal(1,"row mix");
                    for(k=0;k<1280;k=k+1)begin
                        column=k;
                        @(posedge core); #1;
                        if(valid!==1 || luma!==light(pattern(f,expected,k)))
                            $fatal(1,"eye=%0d frame=%0d y=%0d x=%0d wrong Y",EYE,f,expected,k);
                        @(negedge core);
                    end
                end
                pop=1;
                @(negedge core);pop=0;
                descriptors=descriptors+1;
            end
        end
    end
endmodule

module tb_dvp_io;
    reg core=0;
    always #9259 core=~core;
    wire done_a,done_b;
    dvp_eye a(core,done_a);
    dvp_eye #(.EYE(2),.HIGH(4960),.LOW(5634),.PHASE(9361)) b(core,done_b);
    initial begin
        wait(done_a && done_b);
        $display("PASS DVP_IO pins=20 frames=8 columns=30720 rejects=8 reset_ticks=16");
        $finish;
    end
    initial begin #1200000000;$fatal(1,"DVP edge timeout");end
endmodule
