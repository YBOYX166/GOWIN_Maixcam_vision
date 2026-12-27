module tb_median_owner;
    reg clk=0,rst_n=0,flush=0,valid=0,sof=0,eol=0;
    reg [15:0] q=0,med=0;
    reg [7:0] conf=0;
    wire v,os,oe,enable,over;
    wire [12:0] bound;
    always #5 clk=~clk;
    median_owner_v20 next(.clk(clk),.rst_n(rst_n),.flush(flush),
        .in_valid(valid),.in_sof(sof),.in_eol(eol),.in_raw_q6(q),.in_med_q6(med),
        .in_conf(conf),.out_valid(v),.out_sof(os),.out_eol(oe),.out_assessed(enable),
        .out_minimum_shift_q6(bound),.out_over_one_pixel(over));
    integer j,n=0,high=0,lo,hi,expect0,measured;
    reg [16:0] answer[0:2];
    integer i;
    reg allowed;
    always @(posedge clk) begin
        if (!rst_n || flush) begin
            for(j=0;j<3;j=j+1)answer[j]<=0;
        end else begin
            allowed=conf[0]&&conf[1]&&!conf[4]&&q>0&&med>0&&q<6144&&med<6144;
            lo=((med+32)/64)*64-32;
            hi=lo+64;
            measured=q;
            expect0=(measured<lo)?lo-measured:((measured>hi)?measured-hi:0);
            answer[0]<=valid?{1'b1,sof,eol,allowed,(allowed?expect0[12:0]:13'd0)}:17'd0;
            answer[1]<=answer[0]; answer[2]<=answer[1];
        end
    end
    always @(negedge clk) if (rst_n) begin
        if ({v,os,oe,enable,bound}!==answer[2]) $fatal(1,"owner bound");
        if (over!==(bound>64)) $fatal(1,"owner alert");
        if (v)n=n+1;
        if (over)high=high+1;
    end
    initial begin
        repeat(3)@(negedge clk);
        rst_n=1;
        for(i=0;i<6464;i=i+1)begin
            @(negedge clk);
            valid=(i%17!=5); sof=(i%512==0); eol=(i%512==511);
            flush=(i==47);
            q=(i<6144)?(i*1901+31)%6144:((i>=6400)?65535:(i-6144+384));
            med=(i<6144)?i:512;
            conf=(i%37==0)?8'h11:8'h2f;
        end
        @(negedge clk); valid=0;
        repeat(5)@(negedge clk);
        if(n<6000 || high<3000)$fatal(1,"owner coverage");
        $display("OWNER %0d %0d",n,high);
        $finish;
    end
endmodule
