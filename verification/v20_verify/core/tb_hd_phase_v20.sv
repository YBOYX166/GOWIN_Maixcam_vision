// Sample-level model of phase correction. Time values are physical clock
// ticks, time between stimuli is compressed to keep the test small.
module tb_hd_phase_v20 #(parameter integer MODE=0);
    localparam CLK10=MODE==0 ? 864:944;
    localparam HTS=MODE==2 ? 1512:1892;
    localparam PERIOD=(540*HTS*750+CLK10/2)/CLK10;
    localparam LINE=(540*HTS+CLK10/2)/CLK10;
    reg clk=0,rst=1,enabled=1,pair=0,valid=1;
    reg [31:0] a=32'hffff0000,b=32'hffff0000,line_a=LINE,line_b=LINE;
    wire signed [31:0] delta=a-b;
    wire req,eye,locked,fault,line_ok,period_ok;
    reg ready=1,done=0,failed=0;
    wire [15:0] value,count;
    always #1 clk=~clk;
    hd_phase_v20 #(.MODE(MODE),.STALE(200),.COMMAND_LIMIT(48)) dut(
        clk,rst,enabled,pair,valid,line_a,line_b,a,b,delta,
        req,eye,value,ready,done,failed,locked,fault,count,line_ok,period_ok);
    task tick;
        begin @(negedge clk); end
    endtask
    task reset;
        begin
            rst=1;ready=0;done=0;failed=0;valid=1;
            line_a=LINE;line_b=LINE;pair=0;
            repeat(4)tick();rst=0;
        end
    endtask
    task sample(input integer d);
        begin
            a=a+PERIOD;b=a-d;pair=1;tick();pair=0;
            repeat(39)tick();
        end
    endtask
    task transfer(input integer expected_eye,input integer expected);
        begin
            if(!req || eye!==expected_eye[0] || value!==expected[15:0] || locked)
                $fatal(1,"wrong command %d %d req=%d err=%d",eye,value,req,delta);
            ready=1;tick();ready=0;tick();done=1;tick();done=0;
        end
    endtask
    integer direction,offset,i,step;
    initial begin
        // Arbitrary starting skew, one VTS step per HREF. Four restores.
        for(direction=-1;direction<=1;direction=direction+2)begin
            reset();offset=110*LINE+LINE/3;
            sample(direction*offset);
            for(i=0;i<4;i=i+1)begin
                step=i==3 ? 14:32;
                if(locked)$fatal(1,"uncontrolled pair");
                sample(direction*offset);
                transfer(direction>0,750+step);transfer(direction>0,750);
                offset=offset-step*LINE;
                sample(direction*offset);sample(direction*offset);
            end
            repeat(3)sample(direction*offset);
            if(locked)$fatal(1,"early lock");
            sample(direction*offset);
            if(!locked || count!=4 || fault)$fatal(1,"no stable lock %d %d",count,fault);
            line_a=LINE+8;sample(direction*offset);
            if(locked || line_ok || req)$fatal(1,"wrong line accepted");
            line_a=LINE;
            repeat(4)sample(direction*offset);
            if(!locked)$fatal(1,"no recovery");
            repeat(201)tick();
            if(locked)$fatal(1,"stale lock");
        end
        // Wrong VTS response or pin readback must not cause endless hunting.
        reset();sample(4*LINE);
        for(i=0;i<3;i=i+1)begin
            sample(4*LINE);transfer(1,754);transfer(1,750);
            sample(4*LINE);sample(4*LINE);
        end
        sample(4*LINE);
        if(!fault || req || locked)$fatal(1,"no-response loop");
        reset();sample(LINE);sample(LINE);
        failed=1;tick();failed=0;
        if(!fault || req || locked)$fatal(1,"NACK accepted");
        reset();ready=0;sample(LINE);sample(LINE);repeat(55)tick();
        if(!fault || req || locked)$fatal(1,"command timeout");
        reset();
        for(i=0;i<8;i=i+1)begin a=a+4000;sample(0);end
        if(locked || period_ok || req)$fatal(1,"wrong frame period");
        $display("PASS phase mode=%0d H=%0d T=%0d +/-110 rows, restore, stale, NACK, no response",MODE,LINE,PERIOD);
        $finish;
    end
    initial begin #100000;$fatal(1,"timeout");end
endmodule
