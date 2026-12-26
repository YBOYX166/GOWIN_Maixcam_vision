// Inserts into the existing V10 two-slave, pin-level SCCB fixture in memory.
// No DUT backdoor. This is a digital peer, not an OV5640 timing model.
    reg startup_fault_injected=0,wrong_runtime_vts=0;
    integer test_case=0,launch_order=0;
    integer wr[1:2],boot_reads[1:2];
    reg [7:0] image[1:2][0:32767];
    reg [23:0] expected_write[0:259];
    reg [15:0] expected_read[0:44];
    initial begin
        $readmemh("speed48_write.hex",expected_write);
        $readmemh("speed48_read.hex",expected_read);
    end
    task automatic watch_write(input integer bus,input [15:0] sub,input [7:0] value);
        begin
            if(wr[bus]<260)begin
                if({sub,value}!==expected_write[wr[bus]])$fatal(1,"bad ROM write");
                if(sub==16'h3103 && value==8'h03 &&
                   (wr[bus]!=259 || boot_reads[bus]!=43 || image[bus][16'h3008]!==8'h42 ||
                    image[bus][16'h3036]!==8'h38 || image[bus][16'h3037]!==8'h03 ||
                    image[bus][16'h3039]!==0))$fatal(1,"unguarded PLL select");
                wr[bus]=wr[bus]+1;
            end else if(sub==16'h3008)begin
                if(value!==8'h02 || bus!=launch_order+1 || wr[1]!=260 || wr[2]!=260 ||
                   boot_reads[1]!=44 || boot_reads[2]!=44)$fatal(1,"early or unordered sensor release");
                launch_order=launch_order+1;
            end
            if(sub==16'h3008 && value==8'h82)begin
                image[bus][16'h3103]=0;
                image[bus][16'h3039]=0;
            end
            if(sub<16'h8000) image[bus][sub]=value;
        end
    endtask
    task automatic watch_read(input integer bus,input [15:0] sub,output [7:0] value);
        begin
            if(expected_read[boot_reads[bus]]!==sub || sub>=16'h8000)
                $fatal(1,"unexpected boot read %d at %h",boot_reads[bus],sub);
            value=image[bus][sub];
            if((^value)===1'bx)$fatal(1,"read before write");
            if(test_case==1 && bus==1 && sub==16'h3037 && boot_reads[bus]==5)begin
                value=8'h13;startup_fault_injected=1;
            end
            if(test_case==2 && bus==2 && sub==16'h380f)begin
                value=8'hd7;startup_fault_injected=1;
            end
            if(boot_reads[bus]==44 && launch_order!=2)$fatal(1,"read before both wakes");
            boot_reads[bus]=boot_reads[bus]+1;
        end
    endtask
    task automatic init_peer;
        integer b;
        begin
            launch_order=0;startup_fault_injected=0;
            for(b=1;b<=2;b=b+1)begin wr[b]=0;boot_reads[b]=0;end
        end
    endtask
    task automatic check_fault;
        begin
            if(!startup_fault_injected || launch_order || boot_fault!==1 || !errs[3] ||
               fb!==test_case || addr!==(test_case==1 ? 16'h3037:16'h380f))
                $fatal(1,"bad startup fault %d %d %h %h",test_case,fb,addr,errs);
            repeat(64)begin
                @(negedge clk);
                if({ca,cb,locked,flip,ready,boot_fault}!==6'b000001)
                    $fatal(1,"startup fault did not stop both cameras");
            end
            $display("REJECT startup eye=%0d sub=%04x",fb,addr);
        end
    endtask
    task automatic change_vts(input integer target_eye,input [15:0] target);
        begin
            eye=target_eye;vts=target;vreq=1;@(negedge clk);vreq=0;
            wait(v_done);@(negedge clk);
            if({live[target_eye+1][8],live[target_eye+1][9]}!==target)$fatal(1,"no VTS update");
            if(!wrong_runtime_vts && (!locked || !ready || v_failed || errs))$fatal(1,"VTS confirm");
        end
    endtask
    initial begin
        test_case=1;start();
        test_case=2;start();
        test_case=0;start();
        if(wr[1]!=260 || wr[2]!=260 || boot_reads[1]!=45 || boot_reads[2]!=45 || boot_fault || launch_order!=2)
            $fatal(1,"incomplete boot");
        change_vts(0,985);change_vts(0,984);
        change_vts(1,992);change_vts(1,984);
        wrong_runtime_vts=1;change_vts(1,985);
        repeat(64)begin
            @(negedge clk);
            if({v_failed,locked,ready,errs[3]}!==4'b1001)$fatal(1,"VTS failure not latched");
        end
        $display("PASS speed48 SCCB boot=45/45 VTS=985,984,992,984 fault=1");
        $finish;
    end
    initial begin #10000000;$fatal(1,"SCCB timeout");end
endmodule
