`timescale 1ps/1ps
module tb_bridge;
    reg clk=0,dclk=0,rst=1,drst=1,ddr_init_done=0;
    always #9259 clk=!clk;
    initial begin #1777;forever #4000 dclk=!dclk;end
    reg [27:0] s_awaddr=0,s_araddr=0;
    reg s_awvalid=0,s_arvalid=0;
    reg [255:0] s_wdata=0;
    reg [31:0] s_wstrb='1;
    wire s_awready,s_wready,s_arready,s_rvalid;
    wire [255:0] s_rdata;
    wire ready;
    wire [11:0] errors;
    wire [3:0] peak_blocks;
    wire [31:0] write_blocks,read_blocks;
    wire [27:0] axi_awaddr,axi_araddr;
    wire [3:0] axi_awlen,axi_awuser_id,axi_arlen,axi_aruser_id;
    wire axi_awvalid,axi_arvalid;
    wire [255:0] axi_wdata;
    wire [31:0] axi_wstrb;
    integer mode=0,counts=0;
    reg [31:0] rnd=32'h214341bd;
    reg [3:0] beat=0;
    reg writing=0,reading=0;
    reg [27:0] addr=0;
    reg [255:0] mem[0:8191];
    wire axi_awready=!writing && !reading && rnd[4] && mode!=9;
    wire axi_arready=!writing && !reading && rnd[3];
    wire take_aw=axi_awvalid && axi_awready;
    wire take_ar=axi_arvalid && axi_arready;
    wire axi_wready=(writing || take_aw) && rnd[2];
    wire axi_rvalid=((reading || take_ar) && rnd[1]) || (mode==10 && !rst);
    wire [3:0] axi_wusero_id=(mode==1) ? 4'd3 : 4'd1;
    wire [3:0] axi_rid=(mode==2) ? 4'd4 : 4'd2;
    wire axi_wusero_last=(beat==15) ^ (mode==3);
    wire axi_rlast=(beat==15) ^ (mode==4);
    wire [27:0] current=take_aw ? axi_awaddr : (take_ar ? axi_araddr : addr);
    wire [12:0] slot={current[23:21],current[20],current[11:7],beat};
    wire [255:0] axi_rdata=mem[slot] ^ (mode==5 ? 256'd1 : 256'd0);
    osh4_ddr_bridge_v20 #(.ENABLE(1'b1)) dut(.*);
    reg wa_hold=0,ra_hold=0,data_hold=0;
    reg [27:0] prev_addr;
    reg [255:0] prev_data;
    always @(posedge dclk)begin
        rnd<={rnd[30:0],rnd[31]^rnd[21]^rnd[1]^rnd[0]};
        if(drst)begin
            writing<=0;reading<=0;beat<=0;counts<=0;
            wa_hold<=0;ra_hold<=0;data_hold<=0;
        end else if(mode==0 || errors==0)begin
            if((axi_awvalid || axi_arvalid) &&
                (!ddr_init_done || !(&axi_wstrb) || axi_awlen!=15 || axi_arlen!=15 ||
                 axi_awuser_id!=1 || axi_aruser_id!=2 || axi_awvalid==axi_arvalid))
                $fatal(1,"contract");
            if(mode==0 && ((wa_hold && !axi_awvalid) || (ra_hold && !axi_arvalid) ||
               ((wa_hold || ra_hold) && prev_addr!==axi_awaddr) ||
               (data_hold && prev_data!==axi_wdata)))$fatal(1,"stall stability");
            wa_hold<=axi_awvalid && !axi_awready;
            ra_hold<=axi_arvalid && !axi_arready;
            data_hold<=(writing || take_aw) && !axi_wready;
            prev_addr<=axi_awaddr;prev_data<=axi_wdata;
            if(take_aw || take_ar)begin
                if(current[27:24]!=1 || current[6:0]!=0 || beat!=0)$fatal(1,"address");
                if(counts<32 && current[20:7]!=(14400+counts%2))$fatal(1,"bist address");
                if(counts>=32 && current[20:7]!=((counts-32)%32))$fatal(1,"frame address");
                counts<=counts+1;
                writing<=take_aw;reading<=take_ar;addr<=current;
            end
            if(axi_wready)mem[slot]<=axi_wdata;
            if(axi_wready || axi_rvalid)begin
                beat<=beat+1'b1;
                if(beat==15)begin writing<=0;reading<=0;end
            end
        end
    end
    task automatic start(input integer n);
        begin
            @(negedge clk); rst=1;drst=1;mode=n;ddr_init_done=0;
            s_wstrb='1;s_awvalid=0;s_arvalid=0;
            repeat(6)@(negedge clk);rst=0;
            repeat(5)@(negedge dclk);drst=0;
            repeat(127)@(negedge dclk);ddr_init_done=1;
        end
    endtask
    task automatic put(input integer seq);
        begin
            @(negedge clk);
            s_awaddr=28'h4000000+32*seq;s_awvalid=1;s_wdata={8{seq}};
            do @(posedge clk);while(!s_awready);
            @(negedge clk);s_awvalid=0;
            do @(posedge clk);while(!s_wready && errors==0);
        end
    endtask
    task automatic get(input integer seq);
        begin
            @(negedge clk);
            s_araddr=28'h4000000+32*seq;s_arvalid=1;
            do @(posedge clk);while(!s_arready);
            @(negedge clk);s_arvalid=0;
            do @(posedge clk);while(!s_rvalid);
            if(s_rdata!=={8{seq}})$fatal(1,"bad beat %d",seq);
        end
    endtask
    task automatic fail(input integer bitno);
        begin
            wait(errors!=0);
            repeat(6)@(negedge clk);
            if(!errors[bitno] || ready)$fatal(1,"miss %d %h",mode,errors);
            $display("fault case=%d mask=%h",mode,errors);
        end
    endtask
    integer i;
    initial begin
        start(0);wait(ready);
        for(i=0;i<512;i=i+1)put(i);
        for(i=0;i<512;i=i+1)get(i);
        if(errors!=0 || counts!=96 || read_blocks!=48 || write_blocks!=48)
            $fatal(1,"normal %d %d %d",counts,read_blocks,write_blocks);
        $display("normal %0d commands, peak %0d blocks",counts,peak_blocks);
        start(1);fail(8);
        start(2);fail(9);
        start(3);fail(8);
        start(4);fail(9);
        start(5);fail(5);
        start(6);wait(ready);put(1);fail(1);
        start(7);wait(ready);s_wstrb=0;put(0);fail(2);
        start(8);wait(ready);ddr_init_done=0;fail(6);
        start(9);fail(7);
        start(10);fail(10);
        start(11);wait(ready);s_araddr=28'h8000000;s_arvalid=1;fail(3);
        start(12);wait(ready);s_awvalid=1;s_arvalid=1;fail(0);
        $display("PASS async 54:125 DDR bridge, BIST and 12 injected faults");
        $finish;
    end
    initial #10000000000 $fatal(1,"timeout mode=%d fault=%h",mode,errors);
endmodule
