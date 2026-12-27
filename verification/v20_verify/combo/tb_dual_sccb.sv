// Pin-equivalence regression for the two active buses. A slave drives
// ACK/NACK and distinct read bytes on each physical SDA pad.
module tb_dual_sccb;
    reg clk=0,rst=1,valid=0;
    reg [4:0] idx;
    reg [31:0] payload;
    wire [31:0] old_status,now_status;
    tri1 [2:0] scl,sda,cl_prev,da_prev;
    reg [1:0] target;
    reg no_ack;
    reg [7:0] answer;
    integer i;
    always #5 clk=!clk;
    i2c_master #(.CLK_FREQ(27000000)) dut(clk,rst,valid,1'b1,idx,payload,now_status,scl,sda);
    i2c_before #(.CLK_FREQ(27000000)) old(clk,rst,valid,1'b1,idx,payload,old_status,cl_prev,da_prev);
    wire from_slave=dut.st>=3 && dut.st<=7 &&
        ((dut.dir_rx && dut.bitc<8 && !answer[7-dut.bitc]) ||
         (!dut.dir_rx && dut.bitc==8 && !no_ack));
    assign sda[1]=target==1 && from_slave ? 1'b0 : 1'bz;
    assign sda[2]=target==2 && from_slave ? 1'b0 : 1'bz;
    assign da_prev[1]=target==1 && from_slave ? 1'b0 : 1'bz;
    assign da_prev[2]=target==2 && from_slave ? 1'b0 : 1'bz;
    always @(negedge clk)if(!rst)begin
        if({scl[2:1],sda[2:1]} !== {cl_prev[2:1],da_prev[2:1]})
            $fatal(1,"camera output differs");
        if({scl[0],sda[0]} !== 2'b11)$fatal(1,"unused bus drove low");
        if((target==1||target==2) && old.busy && dut.busy &&
           ({old.st,old.bitc,old.nack_acc} !== {dut.st,dut.bitc,dut.nack_acc}))
            $fatal(1,"transaction state");
    end
    task send(input [4:0] addr,input [31:0] data);
        begin
            @(negedge clk); valid=1;idx=addr;payload=data;
            @(negedge clk); valid=0;
        end
    endtask
    task transaction(input [1:0] bus_id,input nack,rd,input [7:0] sample);
        begin
            target=bus_id;no_ack=nack;answer=sample;
            send(1,6);send(2,8'h78);send(3,16'h300a);send(4,8'he5);
            send(0,{25'd0,2'd2,bus_id,1'b0,rd,1'b1});
            for(i=0;i<16000 && !dut.done_f;i=i+1)@(negedge clk);
            if(!dut.done_f || !old.done_f || dut.nack_f!==nack)$fatal(1,"ACK or timeout");
            if(rd && !nack && (dut.rdata_r!==sample || old.rdata_r!==sample))
                $fatal(1,"SDA input disagreement");
        end
    endtask
    initial begin
        repeat(5)@(negedge clk);rst=0;
        transaction(1,0,1,8'h56);
        transaction(2,0,1,8'h40);
        transaction(2,0,0,8'ha5);
        transaction(1,0,0,8'h5a);
        transaction(1,1,0,0);
        transaction(2,1,0,0);
        transaction(0,1,0,0);
        $display("PASS SCCB two physical buses equivalent, read 56/40, ACK/NACK and unconnected bus");
        $finish;
    end
endmodule
