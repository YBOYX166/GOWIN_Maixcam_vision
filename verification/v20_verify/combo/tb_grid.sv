`timescale 1ns/1ps
module tb_grid;
    parameter [31:0] EXPECT=0;
    parameter integer MODE=2, RAW=0, SKEW=0;
    reg clk=0,rst=1;
    always #9.259 clk=!clk;
    parameter integer DIV=14;
    localparam integer HOST_DIV=DIV+SKEW;
    reg [7:0] rom[0:30107];
    reg [7:0] q;
    reg [7:0] command[0:47];
    reg rx=1;
    wire tx,ack,installed,grid_error,valid,sop,eop,ready,failed;
    wire [14:0] address,length;
    wire [7:0] bytes;
    wire [31:0] digest;
    wire [4:0] chunks;
    always @(posedge clk)q<=rom[address];
    osh4_grid_boot_v20 #(.EXPECT_CRC(EXPECT)) loader(
        .clk(clk),.rst(rst),.ack(ack),.installed(installed),.grid_error(grid_error),
        .address(address),.data(q),.valid(valid),.sop(sop),.eop(eop),.payload(bytes),
        .ready(ready),.failed(failed),.measured_crc(digest),.node_bytes(length),.acked_chunks(chunks));
    osh4_grid_check_v20 #(.GRID_CRC(EXPECT),.EPOCH(1)) sensor(
        .clk(clk),.rst(rst),.lut_v(valid),.lut_sop(sop),.lut_eop(eop),
        .lut_byte(bytes),.lut_ack(ack),.installed(installed),.grid_error(grid_error));
    wire arm,live;
    wire [31:0] session;
    osh4_control_v20 #(
        .MODE(MODE[7:0]),.RAW_ONLY(RAW[0]),.SWAP(1'b1),.CANDIDATE(!RAW),.DIV(DIV[9:0]),
        .SRC_IP(32'hc0000201),.BUILD_ID(32'h86a34430)
    ) control(
        .clk(clk),.rst(rst),.uart_rx(rx),.uart_tx(tx),.link(1'b1),.sensor(1'b1),
        .grid_ready(1'b0),.available(1'b0),.busy(1'b0),.done(1'b0),.ddr_errors(12'd0),
        .history_fault(4'd0),.captured(4'd0),.replayed(4'd0),.fault(8'd0),.issued(0),
        .grid_sealed(!RAW && ready),.grid_fault(!RAW && failed),
        .grid_crc(RAW ? 32'd0 : digest),.grid_bytes(RAW ? 15'd0 : length),
        .grid_acks(RAW ? 5'd0 : chunks),.arm(arm),.live(live),.session_id(session));
    integer i,j,k,fd,idx=0;
    reg [7:0] ret;
    always @(posedge clk)if(!rst && (arm || live || session!=0))
        $fatal(1,"candidate tried to stream");
    initial begin
        fd=$fopen("grid.uart","wb");
        $readmemh("grid.mem",rom);
        $readmemh("query.mem",command);
        repeat(12)@(negedge clk);rst=0;
        wait(ready || failed);
        repeat(32)@(negedge clk);
        $display("boot crc=%h bytes=%0d acks=%0d installed=%d failed=%d",digest,length,chunks,ready,failed);
        for(i=0;i<48;i=i+1)begin
            rx=0;repeat(HOST_DIV)@(negedge clk);
            for(j=0;j<8;j=j+1)begin
                rx=command[i][j];repeat(HOST_DIV)@(negedge clk);
            end
            rx=1;repeat(HOST_DIV)@(negedge clk);
            if(i%16==15)begin
                wait(idx==44*(1+i/16));
                repeat(DIV*5)@(negedge clk);
            end
        end
        $fclose(fd);$finish;
    end
    initial begin
        wait(!rst);
        forever begin
            @(negedge tx);repeat(HOST_DIV+HOST_DIV/2)@(negedge clk);
            for(k=0;k<8;k=k+1)begin
                ret[k]=tx;repeat(HOST_DIV)@(negedge clk);
            end
            if(!tx)$fatal(1,"UART framing");
            $fwrite(fd,"%c",ret);idx=idx+1;
        end
    end
    initial #4000000 $fatal(1,"timeout");
endmodule
