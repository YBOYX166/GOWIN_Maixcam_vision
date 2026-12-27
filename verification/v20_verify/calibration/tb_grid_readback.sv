// Synthetic candidate only. Synchronous byte ROM to the actual UART status.
// No serial devices, signal forces, shortcuts to the measured CRC or image path.
module tb_grid_readback;
    localparam DIV = 469;
    reg clk=0, rst=1, uart_rx=1;
    always #1 clk=~clk;
    reg [7:0] rom[0:30107];
    reg [7:0] data;
    wire [14:0] address,nbytes;
    wire [4:0] count;
    wire [31:0] measured,session;
    wire [23:0] pos;
    wire [7:0] sample,out_byte;
    wire ready,failed,rx,sop,eop,ack,installed,err,wr,bad,admit,commit,node,uart_tx,arm,live;
    always @(posedge clk)data<=rom[address];
    osh4_grid_boot_v20 #(.EXPECT_CRC(`CAL_CRC)) loader(
        .clk(clk),.rst(rst),.ack(ack),.installed(installed),.grid_error(err),
        .address(address),.data(data),.valid(rx),.sop(sop),.eop(eop),
        .payload(sample),.ready(ready),.failed(failed),.measured_crc(measured),
        .node_bytes(nbytes),.acked_chunks(count));
    udp_packet_framer #(.STRICT_LUT_V9(1),.LUT_EPOCH_V9(8'd1)) framer(
        .clk(clk),.rst_n(!rst),.tx_start(1'b0),.tx_msg_type(8'd0),.tx_frame_id(8'd0),
        .tx_row_id(16'd0),.tx_payload_len(16'd0),.tx_pay_byte(8'd0),
        .udp_rx_valid(rx),.udp_rx_sop(sop),.udp_rx_eop(eop),.udp_rx_byte(sample),
        .rx_pkt_err(bad),.lut_wr_en(wr),.lut_wr_addr(pos),
        .lut_wr_data(out_byte),.lut_ack_req(ack));
    hd_grid_guard_v20 #(.EXPECT_CRC(`CAL_CRC)) guard(
        .clk(clk),.rst_n(!rst),.byte_valid(wr),.chunk_last(ack),.packet_bad(bad),
        .byte_address(pos),.byte_data(out_byte),.idle(1'b1),.admit(admit),
        .installed(installed),.fault(err),.commit_pulse(commit),.node_valid(node));
    osh4_control_v20 #(.RAW_ONLY(0),.CANDIDATE(1),.BUILD_ID(32'hd1a62001),
        .SRC_IP(32'hc0000201)) command(
        .clk(clk),.rst(rst),.uart_rx(uart_rx),.uart_tx(uart_tx),
        .link(1'b0),.sensor(1'b0),.grid_ready(1'b0),.available(1'b0),.busy(1'b0),
        .done(1'b0),.ddr_errors(12'd0),.history_fault(4'd0),.captured(4'd0),
        .replayed(4'd0),.fault(8'd0),.issued(32'd0),
        .grid_sealed(ready),.grid_fault(failed),.grid_crc(measured),.grid_bytes(nbytes),
        .grid_acks(count),.arm(arm),.live(live),.session_id(session));
    integer i,j,f,g,nodes=0,commits=0;
    reg [7:0] value;
    always @(posedge clk)if(!rst)begin
        if(node)nodes=nodes+1;
        if(commit)commits=commits+1;
        if(arm || live || session!=0)$fatal(1,"read armed an acquisition");
        if(`REJECT && (admit || ready || commit))$fatal(1,"bad grid admitted");
    end
    initial begin
        repeat(500000)@(posedge clk);
        $fatal(1,"missing UART reply");
    end
    initial begin
        f=$fopen("rom.bin","rb");
        if(!f || $fread(rom,f)!=30108)$fatal(1,"ROM input");
        $fclose(f);
        repeat(6)@(negedge clk); rst=0;
        repeat(80000)@(negedge clk);
        if(ready!==!`REJECT || failed!==`REJECT || commits!=1-`REJECT)$fatal(1,"grid state");
        if(!`REJECT && (nodes!=3726 || count!=30 || measured!==`CAL_CRC || nbytes!=29808))
            $fatal(1,"missing node or wrong CRC");
        f=$fopen("request.bin","rb");
        g=$fopen("reply.bin","wb");
        if(!f || !g)$fatal(1,"file");
        for(i=0;i<16;i=i+1)begin
            if($fread(value,f)!=1)$fatal(1,"UART input");
            uart_rx=0; repeat(DIV)@(negedge clk);
            for(j=0;j<8;j=j+1)begin
                uart_rx=value[j];repeat(DIV)@(negedge clk);
            end
            uart_rx=1;
            if(i!=15)repeat(DIV)@(negedge clk);
        end
        for(i=0;i<44;i=i+1)begin
            @(negedge uart_tx);
            repeat(DIV+DIV/2)@(negedge clk);
            for(j=0;j<8;j=j+1)begin
                value[j]=uart_tx;repeat(DIV)@(negedge clk);
            end
            if(uart_tx!==1'b1)$fatal(1,"UART stop");
            $fwrite(g,"%c",value);
        end
        $fclose(g);
        $display("PASS ready=%d fault=%d nodes=%0d commits=%0d crc=%08x bytes=%0d chunks=%0d",
            ready,failed,nodes,commits,measured,nbytes,count);
        $finish;
    end
endmodule
