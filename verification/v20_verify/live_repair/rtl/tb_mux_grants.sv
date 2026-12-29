// Exercise the actual OLX1-capable MAC and the asynchronous OHX1 queue at
// their native response latencies, with both sources continuously offered.
module tb_mux_grants;
    reg tx=0,clk=0,trst=1;
    always #4 tx=~tx;
    always #9 clk=~clk;
    localparam [47:0] SRC=48'h0200000a0b0c,DST=48'h0200000d0e0f;
    wire live_en,still_en,live_pause,still_pause,tx_en,fault;
    wire [7:0] live_octet,still_octet,octet,frame_stills;
    wire [31:0] live_packets,still_packets,parity_packets,cut_packets,frames;
    wire [1:0] credit;
    wire repair_enabled=1,abort=0;
    olx1_mux_v20 dut(.*);

    reg [7:0] first_history[0:1401],raw[0:1401];
    reg [31:0] tags[0:11],tag_word;
    reg [39:0] words[0:255],word;
    integer original_fd,history_fd,output_fd,loaded=0,write_pos=0,n;
    wire [3:0] tag_addr;
    wire [7:0] addr;
    wire busy,done,pending,parity,rejected,completed;
    wire start=!trst && !live_pause && !busy && !done && loaded<=9;
    task load;
        integer j,at;
        begin
            loaded=loaded+1;
            if(loaded<=9)begin
                n=$fread(raw,original_fd);
                if(n!=1402)$fatal(1,"short source packet");
                for(j=0;j<12;j=j+1)begin
                    at=50+4*j;
                    tags[j]={raw[at],raw[at+1],raw[at+2],raw[at+3]};
                end
                for(j=0;j<256;j=j+1)begin
                    at=114+5*j;
                    words[j]={raw[at+4],raw[at+3],raw[at+2],raw[at+1],raw[at]};
                end
            end
        end
    endtask
    always @(negedge tx)if(!trst && done)load();
    always @(posedge tx)begin
        tag_word<=tag_addr<12 ? tags[tag_addr] : 0;
        word<=words[addr];
    end
    olx1_sender_v20 #(.ALLOW_OLX1(1'b1),.SRC_MAC(SRC),.DST_MAC(DST),
         .SRC_IP(32'hc0000201),.DST_IP(32'hc0000202)) sender(
        .tx(tx),.trst(trst),.start(start),.tail(128'd0),.tag_addr(tag_addr),
        .tag_word(tag_word),.addr(addr),.word(word),.busy(busy),.done(done),
        .en(live_en),.data(live_octet),.negotiated(repair_enabled),.abort(abort),
        .tx_pause(live_pause),.pending(pending),.parity(parity),
        .rejected(rejected),.completed(completed));
    wire ready,rx_fault,tx_fault;
    wire [31:0] packets;
    wire valid=write_pos<1348;
    always @(posedge clk)if(!trst && ready && valid)write_pos<=write_pos+1;
    ohx1_tx_v20 #(.SRC_MAC(SRC),.DST_MAC(DST),
         .SRC_IP(32'hc0000201),.DST_IP(32'hc0000202)) history(
        .clk(clk),.rst(trst),.abort(abort),.valid(valid),
        .sop(write_pos==0),.eop(write_pos==1347),.value(first_history[write_pos+50]),
        .ready(ready),.rx_fault(rx_fault),.tx(tx),.trst(trst),.link(1'b1),
        .tx_pause(still_pause),.tx_en(still_en),.octet(still_octet),
        .tx_fault(tx_fault),.packets(packets));
    integer cycle=0,live_grant=0,history_grant=0,bytes_sent=0,gap=99,shortest=999;
    reg was_live=0,was_history=0;
    initial begin
        original_fd=$fopen("live.bin","rb");
        history_fd=$fopen("history.bin","rb");
        output_fd=$fopen("grants.bin","wb");
        if(!original_fd || !history_fd || !output_fd)$fatal(1,"grant input");
        n=$fread(first_history,history_fd);
        if(n!=1402)$fatal(1,"short history");
        load();
        repeat(8)@(negedge tx);trst=0;
    end
    always @(posedge tx)if(!trst)begin
        cycle=cycle+1;
        if(cycle>18000 || fault || cut_packets || rejected || pending || parity ||
           completed || rx_fault || tx_fault)$fatal(1,"grant failure at %0d",cycle);
        if(start)live_grant=cycle;
        if(!still_pause)history_grant=cycle;
        if(live_en && !was_live && cycle-live_grant!=4)$fatal(1,"LIVE response");
        if(still_en && !was_history && cycle-history_grant!=2)$fatal(1,"history response");
        if(live_en && !live_pause || still_en && !still_pause)$fatal(1,"grant not pulsed");
        was_live=live_en;was_history=still_en;
        if(tx_en)begin
            if(gap!=0 && bytes_sent!=0)begin
                if(gap<12)$fatal(1,"short grant IFG");
                if(gap<shortest)shortest=gap;
            end
            bytes_sent=bytes_sent+1;gap=0;
            $fwrite(output_fd,"%c",octet);
        end else gap=gap+1;
        if(packets==1 && gap>=12)begin
            if(live_packets!=9 || still_packets!=1 || credit!=0 || frame_stills!=1 ||
               bytes_sent!=14020 || loaded!=10 || write_pos!=1348)
                $fatal(1,"real queue accounting");
            $fclose(output_fd);$fclose(original_fd);$fclose(history_fd);
            $display("PASS actual olx1_sender + ohx1_tx: response=4/2 clocks, gap_min=%0d",shortest);
            $finish;
        end
    end
endmodule
