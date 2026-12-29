// First and last OSH4 traverse the real MAC/tap. Intermediate originals
// can drive the same RAM pipeline at one word/clock for a short simulation.
module tb_olx1;
    reg tx=0,trst=1,enable=0,abort=0,start=0,stall=0;
    always #4 tx=~tx;
    reg [383:0] header;
    reg [127:0] tail;
    reg [39:0] ram[0:255];
    wire [3:0] tag_addr;
    wire [7:0] addr;
    reg [31:0] tag_word;
    reg [39:0] word;
    always @(posedge tx)begin
        tag_word<=tag_addr<12 ? header[383-32*tag_addr-:32] : 0;
        word<=ram[addr];
    end
    wire busy,done,en,parity,hold,request,parity_done,completed,rejected;
    wire [7:0] data,index;
    wire [31:0] parity_tag;
    wire [39:0] parity_word;
    wire [127:0] proof,original_tail;
    wire [383:0] observed;
    wire begin_packet,valid,retire,cut;
    olx1_mac_v20 #(.SRC_MAC(48'h0200000a0b0c),.DST_MAC(48'h0200000d0e0f),
        .SRC_IP(32'hc0000201),.DST_IP(32'hc0000202)) path(
        .tx(tx),.trst(trst),.start(start),.tail(tail),.tag_addr(tag_addr),
        .tag_word(tag_word),.addr(addr),.word(word),.busy(busy),.done(done),
        .en(en),.data(data),.enable(enable),.abort(abort),
        .tx_pause(stall || (parity && en)),
        .begin_packet(begin_packet),.valid(valid),.retire(retire),.cut(cut),
        .header(observed),.original_tail(original_tail),.index(index),
        .hold(hold),.request(request),.parity_tag(parity_tag),
        .parity_word(parity_word),.proof(proof),.parity_done(parity_done),.parity(parity));

    reg fast=1,open_i=0,valid_i=0,retire_i=0;
    reg [7:0] address_i;
    reg [39:0] data_i;
    wire open_s=fast ? open_i : begin_packet;
    wire beat_s=fast ? valid_i : valid;
    wire retire_s=fast ? retire_i : retire;
    wire [383:0] tag_s=fast ? header : observed;
    wire [127:0] tail_s=fast ? tail : original_tail;
    wire [7:0] addr_s=fast ? address_i : index;
    wire [39:0] data_s=fast ? data_i : word;
    olx1_store_v20 store(
        .tx(tx),.trst(trst),.enable(enable),.abort(cut),
        .begin_packet(open_s),.valid(beat_s),.retire(retire_s),
        .header(tag_s),.tail(tail_s),.index(addr_s),.payload(data_s),
        .hold(hold),.request(request),.rejected(rejected),.completed(completed),
        .tag_addr(tag_addr),.tag_word(parity_tag),.addr(addr),.word(parity_word),
        .proof(proof),.parity_done(parity_done));

    // Same complete traffic, with only the terminal exposure CRC changed.
    // The bad proof must be rejected exactly at seal and never issue a MAC request.
    wire bad_request,bad_reject;
    wire [127:0] bad_tail=tag_s[319:304]==1799 ? tail_s ^ (128'd1<<96) : tail_s;
    olx1_store_v20 negative(
        .tx(tx),.trst(trst),.enable(enable),.abort(cut),
        .begin_packet(open_s),.valid(beat_s),.retire(retire_s),
        .header(tag_s),.tail(bad_tail),.index(addr_s),.payload(data_s),
        .request(bad_request),.rejected(bad_reject),
        .tag_addr(4'd0),.addr(8'd0),.parity_done(1'b0));

    function [383:0] make_tag(input [31:0] seq,input [15:0] packet);
        make_tag={32'h4f534834,seq,packet,16'd1800,16'd1280,16'd720,
            32'h08090a0b,32'd20,64'habcdef1256fedc00+{32'd0,seq},
            32'h12345678,-32'sd19,16'd864,16'd863,
            7'd2,packet==1799,8'd6,8'd20,8'd1};
    endfunction

    task put_header(input [31:0] seq,input [15:0] packet);
        begin
            header=make_tag(seq,packet);
            open_i=1;
            @(negedge tx);
            open_i=0;
        end
    endtask
    task put_word(input [7:0] a,input [39:0] v,input last);
        begin
            address_i=a;data_i=v;valid_i=1;retire_i=last;
            @(negedge tx);
            valid_i=0;retire_i=0;
        end
    endtask
    task expect_cut;
        begin
            if(!rejected || request || hold)$fatal(1,"bad segment not rejected");
            @(negedge tx);
        end
    endtask
    task original;
        begin
            if(busy)$fatal(1,"original launched during parity");
            fast=0;
            start=1;
            @(negedge tx);
            start=0;
            while(!done)@(negedge tx);
            @(negedge tx);
        end
    endtask

    integer input_fd,out_fd,read_n,p,j,full;
    integer cycles=0,words=0,headers=0,retired=0,negative_cuts=0;
    integer bytes_out=0,parities=0,originals=0,pops=0,idle=99;
    reg checking=0;
    reg [31:0] frame_crc,invalid,excluded;
    always @(posedge tx)begin
        cycles=cycles+1;
        if(cycles>3000000)$fatal(1,"timeout");
        if(!trst && bad_request)$fatal(1,"bad certificate authorized parity");
        if(!trst && !checking && (request || parity))$fatal(1,"stale output");
        if(checking)begin
            if(cut || rejected)$fatal(1,"good frame rejected at %0d/%0d",headers,words);
            if(open_s)begin
                if(tag_s!==make_tag(32'd811,headers) || tail_s!==tail)
                    $fatal(1,"synchronous header mismatch");
                headers=headers+1;
            end
            if(beat_s)begin
                if(addr_s!==words[7:0] || data_s!==ram[words[7:0]])
                    $fatal(1,"RAM tap mismatch at %0d",words);
                words=words+1;
            end
            if(retire_s)retired=retired+1;
            if(request && (retired!=1800 || words!=460800))$fatal(1,"early parity");
            if(bad_reject)begin
                if(!request || words!=460800)$fatal(1,"wrong negative rejection point");
                negative_cuts=negative_cuts+1;
            end
        end
        if(!trst && done)begin
            if(parity)$fatal(1,"parity popped an original");
            pops=pops+1;
        end
        if(!trst && en)begin
            if(bytes_out==0 && idle<12)$fatal(1,"short IFG");
            if(parity && (!request || stall))$fatal(1,"ungranted parity");
            bytes_out=bytes_out+1;
            idle=0;
            $fwrite(out_fd,"%c",data);
        end else begin
            idle=idle+1;
            if(bytes_out!=0)begin
                if(bytes_out!=1402)$fatal(1,"short GMII packet");
                if(parity)parities=parities+1;
                else originals=originals+1;
                bytes_out=0;
            end
        end
    end

    initial begin
        if(!$value$plusargs("CRC=%h",frame_crc) ||
           !$value$plusargs("INVALID=%d",invalid) ||
           !$value$plusargs("EXCLUDED=%d",excluded))$fatal(1,"missing certificate");
        full=$test$plusargs("FULL");
        input_fd=$fopen("words.bin","rb");
        out_fd=$fopen("gmii.bin","wb");
        if(!input_fd || !out_fd)$fatal(1,"file open");
        read_n=$fread(ram,input_fd);
        if(read_n!=1280)$fatal(1,"first packet");
        tail=0;
        repeat(3)@(negedge tx);
        trst=0;
        // With no negotiated extension the old GMII packet passes unchanged.
        header=make_tag(32'd1,0);
        original();
        if(hold || rejected || parity || pops!=1)$fatal(1,"disabled path");
        fast=1;enable=1;

        put_header(2,0);
        for(j=0;j<79;j=j+1)put_word(j,40'hf100000000,0);
        abort=1;@(negedge tx);abort=0;expect_cut();
        put_header(2,1);expect_cut();
        put_header(3,0);put_word(0,0,0);put_word(2,0,0);expect_cut();
        put_header(4,0);put_word(0,0,1);expect_cut();
        put_header(5,0);put_word(0,40'd6145,0);expect_cut();
        put_header(6,0);
        for(j=0;j<256;j=j+1)put_word(j,40'hb700000000,j==255);
        put_header(7,1);expect_cut();
        put_header(8,0);
        for(j=0;j<256;j=j+1)put_word(j,40'h6300000000,j==255);
        header=make_tag(8,1);
        header[128]=~header[128];
        open_i=1;@(negedge tx);open_i=0;expect_cut();
        put_header(9,0);put_word(0,0,0);
        enable=0;@(negedge tx);enable=1;expect_cut();
        put_header(10,0);put_word(0,40'hd200000000,0);
        trst=1;repeat(2)@(negedge tx);trst=0;
        // Dirty a complete column again after reset. The first sweep of
        // frame 811 must overwrite it even without a clearing interval.
        put_header(11,0);
        for(j=0;j<256;j=j+1)put_word(j,40'hea00000000,j==255);
        abort=1;@(negedge tx);abort=0;expect_cut();
        checking=1;
        for(p=0;p<1800;p=p+1)begin
            if(p!=0)begin
                read_n=$fread(ram,input_fd);
                if(read_n!=1280)$fatal(1,"short stimulus");
            end
            header=make_tag(32'd811,p);
            if(p==1799)tail={frame_crc,invalid,excluded,32'd647333};
            if(full || p==0 || p==1799)original();
            else begin
                fast=1;
                put_header(811,p);
                for(j=0;j<256;j=j+1)begin
                    if(j==69 && p%13==0)@(negedge tx);
                    put_word(j,ram[j],j==255);
                end
            end
        end
        stall=1;
        repeat(8)begin
            @(negedge tx);
            if(!busy || !request || parity || en)$fatal(1,"hold/pause broken");
        end
        stall=0;
        while(!completed)@(negedge tx);
        repeat(12)@(negedge tx);
        if(words!=460800 || headers!=1800 || retired!=1800 ||
           parities!=30 || pops!=originals || originals!=(full ? 1801 : 3) ||
           negative_cuts!=1 || hold || busy || parity || en)$fatal(1,"wrong totals");
        $fclose(input_fd);$fclose(out_fd);
        $display("PASS words=%0d originals_GMII=%0d OLX1=%0d bad_crc=1 abort/reset/index/count/code/exposure/disable/pause",words,originals,parities);
        $finish;
    end
endmodule
