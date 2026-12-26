`timescale 1ps/1ps
// A bounded old/new miter. Both sides use the real OSR3 codec, CRC, XYZ and MAC.
// Prefix state is explicitly seeded for terminal tests. This does not replace
// the independently required, unseeded 307200-pixel transaction.
module bank42_equiv;
    `include "binding.vh"
    reg clk=0,tx=0,run_tx=1;
    always #18519 clk=!clk;
    initial begin #2;forever #4000 if(run_tx)tx=!tx;end
    reg rst=1,trst=1,link=1,admit=0,accept=0,cancel=0,valid=0,sof=0,eol=0;
    reg [31:0] fid=0;
    reg signed [15:0] skew=0;
    reg [55:0] pixel=0,source[0:N-1];
    reg [511:0] cert=~CERT;
    wire [2:0] old_state,new_state;
    wire [95:0] old_totals,new_totals;
    wire old_en,new_en;
    wire [7:0] old_byte,new_byte;
    wire [5:0] occupancy=bank.wp-bank.rp;
    osr3_queue_reference #(.CAL_ID(CAL),.SWAP(1),.PREFIX(PFX),.STEP(STEP),
        .ORIGIN_X(OX),.ORIGIN_Y(OY),.F_B(FB)) flat(
        clk,rst,admit,accept,cancel,fid,skew,valid,sof,eol,pixel,cert,
        old_state[2],old_state[1],old_state[0],old_totals[95:64],old_totals[63:32],
        old_totals[31:0],tx,trst,link,old_en,old_byte);
    osr3_queue_v19 #(.CAL_ID(CAL),.SWAP(1),.PREFIX(PFX),.STEP(STEP),
        .ORIGIN_X(OX),.ORIGIN_Y(OY),.F_B(FB)) bank(
        clk,rst,admit,accept,cancel,fid,skew,valid,sof,eol,pixel,cert,
        new_state[2],new_state[1],new_state[0],new_totals[95:64],new_totals[63:32],
        new_totals[31:0],tx,trst,link,new_en,new_byte);
    integer writes=0,clks=0,txs=0,starts=0,drains=0,overlap=0,gaps=0;
    integer w127=0,w128=0,w143=0,r127=0,r128=0,r143=0,tail95=0,probe_hi=0;
    integer packets=0,bytes=0,first=0,wirefile,slotfile,slot,idx;
    reg [31:0] seen127=0,seen128=0,seen143=0;
    reg [4:0] ws;
    reg [7:0] wa;
    reg [71:0] data_written;
    reg [15:0] rng=16'hcb45;
    reg [71:0] next_word;
    reg [7:0] sampled;
    always @(posedge clk)if(!rst)begin
        clks=clks+1;
        if({old_state,old_totals,flat.wp,flat.wg,flat.rs1,flat.rs2,flat.full,
            flat.index,flat.addr,flat.odd,flat.push,flat.emit,flat.commit,flat.crc,
            flat.x,flat.y,flat.id,flat.skew,flat.terminal} !==
           {new_state,new_totals,bank.wp,bank.wg,bank.rs1,bank.rs2,bank.full,
            bank.index,bank.addr,bank.odd,bank.push,bank.emit,bank.commit,bank.crc,
            bank.x,bank.y,bank.id,bank.skew,bank.terminal})
            $fatal(1,"write-domain divergence %0d",clks);
        if(occupancy>32 || bank.addr>143 || (bank.own_tail && bank.addr>95))
            $fatal(1,"write range");
        if(bank.push && bank.odd)begin
            ws=bank.wslot;wa=bank.addr;data_written={bank.encoded,bank.even_word};
            writes=writes+1;
            if(wa==127)w127=w127+1;
            if(wa==128)w128=w128+1;
            if(wa==143)w143=w143+1;
            if(bank.busy)begin
                overlap=overlap+1;
                if(ws==bank.rslot)$fatal(1,"simultaneous ownership");
            end
            #1;
            if(flat.payload[144*ws+wa]!==data_written ||
               (wa<128 ? bank.payload0[128*ws+wa] : bank.payload1[16*ws+wa-128])!==data_written)
                $fatal(1,"write mismatch slot=%0d pair=%0d",ws,wa);
        end
    end
    always @(posedge tx)if(!trst)begin
        txs=txs+1;
        if({flat.rp,flat.rg,flat.ws1,flat.ws2,flat.empty,flat.issue,flat.send,
            flat.can_send,flat.pacing_drain,flat.armed,flat.sequence_ok,flat.expected,
            flat.meta,flat.rd,flat.datum,flat.busy,flat.done,flat.mac_fault,flat.wire_valid,
            flat.cert1,flat.cert2,old_en,old_byte} !==
           {bank.rp,bank.rg,bank.ws1,bank.ws2,bank.empty,bank.issue,bank.send,
            bank.can_send,bank.pacing_drain,bank.armed,bank.sequence_ok,bank.expected,
            bank.meta,bank.rd,bank.datum,bank.busy,bank.done,bank.mac_fault,bank.wire_valid,
            bank.cert1,bank.cert2,new_en,new_byte})
            $fatal(1,"TX-domain divergence %0d",txs);
        if(bank.mac_fault || occupancy>32 || bank.rd>143 ||
            (bank.busy && bank.mac.last_packet && bank.rd>95))$fatal(1,"read range or MAC fault");
        if(bank.start)begin
            starts=starts+1;
            if(bank.pacing_drain)drains=drains+1;
        end
        if(bank.busy)begin
            if(bank.empty || ^bank.datum===1'bx)$fatal(1,"unowned read");
            if(bank.mac.xyz_rd && bank.rd[7])probe_hi=probe_hi+1;
            if(bank.mac.payload.busy && bank.mac.payload.pixels && bank.mac.payload.phase==0)begin
                case(bank.rd)
                    95: if(bank.mac.last_packet)tail95=tail95+1;
                    127: begin r127=r127+1;seen127[bank.rslot]=1;end
                    128: begin r128=r128+1;seen128[bank.rslot]=1;end
                    143: begin r143=r143+1;seen143[bank.rslot]=1;end
                endcase
            end
        end
        if(new_en)begin
            if(^new_byte===1'bx)$fatal(1,"unknown byte");
            if(bytes==0)first=txs;
            bytes=bytes+1;
            $fwrite(wirefile,"%c",new_byte);
        end else if(bytes!=0)begin
            $fdisplay(slotfile,"%0d %0d",first,bytes);
            bytes=0;packets=packets+1;
        end
        sampled=bank.rd;
        next_word=flat.payload[144*bank.rslot+sampled];
        #1;
        if(bank.hi_q!==sampled[7] || bank.datum!==next_word || flat.datum!==next_word)
            $fatal(1,"RAM latency at %0d",sampled);
    end

    task enter_frame(input [31:0] number,input signed [15:0] shift,input bad);
        begin
            fid=number;skew=shift;admit=1;@(negedge clk);admit=0;
            if(new_state!=={2'b10,bad})$fatal(1,"admission %x",fid);
        end
    endtask
    task release_frame(input take);
        begin
            accept=take;cancel=!take;@(negedge clk);accept=0;cancel=0;
            if(new_state!==0)$fatal(1,"release");
        end
    endtask
    task send_words(input integer start,input integer n,input integer origin);
        integer i;
        begin
            for(i=0;i<n;i=i+1)begin
                rng={rng[14:0],rng[15]^rng[13]^rng[12]^rng[10]};
                if(!rng[2:0])begin
                    gaps=gaps+1;
                    repeat(1+rng[4:3])@(negedge clk);
                end
                pixel=source[start+i];sof=(origin+i==0);eol=(origin+i)%640==639;valid=1;
                @(negedge clk);valid=0;sof=0;eol=0;
                if(bank.failed)$fatal(1,"unexpected reject %0d %0d",fid,i);
            end
        end
    endtask
    task poison(input [55:0] word,input first_word,last_word);
        begin
            pixel=word;sof=first_word;eol=last_word;valid=1;
            @(negedge clk);valid=0;sof=0;eol=0;
            if(!bank.failed)$fatal(1,"bad request admitted");
            release_frame(0);
        end
    endtask
    task drain;
        begin
            while(occupancy!=0 || bank.busy || bank.issue || bank.done || !bank.empty)
                @(negedge tx);
            repeat(7)@(negedge clk);
            if(!bank.armed || !bank.empty || bank.full)$fatal(1,"rearm");
        end
    endtask
    initial begin #3000000000;$fatal(1,"miter watchdog");end
    initial begin
        $readmemh("source.hex",source);
        wirefile=$fopen("wire.bin","wb");slotfile=$fopen("slots.txt","w");
        if(!wirefile || !slotfile)$fatal(1,"output");
        repeat(5)@(negedge clk);rst=0;
        repeat(3)@(negedge tx);trst=0;
        repeat(5)@(negedge clk);
        enter_frame(32'hffffffe0,2,1);release_frame(0);
        enter_frame(32'hffffffe0,0,1);release_frame(0);
        enter_frame(32'hffffffdf,0,1);release_frame(0);
        enter_frame(32'hffffffe1,0,0);poison({8'd0,16'd6144,32'd0},1,0);
        enter_frame(32'hffffffe2,0,0);send_words(7,257,0);poison({8'd1,16'd99,32'd0},0,0);
        enter_frame(32'hffffffe3,0,0);poison(0,0,0);
        enter_frame(32'hffffffe4,0,0);poison(0,1,1);
        enter_frame(32'hffffffe5,0,0);send_words(17,287,0);
        valid=1;release_frame(0);valid=0;
        enter_frame(32'hffffffe6,0,0);send_words(24,255,0);release_frame(1);
        enter_frame(32'hffffffe7,0,0);
        bank.index=1066;flat.index=1066;bank.x=448;flat.x=448;bank.y=479;flat.y=479;
        send_words(33,192,307008);
        repeat(6)@(negedge clk);
        if(!bank.complete || bank.wp!=0)$fatal(1,"unaccepted terminal visible");
        release_frame(0);
        if(new_totals!=={32'd0,32'd10,32'd0} || bank.wp!=0 || starts)$fatal(1,"bad requests");

        // Stop TX, fill the actual 32-slot FIFO, inspect all 4608 resident
        // pairs and reject one more write without aliasing a published slot.
        @(negedge tx);#1;run_tx=0;@(negedge clk);
        enter_frame(32'hfffffffd,1,0);send_words(0,32*288,0);
        if(!bank.full || occupancy!=32)$fatal(1,"capacity");
        poison(source[0],0,0);
        for(slot=0;slot<32;slot=slot+1)begin
            for(idx=0;idx<144;idx=idx+1)begin
                if(^flat.payload[144*slot+idx]===1'bx ||
                   flat.payload[144*slot+idx] !== (idx<128 ? bank.payload0[128*slot+idx] :
                                                             bank.payload1[16*slot+idx-128]))
                    $fatal(1,"resident pair %0d %0d",slot,idx);
            end
        end
        if(new_totals!=={32'd0,32'd11,32'd1})$fatal(1,"full count");
        run_tx=1;
        while(occupancy>22)@(negedge clk);
        repeat(4)@(negedge clk);
        enter_frame(32'hfffffffe,-1,0);send_words(32*288,3*288+257,0);release_frame(0);
        enter_frame(32'hffffffff,-1,0);send_words(35*288,2*288+1,0);release_frame(1);
        drain;
        if(packets!=37 || {seen127,seen128,seen143}!=={96{1'b1}})$fatal(1,"wrap");

        // Simulate a terminal preceded by an accepted packet zero. Advance
        // both machines over ordinals 1..1064, seeding only the ordinal and
        // raster position. The rolling CRC covers the exact 768 inputs.
        enter_frame(0,0,0);send_words(37*288,288,0);drain;
        if(!bank.sequence_ok || bank.expected!=1 || !bank.active)$fatal(1,"prefix");
        bank.index=1065;flat.index=1065;bank.x=160;flat.x=160;bank.y=479;flat.y=479;
        bank.expected=1065;flat.expected=1065;
        send_words(38*288,480,306720);
        repeat(9)@(negedge clk);
        if(!bank.complete || bank.wp!=39 || bank.commits!=0)$fatal(1,"terminal held");
        cert=CERT;release_frame(1);cert=~CERT;
        enter_frame(1,1,0);send_words(40*288,288,0);release_frame(0);drain;
        if(packets!=41 || new_totals!=={32'd1,32'd14,32'd1})$fatal(1,"terminal overlap");

        // Cut GMII mid-packet. No later ordinal can be sent before an
        // empty queue and an independently authorized leading packet.
        fork
            begin
                enter_frame(2,-1,0);send_words(41*288,576,0);release_frame(0);
            end
            begin
                wait(bytes==203);@(negedge tx);link=0;
                repeat(9)@(negedge tx);link=1;
            end
        join
        drain;
        if(packets!=42)$fatal(1,"disconnect suppression");
        enter_frame(3,1,0);send_words(43*288,288,0);release_frame(0);drain;
        if(packets!=43 || starts!=44 || new_totals!=={32'd1,32'd16,32'd1} ||
           r127!=43 || r128!=43 || r143!=43 || tail95!=1 || !drains ||
           !overlap || !probe_hi || !gaps)$fatal(1,"coverage");
        $fclose(wirefile);$fclose(slotfile);
        $display("BANK42 %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
            clks,txs,starts,packets,drains,writes,w127,w128,w143,r127,r128,r143,tail95,probe_hi,overlap,gaps);
        $finish;
    end
endmodule
