// Recorded synthetic wire bytes, including preamble, UDP CRC and FCS.
// A launch pulse is sampled once. The source never stalls within a frame.
module mux_stream #(parameter FILE_NAME="live.bin", DELAY=4)(
    input wire tx,trst,pause,offer,
    output reg en,output reg [7:0] octet
);
    reg [7:0] bytes[0:1401];
    integer fd,remaining,position,n;
    initial begin
        fd=$fopen(FILE_NAME,"rb");
        if(!fd)$fatal(1,"stream file");
    end
    always @(posedge tx)begin
        if(trst)begin en<=0;remaining<=0;position<=0;octet<=0;end
        else if(!pause && offer)begin
            if(en || remaining!=0)$fatal(1,"overlapping grant");
            n=$fread(bytes,fd);
            if(n!=1402)$fatal(1,"unexpected grant beyond stimulus");
            remaining<=DELAY-1;
        end else if(remaining>1)remaining<=remaining-1;
        else if(remaining==1)begin
            remaining<=0;en<=1;octet<=bytes[0];position<=1;
        end else if(en)begin
            if(position==1402)en<=0;
            else begin octet<=bytes[position];position<=position+1;end
        end
    end
endmodule

module tb_mux;
    reg tx=0,trst=1;
    always #4 tx=~tx;
    wire live_en,still_en,live_pause,still_pause,tx_en,fault;
    wire [7:0] live_octet,still_octet,octet,frame_stills;
    wire [31:0] live_packets,still_packets,parity_packets,cut_packets,frames;
    wire [1:0] credit;
    wire repair_enabled=1,abort=0;
    olx1_mux_v20 dut(.*);

    // Withhold history past the third earned grant. Then keep the final
    // two grants in reserve through the terminal and into the OLX1 train.
    wire offer_h=live_packets>=35 &&
        (frame_stills<190 || (frame_stills==190 && parity_packets>=1) ||
         (frame_stills==191 && parity_packets>=20) || frame_stills==192);
    mux_stream live(tx,trst,live_pause,live_packets<1809,live_en,live_octet);
    mux_stream #(.FILE_NAME("history.bin"),.DELAY(2)) replay(
        tx,trst,still_pause,offer_h,still_en,still_octet);

    // Feed a second receiver the same complete trace but a different
    // CRC-valid OLX1 certificate on P[1]. No internal state is forced.
    wire mirror_fault,mirror_live,mirror_still,mirror_en;
    wire [31:0] mirror_parities,mirror_cuts;
    reg [7:0] other[0:1401];
    integer at=0;
    wire corrupt=live_packets==1800 && parity_packets==1 && live_en;
    wire [7:0] changed=corrupt ? other[at] : live_octet;
    olx1_mux_v20 negative(.tx(tx),.trst(trst),.abort(abort),.repair_enabled(repair_enabled),
        .live_en(live_en),.still_en(still_en),.live_octet(changed),.still_octet(still_octet),
        .live_pause(mirror_live),.still_pause(mirror_still),.tx_en(mirror_en),
        .fault(mirror_fault),.parity_packets(mirror_parities),.cut_packets(mirror_cuts));

    integer fd,alt,n,cycle=0,packets=0,position=0,first=0,quiet=99,shortest=9999;
    reg [95:0] head;
    reg [8:0] before_mux=0,expected_out=0;
    initial begin
        fd=$fopen("trace.txt","w");
        alt=$fopen("different.bin","rb");
        if(!fd || !alt)$fatal(1,"trace");
        n=$fread(other,alt);
        $fclose(alt);
        if(n!=1402)$fatal(1,"negative fixture");
        repeat(4)@(negedge tx);trst=0;
    end
    always @(posedge tx)if(!trst)begin
        cycle=cycle+1;
        if(cycle>3000000 || fault || cut_packets || credit>2 || frame_stills>192 ||
           (!live_pause && !still_pause) || (!still_pause && frame_stills==192))
            $fatal(1,"mux fault at %0d/%0d/%0d",live_packets,parity_packets,still_packets);
        if(corrupt)at<=at+1;
        if(!mirror_fault && (mirror_live!=live_pause || mirror_still!=still_pause))
            $fatal(1,"premature divergence");
        if(mirror_fault && (mirror_cuts!=1 || mirror_parities!=1 ||
                            mirror_en || !mirror_live || !mirror_still))
            $fatal(1,"wrong certificate rejection point");
        if(parity_packets>=2 && !mirror_fault)$fatal(1,"changed certificate accepted");
        if({tx_en,tx_en ? octet : 8'd0}!==expected_out)$fatal(1,"wire byte dropped/changed");
        expected_out=before_mux;
        before_mux={live_en || still_en,live_en ? live_octet : (still_en ? still_octet : 8'd0)};
        if(tx_en)begin
            if(position==0)begin
                if(packets>0 && quiet<12)$fatal(1,"short IFG");
                if(packets>0 && quiet<shortest)shortest=quiet;
                first=cycle;
            end
            quiet=0;
            if(position>=50 && position<=61)head={head[87:0],octet};
            position=position+1;
        end else begin
            quiet=quiet+1;
            if(position!=0)begin
                if(position!=1402)$fatal(1,"packet cut");
                $fdisplay(fd,"%08x %0d %0d %0d %0d %0d %0d",head[95:64],head[63:32],
                          head[31:16],first,credit,frame_stills,frames);
                position=0;
                packets=packets+1;
            end
        end
        if(packets==2032)begin
            if(live_packets!=1809 || parity_packets!=30 || still_packets!=193 ||
               frame_stills!=1 || frames!=1 || credit!=0 || !mirror_fault)
                $fatal(1,"wrong accounting");
            $fclose(fd);
            $display("PASS LIVE=%0d OLX1=%0d OHX1=%0d gap_min=%0d bad_proof=1",
                     live_packets,parity_packets,still_packets,shortest);
            $finish;
        end
    end
endmodule

module tb_mux_reject;
    reg tx=0,trst=1,abort=0,repair_enabled=1;
    always #4 tx=~tx;
    reg live_en=0,still_en=0;
    reg [7:0] live_octet=0,still_octet=0;
    wire live_pause,still_pause,tx_en,fault;
    wire [7:0] octet,frame_stills;
    wire [1:0] credit;
    wire [31:0] live_packets,still_packets,parity_packets,cut_packets,frames;
    olx1_mux_v20 dut(.*);
    integer fd,n,i,position=0,tries=0,cycles=0;
    reg [7:0] packet[0:1401];
    always @(posedge tx)begin
        cycles=cycles+1;
        if(cycles>80000)$fatal(1,"negative timeout");
        if(trst)position=0;
        else if(tx_en)position=position+1;
        else position=0;
        if(position==1402 && live_packets==0)$fatal(1,"bad packet kept a whole FCS");
    end
    task reset_case;
        begin
            trst=1;abort=0;repair_enabled=1;live_en=0;still_en=0;
            repeat(3)@(negedge tx);trst=0;
            @(negedge tx);
        end
    endtask
    task drive(input integer source,input integer size,input integer delay);
        integer k;
        begin
            n=$fread(packet,fd);
            if(n!=1402)$fatal(1,"incomplete rejection case");
            while(source==1 ? still_pause : live_pause)@(negedge tx);
            repeat(delay)@(negedge tx);
            for(k=0;k<size;k=k+1)begin
                live_en=source!=1;
                still_en=source!=0;
                live_octet=packet[k<1402 ? k : 0];
                still_octet=live_octet;
                @(negedge tx);
            end
            live_en=0;still_en=0;
            @(negedge tx);
        end
    endtask
    task refused(input integer earlier);
        begin
            repeat(4)begin
                @(negedge tx);
                if(!fault || !live_pause || !still_pause || tx_en || cut_packets!=1 ||
                   live_packets!=earlier || still_packets || parity_packets || frames)
                    $fatal(1,"case %0d not rejected",tries);
            end
            tries=tries+1;
        end
    endtask
    initial begin
        fd=$fopen("invalid.bin","rb");
        if(!fd)$fatal(1,"invalid cases file");
        // Unexpected OLX1, OHX1 on LIVE, wrong magic, wrong flags, bad ordinal.
        for(i=0;i<5;i=i+1)begin
            reset_case();drive(0,1402,4);refused(0);
        end
        reset_case();drive(0,1401,4);refused(0);
        reset_case();drive(0,1403,4);refused(0);
        reset_case();drive(2,1402,4);refused(0);
        reset_case();drive(0,1402,5);refused(0);
        reset_case();drive(0,1402,4);drive(0,1402,4);refused(1);
        reset_case();drive(0,1402,4);repair_enabled=0;refused(1);
        reset_case();drive(0,1402,4);abort=1;refused(1);
        // A valid LIVE record is still wrong on an earned history grant.
        reset_case();
        for(i=0;i<9;i=i+1)drive(0,1402,4);
        drive(1,1402,2);refused(9);
        $fclose(fd);
        $display("PASS %0d sticky cuts including wrong type, truncation, overrun and late grant",tries);
        $finish;
    end
endmodule
