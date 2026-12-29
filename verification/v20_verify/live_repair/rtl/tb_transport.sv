// Replay separate 720p-core output at the 54:125 clock ratio, with no
// permission to stall or smooth out the core's final long drain burst.
module tb_transport;
    reg clk=0,tx=0,rst=1,trst=1,link=0,negotiated=1,cancel=0;
    always #125 clk=~clk;
    initial begin #2;forever #54 tx=~tx;end
    reg m_valid=0,m_sof=0,m_eol=0,m_commit=0;
    reg [55:0] m_pixel=0;
    reg h_valid=0,h_sop=0,h_eop=0;
    reg [7:0] h_byte=0;
    wire m_ready,h_ready,tx_en,fault,pending,completed,enabled;
    wire [7:0] octet;
    wire [31:0] live,still,parity,cut,frames,commits,rejects,discards;
    wire [4:0] peak;
    olx1_transport_v20 #(
        .SRC_MAC(48'h0200000a0b0c),.DST_MAC(48'h0200000d0e0f),
        .SRC_IP(32'hc0000201),.DST_IP(32'hc0000202),.ALLOW_OLX1(1'b1)
    ) dut(
        .clk(clk),.rst(rst),.tx(tx),.trst(trst),.link(link),.negotiated(negotiated),.cancel(cancel),
        .m_valid(m_valid),.m_sof(m_sof),.m_eol(m_eol),.m_commit(m_commit),.m_abort(1'b0),
        .m_ready(m_ready),.input_enabled(enabled),.m_pixel(m_pixel),.m_frame_id(32'd811),
        .m_calib_id(32'h08090a0b),.m_cfg_epoch(32'd20),.m_session_id(32'h12345678),
        .m_commit_ticks(32'd647136),.m_timestamp(64'habcdef1256fedc00+64'd811),
        .m_dt_cyc(-32'sd19),.m_line_l(16'd864),.m_line_r(16'd863),.m_swap(1'b1),
        .h_valid(h_valid),.h_sop(h_sop),.h_eop(h_eop),.h_abort(1'b0),
        .h_byte(h_byte),.h_ready(h_ready),.tx_en(tx_en),.octet(octet),
        .fault(fault),.live_packets(live),.still_packets(still),.parity_packets(parity),
        .cut_packets(cut),.frames(frames),.live_commits(commits),.live_rejects(rejects),
        .live_discards(discards),.live_peak(peak),.parity_pending(pending),.parity_complete(completed));
    integer pixels,runs,hist,wirefile,small_run,negative;
    integer count=0,t=0,hcount=0,total_history,expect_live;
    integer start_at,run_len,limit,c,rv;
    integer gap=0,ifg_min=100000,ifg_max=0,octets=0,packets=0;
    integer first_tick=-1,last_tick=-1,tx_tick=0,valid_tick=0;
    integer done_count=0,retired=-1;
    reg [63:0] pixel;
    reg took_h=0,go=0;
    always @(posedge clk) if(go)begin
        took_h<=h_valid && h_ready;
        if(m_valid && m_ready!==1'b1)
            $fatal(1,"backpressure t=%0d pixel=%0d peak=%0d",t,count,peak);
        if(rejects!==0)$fatal(1,"reject t=%0d rejects=%0d",t,rejects);
    end
    always @(posedge tx) if(go)begin
        tx_tick=tx_tick+1;
        if(fault!==0 || discards!==0 || cut!==0)
            $fatal(1,"fault t=%0d packets=%0d live=%0d still=%0d parity=%0d bad=%b/%b/%b",
                t,packets,live,still,parity,dut.rejected,dut.tx_bad,dut.rx_bad);
        if(completed)begin done_count=done_count+1;retired=t;end
        if(tx_en===1'b1)begin
            if(^octet===1'bx)$fatal(1,"unknown output");
            if(!octets)begin
                if(packets)begin
                    if(gap<12)$fatal(1,"short IFG");
                    if(gap<ifg_min)ifg_min=gap;
                    if(gap>ifg_max)ifg_max=gap;
                end else first_tick=tx_tick;
            end
            $fwrite(wirefile,"%c",octet);
            octets=octets+1;gap=0;last_tick=tx_tick;valid_tick=t;
        end else begin
            if(tx_en!==0)$fatal(1,"unknown tx_en");
            if(octets)begin
                if(octets!=1402)$fatal(1,"bad length %0d",octets);
                packets=packets+1;octets=0;
            end
            gap=gap+1;
        end
    end
    initial begin
        small_run=$test$plusargs("short");
        negative=0;
        rv=$value$plusargs("fault=%d",negative);
        expect_live=small_run ? 9 : 1800;
        total_history=small_run ? 1 : 192;
        limit=small_run ? 35000 : 1319826;
        pixels=$fopen("pixels.bin","rb");runs=$fopen("runs.txt","r");
        hist=$fopen("history.bin","rb");wirefile=$fopen("wire.bin","wb");
        if(!pixels || !runs || !hist || !wirefile)$fatal(1,"missing fixture");
        rv=$fscanf(runs,"%d %d",start_at,run_len);
        if(rv!=2)$fatal(1,"no runs");
        repeat(10) @(negedge clk);
        rst=0;m_valid=1;m_sof=1;h_valid=1;h_sop=1;
        repeat(515)begin
            @(negedge clk);
            if({enabled,m_ready,h_ready}!==0)$fatal(1,"early handshake");
        end
        if(dut.live.active!==0 || rejects!==0 || peak!==0)$fatal(1,"hidden write");
        m_valid=0;m_sof=0;h_valid=0;h_sop=0;
        @(negedge tx);trst=0;
        repeat(10) @(negedge tx);
        if(enabled!==0)$fatal(1,"start without carrier");
        link=1;
        repeat(15) @(negedge clk);
        if({enabled,m_ready,h_ready}!==3'b111)$fatal(1,"did not arm");
        if(negative)begin
            if(negative==1)begin
                @(negedge tx);cancel=1;
                @(negedge tx);cancel=0;
            end else begin
                for(count=0;count<512;count=count+1)begin
                    m_valid=1;m_sof=count==0;
                    @(negedge clk);
                end
                m_valid=0;m_sof=0;
                repeat(24) @(negedge tx);
                if(tx_en!==1)$fatal(1,"first packet missing");
                if(negative==2)negotiated=0;
                else link=0;
            end
            repeat(20) @(negedge clk);
            m_valid=1;m_sof=1;h_valid=1;h_sop=1;
            repeat(32)begin
                @(negedge clk);
                if(fault!==1 || {enabled,m_ready,h_ready,tx_en}!==0 ||
                   live!==0 || dut.live.m_valid!==0 || dut.history.valid!==0)
                    $fatal(1,"fault did not isolate inputs");
            end
            $display("REJECT %0d PASS",negative);
            $finish;
        end
        go=1;
        for(t=0;t<limit;t=t+1)begin
            if(!h_valid || took_h)begin
                h_valid=hcount<1348*total_history;
                if(h_valid)begin
                    c=$fgetc(hist);
                    if(c<0)$fatal(1,"history ended");
                    h_sop=hcount%1348==0;h_eop=hcount%1348==1347;
                    h_byte=c[7:0];hcount=hcount+1;
                end else begin h_sop=0;h_eop=0;end
            end
            m_commit=t==1294273;
            m_valid=t>=start_at && run_len>0 && count<expect_live*512;
            m_sof=m_valid && count==0;m_eol=m_valid && count%1280==1279;
            if(m_valid)begin
                if($fread(pixel,pixels)!=8 || pixel[7:0]!={7'b0,pixel[15]})
                    $fatal(1,"malformed core record %0d",count);
                m_pixel={pixel[15:8],pixel[23:16],pixel[31:24],pixel[39:32],
                         pixel[47:40],pixel[55:48],pixel[63:56]};
                count=count+1;run_len=run_len-1;
                if(!run_len && count<expect_live*512)begin
                    rv=$fscanf(runs,"%d %d",start_at,run_len);
                    if(rv!=2 || start_at<=t)$fatal(1,"invalid runs");
                end
            end
            @(negedge clk);
        end
        $fclose(wirefile);
        $display("QUEUE pixels=%0d live=%0d parity=%0d history=%0d frames=%0d commits=%0d peak=%0d ifg=%0d..%0d tx_span=%0d final_cycle=%0d complete=%0d spare=%0d",
          count,live,parity,still,frames,commits,peak,ifg_min,ifg_max,last_tick-first_tick+1,
          valid_tick,retired,limit-retired-1);
        if(count!=expect_live*512 || live!==expect_live || still!==total_history ||
            h_valid || octets!=0 || packets!=live+parity+still || peak>=16 || peak==0)
            $fatal(1,"incomplete transfer");
        if(!small_run && (frames!==1 || commits!==1 || done_count!=1 || parity!==30 ||
            pending!==0 || retired<1294273 || dut.live.empty!==1'b1))
            $fatal(1,"not retired by next first pixel");
        $finish;
    end
endmodule
