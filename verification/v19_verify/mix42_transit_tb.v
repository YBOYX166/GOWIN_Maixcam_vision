`timescale 1ns/1ps
// Boundary test only. The unmodified board, meter, CAM control, VTS servo,
// line reader, frame owner, Bank42 queue, CRC, packer and MAC are the DUT.
// Replace PLL/link, measured timing and vision interfaces. Only the header
// of stereo_vision_top is elaborated, with rj_err_flags tied to zero.
// Production transport and camera-control modules have no substitutions.
// Skip startup and the first 1065 packets by setting initial state.
// SCCB response words model a peer, not bit-level open-drain bus timing.
// Observe GMII inside the board before the independent HDMI quiet gate.
module mix42_transit;
    reg clk=0, tx=0, rstn=0;
    always #18.519 clk=~clk;
    always #4 tx=~tx;
    tri1 [2:1] scl,sda;
    tri1 hs,hd,md;
    integer mode=0, ticks=0, group_writes=0, groups=0, readbacks=0;
    integer retries=0, launched=0, committed=0, aborted=0, vts_commands=0;
    integer packets=0, position=0, wire_ticks=0, last_start=-10000;
    integer busy_at_pause=0, blocked=0, i=0;
    reg [7:0] phase=0;
    always @(posedge clk)begin
        phase<=phase==87 ? 0 : phase+1'b1;
        ticks=ticks+1;
        if(ticks>22000)$fatal(1,"timeout");
    end
    contest_board_v9 dut(.clk(clk),.rstn(rstn),.key(1'b1),.uart_rx(1'b1),
        .cam1_pclk(1'b0),.cam2_pclk(1'b0),.cam1_href(1'b0),.cam2_href(1'b0),
        .cam1_vsync(phase<5),.cam2_vsync(phase>=11 && phase<16),
        .cam1_data(8'd0),.cam2_data(8'd0),.i2c_scl(scl),.i2c_sda(sda),
        .hd_scl(hs),.hd_sda(hd),.mdio(md));
    reg descriptor=0, send=0, first=0, last=0, terminal_row=0, badrow=0;
    reg [31:0] ticket=0, done=0;
    reg signed [31:0] skew=0;
    reg [55:0] word=0;
    wire [31:0] active_id=dut.engine.current_id;
    wire [511:0] cert={16{active_id}};
    wire [9:0] row_index=badrow ? 0:480;
    wire row_end=!badrow;
    reg [31:0] first_id=0, fresh_id=0, expected_crc=0;
    wire [9:0] initial_gain=mode==3 ? 10'd372 : 10'd248;
    wire [9:0] target_gain=mode==3 ? 10'd248 : 10'd372;
    // No force of permit, pause, adjust, stream_ok, VTS, commit/cancel,
    // CAM verification, RAM contents, FIFO pointers, MAC data or TX enables.
    task boundaries;
        begin
            force dut.locked=1;
            force dut.pix=0;
            force dut.tx=tx;
            force dut.link=1;
            force dut.line_valid=1;
            force dut.line_left=1306;force dut.line_right=1306;
            force dut.pair_valid=descriptor;force dut.pair_dt_cyc=skew;
            force dut.pair_dline=0;force dut.pair_id=ticket;
            force dut.c1_fcnt=ticket;force dut.c2_fcnt=ticket;
            force dut.engine.booted=1;force dut.engine.boot_failure=0;
            force dut.engine.frame_ready=1;
            force dut.engine.rv=terminal_row;force dut.engine.lv=terminal_row;
            force dut.engine.rf=active_id;force dut.engine.lf=active_id;
            force dut.engine.ry=row_index;force dut.engine.ly=row_index;
            force dut.engine.re=row_end;force dut.engine.le=row_end;
            force dut.engine.rb=badrow;force dut.engine.lb=0;
            force dut.engine.v=0;force dut.engine.axis_fault=0;
            force dut.engine.raw_closed=1;force dut.engine.raw_failed=0;
            force dut.engine.stats_ready=1;force dut.engine.certificate=cert;
            force dut.engine.drops=0;force dut.engine.done=done;
            force dut.engine.ofid=active_id;
            force dut.engine.ocal=dut.engine.V9_CALIB_ID;
            force dut.engine.epoch=dut.engine.V9_CFG_EPOCH;
            force dut.engine.axis_send=send;force dut.engine.axis_data=word;
            force dut.engine.axis_first=first;force dut.engine.axis_last=last;
        end
    endtask

    // A transaction-level SCCB peer. Preserve each bus's written values.
    // Model the high and low gain bytes separately. In case 1 corrupt only
    // the low gain byte on bus 2 on every attempt, including both retries.
    reg [7:0] regs[0:31],shadow[0:31];
    reg [1:0] held[1:2];
    reg [9:0] pending[1:2];
    integer age[1:2],eye,j_reg;
    wire [15:0] sub=dut.u_init.xfer_sub;
    wire [1:0] bus=dut.u_init.cur_bus;
    wire [7:0] written=dut.u_init.xfer_wdat;
    function integer slot;
        input [15:0] address;
        begin
            case(address)
                16'h3500:slot=0;16'h3501:slot=1;16'h3502:slot=2;
                16'h350a:slot=3;16'h350b:slot=4;16'h3503:slot=5;
                16'h3820:slot=6;16'h3821:slot=7;
                16'h380e:slot=8;16'h380f:slot=9;
                default:slot=15;
            endcase
        end
    endfunction
    wire corrupt=mode==1 && bus==2 && sub==16'h350b;
    wire [7:0] sensed=regs[(bus-1)*16+slot(sub)] ^ {7'd0,corrupt};
    wire [31:0] response=dut.u_init.st==dut.u_init.S_RD_CAP ? {24'd0,sensed} : 32'd2;
    // Sensor peer holds writes until LAUNCH, then exposes them on the
    // next synchronized input edge. Count those edges separately from
    // the DUT's own wait counter. No sensor operation occurs on hardware.
    always @(posedge clk)if(rstn && dut.cam_por[19])begin
        for(eye=1;eye<=2;eye=eye+1)begin
            if((eye==1 && dut.u_init.edge1) || (eye==2 && dut.u_init.edge2))begin
                age[eye]=age[eye]+1;
                if(held[eye]==3)begin
                    for(j_reg=0;j_reg<10;j_reg=j_reg+1)if(pending[eye][j_reg])
                        regs[(eye-1)*16+j_reg]=shadow[(eye-1)*16+j_reg];
                    held[eye]=0;
                    pending[eye]=0;
                end
            end
        end
        if(dut.vts_req && dut.vts_ready)begin
            // +930 ticks on two 1306-tick lines rounds to one VTS step.
            if(mode!=2 || dut.vts_eye!==1 || vts_commands>1 || dut.adjust!==0 ||
               dut.vts_value!==(vts_commands==0 ? 985 : 984))
                $fatal(1,"incorrect VTS command or eye");
            vts_commands=vts_commands+1;
        end
        if(dut.u_init.st==dut.u_init.S_POLL_CHK && !dut.u_init.xfer_rd)begin
            if((bus!==1 && bus!==2) || ^{sub,written}===1'bx)$fatal(1,"invalid SCCB write");
            if(sub==16'h3212)begin
                case(written)
                    8'h00:begin
                        if(held[bus]!==0 || pending[bus]!==0)$fatal(1,"nested group");
                        held[bus]=1;
                    end
                    8'h10:begin
                        if(held[bus]!==1 || pending[bus]!==(mode==2 ? 10'h300:10'h03f))
                            $fatal(1,"missing group fields");
                        held[bus]=2;
                    end
                    8'ha0:begin
                        if(held[bus]!==2 || (mode==2 ? bus!==2 : bus!==(1+groups%2)))
                            $fatal(1,"incorrect group launch");
                        if(mode!=2 && bus==1 && held[2]!==2)$fatal(1,"second hold not ready");
                        held[bus]=3;
                        groups=groups+1;
                        age[bus]=0;
                        if(mode!=2 && bus==2)age[1]=0;
                    end
                    default:$fatal(1,"unknown group command");
                endcase
            end else begin
                if(slot(sub)>=10 || held[bus]!==1 || pending[bus][slot(sub)]!==0)
                    $fatal(1,"unexpected SCCB write");
                shadow[(bus-1)*16+slot(sub)]=written;
                pending[bus][slot(sub)]=1;
                group_writes=group_writes+1;
            end
        end
        if(dut.u_init.st==dut.u_init.S_RD_CAP)begin
            if((bus!==1 && bus!==2) || held[bus]!==0 || ^{sub,sensed}===1'bx)
                $fatal(1,"uncommitted SCCB read");
            if(mode==2)begin
                if(bus!==2 || age[2]<1 || slot(sub)!=8+readbacks%2 ||
                   {regs[24],regs[25]}!==(readbacks<2 ? 985:984))
                    $fatal(1,"premature or wrong VTS readback");
            end else begin
                if(age[1]<2 || age[2]<2 || held[1]!==0 || held[2]!==0 ||
                   bus!==(1+((readbacks/8)%2)) || slot(sub)!=readbacks%8 ||
                   {regs[0],regs[1],regs[2]}!==24'd15680 ||
                   {regs[16],regs[17],regs[18]}!==24'd15680 ||
                   {regs[3],regs[4]}!==target_gain || {regs[19],regs[20]}!==target_gain ||
                   regs[5]!==3 || regs[21]!==3 || dut.ae_locked!==0 || dut.stream_ok!==0)
                    $fatal(1,"incomplete or premature paired readback");
            end
            readbacks=readbacks+1;
            if(corrupt)retries=retries+1;
        end
    end

    function [31:0] step;
        input [31:0] crc;
        input [7:0] data;
        integer j;
        reg [31:0] t;
        begin
            t=crc^data;
            for(j=0;j<8;j=j+1)t=t[0] ? (t>>1)^32'hedb88320 : (t>>1);
            step=t;
        end
    endfunction
    function [55:0] pixel;
        input integer n;
        input [31:0] id;
        reg [23:0] sample;
        begin
            case(n%4)
                0:sample={8'h42,16'd1024};
                1:sample={8'h47,16'd1536};
                2:sample={8'h00,16'hffff};
                3:sample={8'h02,16'd1};
            endcase
            pixel={sample,16'h9d53,n[8],~n[6:0],n[7:0]^id[7:0]};
        end
    endfunction
    // Literal wire vectors from the encoding definition, independent of
    // the implementation. The two raw bytes distinguish all 480 positions.
    function [35:0] compact;
        input integer n;
        input [31:0] id;
        reg [19:0] symbol;
        begin
            case(n%4)
                0:symbol=20'h20021;
                1:symbol=20'he6001;
                2:symbol=20'hc0000;
                3:symbol=20'h00081;
            endcase
            compact={symbol,n[8],~n[6:0],n[7:0]^id[7:0]};
        end
    endfunction
    reg [31:0] fcs;
    reg [71:0] pair;
    reg [7:0] expected;
    integer ordinal, start_pixel, offset, n;
    reg [31:0] expected_id;
    wire [7:0] octet=dut.octet;
    always @(negedge tx)begin
        wire_ticks=wire_ticks+1;
        if(!rstn)begin position=0;packets=0;last_start=-10000;end
        else if(!dut.trst)begin
            if(dut.engine.outq.mac_fault!==0)$fatal(1,"MAC fault");
            if(dut.tx_en===1'b1)begin
                if(position==0)begin
                    if(wire_ticks-last_start<2592)$fatal(1,"pacing");
                    last_start=wire_ticks;
                    fcs=32'hffffffff;
                    if(packets>2 || (packets==2 && (!fresh_id || mode==1 || mode==2)))
                        $fatal(1,"extra packet");
                    if(packets==1 && (committed!=1 || dut.stream_ok!==0 || launched!=1))
                        $fatal(1,"old terminal outside closed admission");
                    ordinal=packets==0 ? 1065 : packets==1 ? 1066 : 0;
                    start_pixel=packets==1 ? 288 : 0;
                    expected_id=packets==2 ? fresh_id : first_id;
                end
                if(position>=1478 || ^octet===1'bx)$fatal(1,"bad GMII length or X");
                if(position<8 && octet!==(position==7 ? 8'hd5:8'h55))$fatal(1,"preamble");
                if(position<1474 && position>=8)fcs=step(fcs,octet);
                if(position>=1474)begin
                    expected=(~fcs)>>((position-1474)*8);
                    if(octet!==expected)$fatal(1,"bad Ethernet FCS");
                end
                if(position>=50 && position<54 && octet!==(8'(32'h4f535233>>((53-position)*8))))
                    $fatal(1,"format");
                if(position>=54 && position<58 && octet!==8'(expected_id>>((57-position)*8)))
                    $fatal(1,"frame id");
                if(position>=58 && position<60 && octet!==8'(ordinal>>((59-position)*8)))
                    $fatal(1,"ordinal");
                if(position>=60 && position<66 && octet!==8'(48'h042b028001e0>>((65-position)*8)))
                    $fatal(1,"count or resolution");
                if(position>=66 && position<70 && octet!==8'(dut.engine.V9_WIRE_ID>>((69-position)*8)))
                    $fatal(1,"wrong calibration");
                if(position>=70 && position<74 && octet!==8'(32'h00630000>>((73-position)*8)))
                    $fatal(1,"epoch or skew");
                if(position>=74 && position<78 && octet!==8'((packets==1 ? ~expected_crc:0)>>((77-position)*8)))
                    $fatal(1,"source tuple CRC");
                if(position==78 && octet!=={3'd0,(dut.engine.V9_SWAP!=0),3'b111,(packets==1)})
                    $fatal(1,"wrong flags or terminal marker");
                if(position>=79 && position<82 && octet!==8'(24'h060905>>((81-position)*8)))
                    $fatal(1,"wrong wire version");
                if(packets==1 && position>=82 && position<146 &&
                   octet!==8'(first_id>>((3-(position-82)%4)*8)))$fatal(1,"stale terminal metadata");
                if(packets==1 && position>=146 && position<178 && octet!==0)$fatal(1,"metadata pad");
                if(position>=178 && position<1474)begin
                    offset=position-178;
                    n=start_pixel+2*(offset/9);
                    pair={compact(n+1,expected_id),compact(n,expected_id)};
                    expected=packets==1 && offset>=864 ? 0 : pair>>((offset%9)*8);
                    if(octet!==expected)$fatal(1,"bank payload or tail padding");
                end
                position=position+1;
            end else begin
                if(dut.tx_en!==0 || (position && position!=1478))$fatal(1,"truncated packet");
                if(position)packets=packets+1;
                position=0;
            end
        end
    end

    always @(posedge clk)if(rstn && !dut.rst)begin
        if(dut.engine.launch)begin
            if(dut.stream_ok!==1 || dut.pause!==0 || dut.vts_locked!==1 ||
               dut.init_err_flags!==0 || dut.ae_locked!==1 || dut.flip_hw_ok!==1)
                $fatal(1,"admission during interlock");
            launched=launched+1;
        end
        if(dut.engine.ticket_v && !dut.engine.ticket_ok)blocked=blocked+1;
        if(dut.engine.commit)begin
            if(dut.engine.outq.commit!==1 || dut.status_cam[175:168]!==8'hc1 ||
               dut.status_cam[47:16]!==first_id || dut.gain_q4!==initial_gain ||
               dut.status_cam[79:78]!==2'b11 || dut.status_cam[77:68]!==initial_gain)
                $fatal(1,"wrong committed owner or gain");
            committed=committed+1;
        end
        if(dut.engine.cancel)begin
            if(!badrow || dut.engine.rows.malformed!==1 || dut.engine.core_error!==0 ||
               dut.engine.rows.next_event!==0 || dut.engine.rows.timed_out!==0 ||
               dut.engine.allow!==1 || dut.engine.commit!==0 || dut.engine.outq.commit!==0)
                $fatal(1,"unexpected cancellation cause");
            aborted=aborted+1;
        end
        if(dut.pause && dut.engine.outq.busy && dut.engine.outq.wp-dut.engine.outq.rp==2)
            busy_at_pause=busy_at_pause+1;
    end

    task tick;
        begin @(negedge clk);#1;end
    endtask
    task offer;
        begin
            ticket=ticket+1;descriptor=1;tick();descriptor=0;repeat(3)tick();
        end
    endtask
    task qualify_four;
        input integer before_launch;
        integer j;
        begin
            for(j=0;j<3;j=j+1)begin
                offer();
                if(launched!=before_launch || dut.vts_locked!==0)$fatal(1,"early relock");
            end
            offer();
            if(launched!=before_launch+1 || dut.engine.active!==1 ||
               active_id!==ticket || dut.stream_ok!==1)$fatal(1,"fourth pair admission");
        end
    endtask
    task reset_case;
        input integer k;
        begin
            rstn=0;mode=k;done=0;descriptor=0;send=0;first=0;last=0;
            skew=0;badrow=0;terminal_row=0;fresh_id=0;ticket=100+k*20;
            repeat(5)tick();
            rstn=1;repeat(7)tick();
            group_writes=0;groups=0;readbacks=0;retries=0;vts_commands=0;
            held[1]=0;held[2]=0;pending[1]=0;pending[2]=0;age[1]=0;age[2]=0;
            launched=0;committed=0;aborted=0;busy_at_pause=0;blocked=0;
            regs[6]=6;regs[7]=0;regs[22]=6;regs[23]=0;
            dut.cam_por=20'h80000;
            dut.u_init.st=dut.u_init.S_DONE;
            dut.u_init.init_done=1;dut.u_init.ae_locked=1;dut.u_init.flip_verified=1;
            dut.u_init.cam1_ok=1;dut.u_init.cam2_ok=1;
            {dut.u_init.ae_e0,dut.u_init.ae_e1,dut.u_init.ae_e2}=24'd15680;
            {dut.u_init.ae_g0,dut.u_init.ae_g1}={6'b0,initial_gain};
            qualify_four(0);
            first_id=ticket;
        end
    endtask
    task tail;
        integer j,k;
        begin
            // Omit the raster prefix and use a known CRC state at its boundary.
            // Last row starts its final 480 pixels at x=160.
            dut.engine.outq.index=1065;dut.engine.outq.x=160;dut.engine.outq.y=479;
            dut.engine.outq.sequence_ok=1;dut.engine.outq.expected=1065;
            dut.engine.outq.tx_id=first_id;dut.engine.outq.tx_skew=0;
            dut.engine.rows.sent=1;terminal_row=1;
            dut.engine.meter.used=196608;
            dut.engine.meter.sum_l=196608*(mode==3 ? 182 : 33);
            dut.engine.meter.sum_r=196608*(mode==3 ? 176 : 38);
            dut.engine.meter.under=mode==3 ? 0 : 5;
            dut.engine.meter.over=mode==3 ? 5 : 0;
            expected_crc=32'hffffffff;
            for(j=0;j<480;j=j+1)begin
                send=1;last=j==479;word=pixel(j,first_id);
                for(k=0;k<7;k=k+1)expected_crc=step(expected_crc,word>>(8*k));
                // A pending descriptor must not slip through on the pause edge.
                if(j==477 && mode!=2)begin descriptor=1;ticket=ticket+1;end
                else descriptor=0;
                tick();terminal_row=0;
            end
            send=0;last=0;done=1;
            if(dut.engine.complete!==1 || (mode!=2 && dut.engine.ticket_hold!==1))
                $fatal(1,"tail missing or no held ticket");
            // The servo detects this skew one tick later, just as pause rises.
            if(mode==2)begin ticket=ticket+1;skew=930;descriptor=1;end
            tick();descriptor=0;
            if(dut.engine.commit!==1 || dut.engine.meter.request!==1)$fatal(1,"no real commit/request");
            tick();
            if(dut.pause!==1 || dut.engine.allow!==0 || dut.new_g!==target_gain ||
               dut.new_e!==15680 || dut.adjust!==(mode!=2))$fatal(1,"request priority");
            tick();skew=0;
            if(launched!=1 || committed!=1 || busy_at_pause!=1 || dut.engine.commits!==1 ||
               dut.engine.overruns!==0 || dut.engine.rejects!==0 || dut.engine.ticket_hold!==0)
                $fatal(1,"tail and pause did not overlap");
            if(mode!=2 && (dut.gain_q4!==target_gain || dut.ae_locked!==0 ||
               dut.flip_hw_ok!==0 || dut.stream_ok!==0 || dut.engine.meter.settle!==20))
                $fatal(1,"premature release");
        end
    endtask
    task check_drained;
        begin
            while(packets!=2 || dut.engine.outq.busy!==0 || dut.engine.outq.empty!==1)tick();
            repeat(6)tick();
            if(dut.engine.outq.wp!==2 || dut.engine.outq.rp!==2 || launched!=1 ||
               committed!=1 || aborted!=0 || dut.engine.active!==0 || dut.stream_ok!==0)
                $fatal(1,"unclean interlock drain");
        end
    endtask
    task head_abort;
        integer j;
        begin
            qualify_four(1);
            fresh_id=ticket;
            if(fresh_id<=first_id || dut.gain_q4!==target_gain || dut.engine.meter.settle!==20)
                $fatal(1,"bad first eligible exposure");
            for(j=0;j<288;j=j+1)begin
                send=1;first=j==0;word=pixel(j,fresh_id);tick();
            end
            send=0;first=0;badrow=1;terminal_row=1;tick();terminal_row=0;badrow=0;
            repeat(680)tick();
            if(packets!=3 || launched!=2 || committed!=1 || aborted!=1 ||
               dut.engine.rejects!==1 || dut.engine.commits!==1 ||
               dut.engine.overruns!==0 || dut.engine.outq.rp!==3 || dut.engine.outq.wp!==3)
                $fatal(1,"aborted head became a valid tail");
        end
    endtask
    initial begin
        boundaries();
        force dut.u_init.rsp_rdata=response;
        for(i=0;i<4;i=i+1)begin
            reset_case(i);tail();
            if(i!=2)offer();
            check_drained();
            if(i==2)begin
                while(dut.vts_app!==1)tick();
                if(dut.gain_q4!==248 || dut.engine.meter.count!==0 || groups!=2 ||
                   readbacks!=4 || vts_commands!=2 || group_writes!=4 ||
                   dut.vts_failed!==0 || dut.vts_fault!==0)
                    $fatal(1,"VTS did not preempt and restore");
                offer();offer();
                if(launched!=1 || dut.stream_ok!==0)$fatal(1,"VTS settle leaked");
            end else begin
                while(dut.u_init.st!==dut.u_init.S_DONE)tick();
                if(dut.engine.meter.count!==1 || group_writes!=12*(i==1 ? 3:1) ||
                   groups!=2*(i==1 ? 3:1) || readbacks!=16*(i==1 ? 3:1))
                    $fatal(1,"incomplete paired group");
                if(i==1)begin
                    if(dut.init_err_flags!==8 || dut.retry_count!==2 || retries!=3 ||
                       dut.ae_locked!==0 || dut.first_bus!==2 || dut.first_addr!==16'h350b ||
                       dut.first_expected!==target_gain[7:0] ||
                       dut.first_actual!==(target_gain[7:0]^8'h01))
                        $fatal(1,"bad low gain byte escaped");
                    repeat(5)offer();
                    if(launched!=1 || packets!=2 || dut.stream_ok!==0)$fatal(1,"release after error");
                end else begin
                    if(dut.init_err_flags!==0 || dut.ae_locked!==1 || dut.flip_hw_ok!==1 ||
                       {regs[3],regs[4]}!==target_gain || {regs[19],regs[20]}!==target_gain)
                        $fatal(1,"gain not verified");
                    head_abort();
                end
            end
            if(blocked<4 || dut.engine.ok!==1 || dut.engine.lost!==(blocked+aborted) ||
               dut.engine.ticket_hold!==0 || dut.engine.active!==0 ||
               dut.engine.outq.empty!==1 || dut.engine.outq.busy!==0 || position!=0)
                $fatal(1,"missing denied descriptors or unfinished drain");
            $display("PASS TRANSIT %0d %0d %0d %0d %0d %0d %0d %0d",i,packets,committed,aborted,groups,
                     readbacks,retries,blocked);
        end
        $display("PASS MIX42 4 10 4 2");
        $finish;
    end
endmodule
