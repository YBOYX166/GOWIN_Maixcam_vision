// Experimental OSR3 transaction owner. A common board reset must reset
// both domains. Its release is synchronized separately in each domain.
module osr3_pacer_v19 #(
    parameter integer PERIOD=2592, HIGH=26, AW=5
)(
    input wire clk,rst,start,
    input wire [AW:0] write_gray,read_binary,
    output wire grant,
    output reg drain
);
    // Only the second synchronizer stage feeds this TX-local calculation.
    wire [AW:0] write_binary;
    genvar b;
    generate for(b=0;b<=AW;b=b+1)begin: gray
        assign write_binary[b]=^write_gray[AW:b];
    end endgenerate
    wire [AW:0] slots=write_binary-read_binary;
    localparam [AW:0] HI=HIGH, LO=HIGH-2;
    localparam [11:0] WAIT_TICKS=PERIOD-2;
    reg [11:0] left;
    reg ready;
    always @(posedge clk)begin
        if(rst)begin
            left<=0;ready<=1;drain<=0;
        end else begin
            if(slots>=HI)drain<=1;
            else if(slots<=LO)drain<=0;
            if(start)begin
                left<=WAIT_TICKS;ready<=0;
            end else if(!ready)begin
                left<=left-1'b1;ready<=left==12'd1;
            end
        end
    end
    assign grant=ready || drain;
endmodule

module osr3_queue_v19 #(
    parameter W=640,H=480,AW=5,
    parameter [31:0] CAL_ID=0, parameter [15:0] EPOCH=99,
    parameter CALIBRATED=1,SWAP=0,
    parameter [399:0] PREFIX=0,
    parameter [21:0] STEP=0,
    parameter [31:0] ORIGIN_X=0,ORIGIN_Y=0,F_B=0,
    parameter integer PERIOD=2592,HIGH=26
)(
    input clk,rst,open_frame,accept,abort_frame,
    input [31:0] fid,input signed [15:0] dline,
    input valid,sof,eol,input [55:0] pixel,input [511:0] certificate,
    output reg active,complete,failed,output reg [31:0] commits,rejects,overruns,
    input tx,trst,link,output wire tx_en,output wire [7:0] octet
);
    localparam integer DEPTH=1<<AW;
    localparam [15:0] BLOCKS=16'd1067;
    localparam CONFIG_OK=(W==640 && H==480 && EPOCH==99 && CALIBRATED!=0 &&
                          CAL_ID!=0 && STEP!=0 && F_B!=0 && PREFIX!=0 &&
                          AW>=2 && DEPTH<1066 && PERIOD>=1490 && PERIOD<=4095 &&
                          HIGH>=3 && HIGH<DEPTH);
    // Bank42: each slot owns all 144 pairs. Split the 128+16 ranges
    // before indexing so each true dual-clock array has power-of-two depth.
    (* syn_ramstyle="block_ram" *) reg [71:0] payload0[0:DEPTH*128-1];
    (* syn_ramstyle="block_ram" *) reg [71:0] payload1[0:DEPTH*16-1];
    (* syn_ramstyle="block_ram" *) reg [95:0] tags[0:DEPTH-1];
    reg [AW:0] wp,wg,rp,rg;
    (* ASYNC_REG="TRUE" *) reg [AW:0] rs1,rs2,ws1,ws2;
    wire [AW:0] wn=wp+1'b1,rn=rp+1'b1;
    wire full=wg=={~rs2[AW:AW-1],rs2[AW-2:0]};
    wire empty=rg==ws2;
    wire [AW-1:0] wslot=wp[AW-1:0],rslot=rp[AW-1:0];
    reg [31:0] id,crc;
    reg [15:0] index,skew;
    reg [7:0] addr;
    reg [9:0] x;
    reg [8:0] y;
    reg odd,have_id;
    reg [35:0] even_word;
    wire [35:0] encoded;
    wire invalid;
    osr3_encode_v19 encoder(pixel,encoded,invalid);
    wire [31:0] updated;
    contest_crc_v9 checker56(crc,pixel,updated);
    wire [31:0] delta=fid-id;
    wire fresh=!have_id || (delta!=0 && !delta[31]);
    wire own_tail=index==BLOCKS-1'b1;
    wire pair_end=odd && addr==(own_tail ? 8'd95 : 8'd143);
    wire end_raster=eol && y==9'd479;
    wire bad_marker=(sof!=((x==0)&&(y==0))) || (eol!=(x==10'd639)) ||
                    (end_raster!=(pair_end && own_tail));
    wire push=active && valid && !failed && !complete && !abort_frame &&
              !accept && !open_frame && !invalid && !bad_marker && !full;
    wire emit=push && pair_end && !own_tail;
    // The last pair is resident, its full 56-bit CRC has already advanced,
    // and the upstream camera, stats and depth owner now authorizes release.
    wire commit=active && accept && !abort_frame && !open_frame && !valid &&
                complete && own_tail && !odd && addr==0 && !failed && !full;
    always @(posedge clk)begin
        if(push && odd && !addr[7])payload0[{wslot,addr[6:0]}]<={encoded,even_word};
        if(push && odd &&  addr[7])payload1[{wslot,addr[3:0]}]<={encoded,even_word};
        if(emit || commit)tags[wslot]<={id,index,skew,commit ? ~crc : 32'd0};
    end
    always @(posedge clk)begin
        if(rst)begin
            wp<=0;wg<=0;rs1<=0;rs2<=0;
            active<=0;complete<=0;failed<=0;id<=0;skew<=0;have_id<=0;
            index<=0;addr<=0;odd<=0;crc<=32'hffffffff;x<=0;y<=0;
            commits<=0;rejects<=0;overruns<=0;
        end else begin
            rs1<=rg;rs2<=rs1;
            if(emit || commit)begin
                wp<=wn;wg<=wn^(wn>>1);
            end
            if(open_frame)begin
                if(active)rejects<=rejects+1'b1;
                if(fresh)begin id<=fid;have_id<=1;end
                skew<=dline;active<=1;complete<=0;
                failed<=!CONFIG_OK || !fresh || dline < -16'sd1 || dline > 16'sd1 ||
                        valid || accept || abort_frame;
                index<=0;addr<=0;odd<=0;crc<=32'hffffffff;x<=0;y<=0;
            end else if(active && (abort_frame || accept))begin
                if(commit)commits<=commits+1'b1;
                else rejects<=rejects+1'b1;
                active<=0;failed<=0;complete<=0;
            end else if(active && valid && !failed)begin
                if(!push)begin
                    failed<=1;
                    if(full)overruns<=overruns+1'b1;
                end else begin
                    crc<=updated;
                    odd<=!odd;
                    if(!odd)even_word<=encoded;
                    else addr<=pair_end ? 0 : addr+1'b1;
                    if(emit)index<=index+1'b1;
                    if(eol)begin
                        x<=0;
                        if(end_raster)complete<=1;
                        else y<=y+1'b1;
                    end else x<=x+1'b1;
                end
            end
        end
    end

    // Stable bundled-data mailbox, associated only with the terminal token.
    // Publishing another terminal requires 1066 intervening ordinary blocks.
    // With DEPTH < 1066 the old terminal MUST have retired before replacement.
    reg [511:0] terminal,cert1,cert2;
    always @(posedge clk)if(commit)terminal<=certificate;
    always @(posedge tx)begin cert1<=terminal;cert2<=cert1;end
    reg [95:0] meta;
    reg [71:0] q0,q1;
    reg hi_q;
    wire [71:0] datum=hi_q ? q1 : q0;
    wire [7:0] rd;
    wire busy,done,wire_valid,mac_fault;
    (* syn_preserve=1 *) reg issue;
    reg send;
    (* ASYNC_REG="TRUE" *) reg [2:0] cable;
    wire start=issue;
    wire can_send,pacing_drain;
    osr3_pacer_v19 #(.PERIOD(PERIOD),.HIGH(HIGH),.AW(AW)) pacer(
        tx,trst,start,ws2,rp,can_send,pacing_drain);
    // Both banks and the select bit sample the same TX request.
    // No additional cycle on either XYZ probes or payload reads.
    always @(posedge tx)begin
        meta<=tags[rslot];
        q0<=payload0[{rslot,rd[6:0]}];
        q1<=payload1[{rslot,rd[3:0]}];
        hi_q<=rd[7];
    end
    // Drain tags locally even on link loss, without replay. A new on-wire
    // transaction requires a restored cable, a drained FIFO and ordinal 0.
    // If any packet fails, suppress every later packet for that frame.
    reg armed,sequence_ok;
    reg [31:0] tx_id;
    reg [15:0] tx_skew,expected;
    wire leading=meta[63:48]==0;
    wire in_sequence=sequence_ok && meta[95:64]==tx_id &&
                     meta[47:32]==tx_skew && meta[63:48]==expected;
    wire permitted=armed && cable[2] && (leading || in_sequence);
    always @(posedge tx)begin
        if(trst)begin
            rp<=0;rg<=0;ws1<=0;ws2<=0;issue<=0;send<=0;cable<=0;
            armed<=0;sequence_ok<=0;tx_id<=0;tx_skew<=0;expected<=0;
        end else begin
            ws1<=wg;ws2<=ws1;cable<={cable[1:0],link};
            issue<=can_send && !empty && !busy && !done && !issue;
            if(!cable[2])armed<=0;
            else if(empty && !busy && !issue)armed<=1;
            if(!cable[2] || mac_fault)begin
                send<=0;sequence_ok<=0;
            end else if(start)begin
                send<=permitted;
                sequence_ok<=permitted && meta[63:48]<BLOCKS-1'b1;
                tx_id<=meta[95:64];tx_skew<=meta[47:32];expected<=meta[63:48]+1'b1;
            end
            if(done)begin
                rp<=rn;rg<=rn^(rn>>1);
            end
        end
    end
    osr3_mac_v19 #(.W(W),.H(H),.CAL_ID(CAL_ID),.EPOCH(EPOCH),
        .CALIBRATED(CALIBRATED),.SWAP(SWAP),.PREFIX(PREFIX),
        .STEP(STEP),.ORIGIN_X(ORIGIN_X),.ORIGIN_Y(ORIGIN_Y),.F_B(F_B)) mac(
        tx,trst,start,cert2,meta,busy,done,rd,datum,wire_valid,octet,mac_fault);
    assign tx_en=wire_valid && send;
endmodule
