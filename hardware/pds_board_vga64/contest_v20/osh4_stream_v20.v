// Offline 1280x720 D96/Q6 stream candidate, not enabled in the VGA bitstream.
// SOF is part of the first pixel. LIVE is not stallable: an overrun poisons
// the frame. STILL is a ready/valid read port from an immutable source.
// m_commit or m_abort terminates a frame. No tail before a clean commit.
// Both resets MUST be asserted together, and released in their own domains.
module osh4_stream_v20 #(
    parameter integer AW=4,
    parameter ALLOW_RAW_ONLY=1'b0,
    parameter [47:0] SRC_MAC=0, DST_MAC=0,
    parameter [31:0] SRC_IP=0, DST_IP=0,
    parameter [15:0] PORT=16'd52010
)(
    input wire clk,rst,
    input wire m_valid,m_sof,m_eol,m_still,
    output wire m_ready,
    input wire [7:0] m_raw_l,m_raw_r,m_rect_l,m_rect_r,
    input wire [15:0] m_q6,
    input wire [7:0] m_conf,
    input wire m_refined,
    input wire [31:0] m_frame_id,
    input wire [63:0] m_timestamp,
    input wire [31:0] m_calib_id,m_cfg_epoch,m_session_id,
    input wire signed [31:0] m_dt_cyc,
    input wire [15:0] m_line_l,m_line_r,
    input wire m_swap,
    input wire m_commit,m_abort,
    input wire [31:0] m_commit_ticks,
    output reg active,complete,failed,
    output reg [31:0] commits,rejects,overruns,
    input wire tx,trst,link,tx_pause,
    output wire tx_en,output wire [7:0] octet,
    output reg [31:0] tx_packets,tx_discards,
    output reg [AW:0] peak_slots
);
    localparam integer DEPTH=1<<AW;
    localparam [15:0] LIVE=16'd1800, STILL=16'd5040;
    localparam CONFIG_OK=(AW>=2 && AW<=7 && SRC_MAC!=0 && DST_MAC!=0 &&
                          SRC_MAC!=DST_MAC && SRC_IP!=0 && DST_IP!=0 &&
                          SRC_IP!=DST_IP && PORT!=0);
    // Each dual-clock slot holds 256 five-byte words and 12 network-order
    // tag words. Serialize metadata writes to keep the tag RAM narrow.
    (* syn_ramstyle="block_ram" *) reg [39:0] payload[0:DEPTH*256-1];
    (* syn_ramstyle="block_ram" *) reg [31:0] tags[0:DEPTH*16-1];
    reg [AW:0] wp,wg,rp,rg;
    (* ASYNC_REG="TRUE" *) reg [AW:0] rs1,rs2,ws1,ws2;
    wire [AW:0] wn=wp+1'b1,rn=rp+1'b1;
    wire full=wg=={~rs2[AW:AW-1],rs2[AW-2:0]};
    wire empty=rg==ws2;
    wire [AW-1:0] wslot=wp[AW-1:0],rslot=rp[AW-1:0];
    wire [AW:0] rr;
    genvar g;
    generate for(g=0;g<=AW;g=g+1)begin: read_binary
        assign rr[g]=^rs2[AW:g];
    end endgenerate
    wire [AW:0] occupied=wp-rr;

    reg [31:0] id,cal,epoch,session,dt;
    reg [63:0] tick;
    reg [15:0] left_line,right_line;
    reg have_id,swap,still,ended;
    reg [10:0] x;
    reg [9:0] y;
    reg [15:0] ordinal;
    reg [7:0] chunk;
    reg [31:0] invalid,excluded,crc;
    reg [19:0] even_pixel;
    reg [47:0] residue;
    reg [2:0] nbytes;
    wire [31:0] delta_id=m_frame_id-id;
    wire [63:0] delta_tick=m_timestamp-tick;
    wire fresh=!have_id || (m_session_id==session && delta_id!=0 &&
                 !delta_id[31] && delta_tick!=0 && !delta_tick[63]);
    wire [15:0] min_line=m_line_l<m_line_r ? m_line_l : m_line_r;
    wire [15:0] line_gap=m_line_l<m_line_r ? m_line_r-m_line_l : m_line_l-m_line_r;
    wire [31:0] abs_dt=m_dt_cyc[31] ? ~m_dt_cyc+1'b1 : m_dt_cyc;
    wire bad_open=!CONFIG_OK || !fresh || !m_sof ||
                  (m_calib_id==0 && !(ALLOW_RAW_ONLY && m_still)) ||
                  m_session_id==0 || m_cfg_epoch==0 || min_line<16 ||
                  line_gap>4 || abs_dt>{16'd0,min_line};
    wire playback=active ? still : m_still;
    // Opt-in, stationary calibration only. Never label a diagnostic grid
    // as metric. Scrub every derived byte before storage AND frame CRC.
    wire raw_only=ALLOW_RAW_ONLY && playback && (active ? cal==0 : m_calib_id==0);
    wire [15:0] count=playback ? STILL : LIVE;
    wire tail_slot=ordinal==count-1'b1;
    wire flush=playback && nbytes>=5;
    wire row_end=x==11'd1279;
    wire last_pixel=row_end && y==10'd719;
    wire coded=!raw_only && (m_q6!=0 && m_q6<6144);
    wire trusted=coded && m_conf[1] && !m_conf[4];
    wire bad_pixel=(!raw_only && ((m_q6>=6144 && m_q6!=16'hffff) || m_refined!=m_conf[7])) ||
                   m_eol!=row_end || (active ? (m_sof || m_still!=still) : bad_open);
    wire [55:0] pixel=raw_only ? {8'd0,16'hffff,16'd0,m_raw_r,m_raw_l} :
                                {m_conf,m_q6,m_rect_r,m_rect_l,m_raw_r,m_raw_l};
    wire [12:0] q13=(m_q6==16'hffff) ? 13'd6144 : m_q6[12:0];
    wire [15:0] sample16={m_refined,m_conf[4],m_conf[1],q13};
    wire [39:0] pair_word={m_rect_l[7:4],even_pixel[19:16],sample16,even_pixel[15:0]};

    // Seven-byte replay tuples may cross a five-byte word or packet boundary.
    // When >=5 bytes remain, drain one word and hold the input stable.
    reg [87:0] joined;
    always @* begin
        case(nbytes)
            0: joined={32'd0,pixel};
            1: joined={24'd0,pixel,residue[7:0]};
            2: joined={16'd0,pixel,residue[15:0]};
            3: joined={8'd0,pixel,residue[23:0]};
            4: joined={pixel,residue[31:0]};
            default: joined={40'd0,residue};
        endcase
    end
    wire [39:0] word=playback ? joined[39:0] : pair_word;
    wire [31:0] next_crc;
    osh4_crc40_v20 frame_crc(crc,word,next_crc);
    assign m_ready=!rst && !failed && !ended && !full && !flush;
    wire take=m_valid && m_ready;
    wire drain=active && flush && !full;
    wire write_word=drain || (take && (playback || x[0]));
    wire at_tail=tail_slot && chunk==8'hff;
    wire final_word=playback ? (ended && nbytes==5) : last_pixel;

    // Detect a replay source violating ready/valid, even when stalled on
    // the first tuple. Metadata itself is sampled only on an accepted SOF.
    wire [59:0] offer={m_still,m_refined && !raw_only,m_sof,m_eol,pixel};
    reg [59:0] held;
    reg holding;
    wire unstable=holding && (!m_valid || offer!=held);
    wire overrun=!playback && full && m_valid;
    wire error=unstable || overrun || (m_valid && ended) ||
               (take && bad_pixel) || (write_word && at_tail!=final_word);
    wire write_ok=!rst && !m_commit && !m_abort && !failed && !error && write_word;
    wire publish=write_ok && chunk==8'hff && !tail_slot;
    wire commit=active && !m_valid && !m_abort && m_commit &&
                complete && !failed && !holding && !full && m_commit_ticks!=0;
    wire [7:0] flags={4'd0,raw_only,swap,still,tail_slot};
    wire [383:0] tag={32'h4f534834,id,ordinal,count,16'd1280,16'd720,
                      cal,epoch,tick,session,dt,left_line,right_line,
                      flags,8'd6,still ? 8'd56 : 8'd20,8'd1};
    wire [3:0] slice=chunk[3:0];
    // Once published, 1799 or more ordinary packets must retire before a
    // subsequent terminal can be published into this bounded ring. The
    // mailbox is thus stable throughout the TX owner's access.
    reg [127:0] terminal,term1,term2;
    always @(posedge clk)begin
        if(write_ok)payload[{wslot,chunk}]<=word;
        if(write_ok && chunk[7:4]==1 && slice<12)
            tags[{wslot,slice}]<=tag[383-(slice*32)-:32];
        if(commit)terminal<={~crc,invalid,excluded,m_commit_ticks};
    end

    always @(posedge clk)begin
        if(rst)begin
            wp<=0;wg<=0;rs1<=0;rs2<=0;peak_slots<=0;
            active<=0;complete<=0;failed<=0;have_id<=0;holding<=0;
            ended<=0;still<=0;x<=0;y<=0;ordinal<=0;chunk<=0;nbytes<=0;
            id<=0;tick<=0;session<=0;invalid<=0;excluded<=0;crc<=32'hffffffff;
            commits<=0;rejects<=0;overruns<=0;
        end else begin
            rs1<=rg;rs2<=rs1;
            if(occupied>peak_slots)peak_slots<=occupied;
            if(publish || commit)begin wp<=wn;wg<=wn^(wn>>1);end
            if(m_abort || m_commit)begin
                if(commit)commits<=commits+1'b1;
                else rejects<=rejects+1'b1;
                active<=0;complete<=0;failed<=0;holding<=0;
                ended<=0;x<=0;y<=0;ordinal<=0;chunk<=0;nbytes<=0;
                invalid<=0;excluded<=0;crc<=32'hffffffff;
            end else if(!failed)begin
                if(error)begin
                    failed<=1;
                    if(overrun)overruns<=overruns+1'b1;
                end else begin
                    holding<=m_valid && !m_ready && playback;
                    if(m_valid && !m_ready && playback)held<=offer;
                    if(take)begin
                        if(!active)begin
                            active<=1;have_id<=1;id<=m_frame_id;tick<=m_timestamp;
                            cal<=m_calib_id;epoch<=m_cfg_epoch;session<=m_session_id;
                            dt<=m_dt_cyc;left_line<=m_line_l;right_line<=m_line_r;
                            still<=m_still;swap<=m_swap;
                        end
                        if(!coded)invalid<=invalid+1'b1;
                        if(!trusted)excluded<=excluded+1'b1;
                        if(!playback && !x[0])even_pixel<={m_rect_l[7:4],sample16};
                        if(row_end)begin
                            x<=0;
                            if(last_pixel)ended<=1;
                            else y<=y+1'b1;
                        end else x<=x+1'b1;
                    end
                    if(write_word)begin
                        if(playback)begin
                            residue<=joined[87:40];
                            nbytes<=drain ? nbytes-3'd5 : nbytes+3'd2;
                        end
                        crc<=next_crc;chunk<=chunk+1'b1;
                        if(chunk==8'hff)begin
                            if(tail_slot)complete<=1;
                            else ordinal<=ordinal+1'b1;
                        end
                    end
                end
            end
        end
    end

    // Wait one synchronous read after selecting a slot. tx_pause only
    // defers a packet start, never inserts gaps inside a GMII packet.
    (* ASYNC_REG="TRUE" *) reg [2:0] cable;
    reg [31:0] tx_tag;
    reg [39:0] tx_word;
    wire [7:0] rd;
    wire [3:0] rd_tag;
    always @(posedge tx)begin
        tx_tag<=tags[{rslot,rd_tag}];
        tx_word<=payload[{rslot,rd}];
        term1<=terminal;term2<=term1;
    end
    reg settled,armed,in_frame,sending;
    reg [15:0] expected,expected_count;
    wire [15:0] index=tx_tag[31:16],total=tx_tag[15:0];
    wire terminal_tx=index==total-1'b1;
    wire busy,done,en;
    wire allowed=armed && cable[2] && (total==LIVE || total==STILL) && index<total &&
                 (index==0 || (in_frame && index==expected && total==expected_count));
    wire inspect=settled && !empty && !busy && !done;
    wire launch=inspect && allowed && !tx_pause;
    wire skip=inspect && !allowed;
    wire pop=done || skip;
    always @(posedge tx)begin
        if(trst)begin
            rp<=0;rg<=0;ws1<=0;ws2<=0;settled<=0;cable<=0;armed<=0;
            in_frame<=0;expected<=0;expected_count<=0;sending<=0;
            tx_packets<=0;tx_discards<=0;
        end else begin
            ws1<=wg;ws2<=ws1;cable<={cable[1:0],link};
            settled<=!empty && !pop;
            if(!cable[2])armed<=0;
            else if(empty && !busy)armed<=1;
            if(!cable[2] || skip)begin
                in_frame<=0;sending<=0;
            end else if(launch)begin
                in_frame<=!terminal_tx;sending<=1;
                expected<=index+1'b1;expected_count<=total;
            end
            if(pop)begin
                rp<=rn;rg<=rn^(rn>>1);
                if(done && sending && cable[2])tx_packets<=tx_packets+1'b1;
                else tx_discards<=tx_discards+1'b1;
            end
        end
    end
    osh4_mac_v20 #(.SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),.SRC_IP(SRC_IP),
                    .DST_IP(DST_IP),.PORT(PORT)) mac(
        .tx(tx),.trst(trst),.start(launch),.tail(terminal_tx ? term2 : 128'd0),
        .tag_addr(rd_tag),.tag_word(tx_tag),.addr(rd),.word(tx_word),
        .busy(busy),.done(done),.en(en),.data(octet));
    assign tx_en=en && sending && cable[2];
endmodule
