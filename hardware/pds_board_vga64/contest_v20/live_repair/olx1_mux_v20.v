// TX-domain arbiter for olx1_sender_v20 on the LIVE port and ohx1_tx_v20
// on the history port. Both inputs supply whole, fixed-length GMII frames.
// Each low pause is a single launch opportunity. The sources keep sending
// until end of packet even though pause goes high after that opportunity.
module olx1_mux_v20 #(
    parameter [15:0] PORT=16'd52010
)(
    input wire tx,trst,abort,repair_enabled,
    input wire live_en,still_en,
    input wire [7:0] live_octet,still_octet,
    output wire live_pause,still_pause,
    output reg tx_en,output reg [7:0] octet,
    output reg fault,
    output reg [31:0] live_packets,still_packets,cut_packets,parity_packets,frames,
    output reg [7:0] frame_stills,
    output reg [1:0] credit
);
    localparam [2:0] POLL_LIVE=0, WAIT_LIVE=1, POLL_HISTORY=2, WAIT_HISTORY=3,
                     SENDING=4, IFG=5;
    localparam [1:0] NEW_FRAME=0, ORIGINALS=1, PARITIES=2;
    reg [2:0] state;
    reg [1:0] phase;
    reg [3:0] timer,ninth;
    reg [10:0] length,expected;
    reg from_history,repair,have_frame;
    reg [31:0] seq;
    reg [255:0] identity;
    reg [127:0] certificate;
    reg swap;
    wire active=phase!=NEW_FRAME;
    wire eligible=active && credit!=0 && frame_stills<192;
    wire stopped=trst || abort || fault;
    assign live_pause=stopped || state!=POLL_LIVE;
    assign still_pause=stopped || state!=POLL_HISTORY || !eligible;

    wire present=live_en || still_en;
    wire [7:0] selected=live_en ? live_octet : still_octet;
    wire conflict=(live_en && !(state==WAIT_LIVE || (state==SENDING && !from_history))) ||
                  (still_en && !(state==WAIT_HISTORY || (state==SENDING && from_history))) ||
                  (still_en && !eligible);

    // Validate the fixed Ethernet/IPv4/UDP envelope at its actual offsets.
    // Application CRC and FCS stay end-to-end, with no rewriting here.
    reg bad_prefix;
    always @* begin
        if(length>=50)bad_prefix=0;
        else case(length)
            0,1,2,3,4,5,6: bad_prefix=selected!=8'h55;
            7: bad_prefix=selected!=8'hd5;
            20: bad_prefix=selected!=8'h08;
            21,29,48,49: bad_prefix=selected!=0;
            22: bad_prefix=selected!=8'h45;
            24,46: bad_prefix=selected!=8'h05;
            25: bad_prefix=selected!=8'h60;
            28: bad_prefix=selected!=8'h40;
            31: bad_prefix=selected!=8'h11;
            42,44: bad_prefix=selected!=PORT[15:8];
            43,45: bad_prefix=selected!=PORT[7:0];
            47: bad_prefix=selected!=8'h4c;
            default: bad_prefix=0;
        endcase
    end

    // Read all 64 header bytes, including the actual type, not just flag 3.
    // Byte 114 is the first data byte, so the shift register is then stable.
    reg [511:0] tag;
    wire [31:0] magic=tag[511:480],packet_seq=tag[479:448];
    wire [15:0] ordinal=tag[447:432],total=tag[431:416];
    wire [7:0] flags=tag[159:152];
    wire [31:0] delta=packet_seq-seq;
    wire [63:0] elapsed=tag[319:256]-identity[159:96];
    wire profile=tag[383:320]==identity[223:160] &&
                 tag[255:224]==identity[95:64] && flags[2]==swap;
    wire same=tag[415:160]==identity && packet_seq==seq && flags[2]==swap;
    wire fresh=!have_frame || (profile && delta!=0 && !delta[31] && elapsed!=0 && !elapsed[63]);
    wire dimensions=tag[415:384]=={16'd1280,16'd720} &&
                    tag[383:352]!=0 && tag[351:320]!=0 && tag[255:224]!=0;
    wire proof_ok=tag[95:64]<=tag[63:32] && tag[63:32]<=921600 && tag[31:0]!=0;
    wire last_original=ordinal==1799;
    wire original_ok=magic==32'h4f534834 && total==1800 &&
         flags=={5'd0,flags[2],1'b0,last_original} && tag[151:128]==24'h061401 &&
         (last_original ? proof_ok : tag[127:0]==0) &&
         (phase==NEW_FRAME ? (ordinal==0 && fresh) :
          (phase==ORIGINALS && same && ordinal=={5'd0,expected}));
    wire parity_ok=magic==32'h4f4c5831 && phase==PARITIES && same &&
         ordinal=={5'd0,expected} && total==30 && flags=={5'd1,swap,2'b00} &&
         tag[151:128]==24'h061401 && tag[127:0]==certificate;

    // A history grant spends credit from the current LIVE exposure. Its
    // own exposure number is independent and its ordinals may be transposed.
    // For j in 1..1980, j=33*k iff floor(j/32)-(j mod 32) is 0 or 33.
    wire [10:0] j=ordinal[10:0]+1'b1;
    wire [6:0] difference={1'b0,j[10:5]}-{2'd0,j[4:0]};
    wire stripe_parity=difference==0 || difference==33;
    wire history_ok=magic==32'h4f485831 && eligible && profile &&
         total==1980 && ordinal<1980 && tag[151:128]==24'h061501 &&
         flags=={4'd0,stripe_parity,swap,1'b1,ordinal>=1978} &&
         (ordinal>=1978 ? proof_ok : tag[127:0]==0);
    wire header_ok=dimensions && (from_history ? history_ok : (original_ok || parity_ok));
    wire ending=state==SENDING && !present;
    wire bad=abort || conflict || (active && repair!=repair_enabled) ||
             (present && (length>=1402 || bad_prefix || (length==114 && !header_ok))) ||
             (ending && length!=1402);

    // Delay the last octet until the actual end has been observed. An
    // overlong packet cannot leave behind a complete, valid-looking FCS.
    reg pending_en;
    reg [7:0] pending_octet;
    always @(posedge tx)begin
        if(trst)begin
            state<=POLL_LIVE;phase<=NEW_FRAME;fault<=0;timer<=0;
            length<=0;pending_en<=0;tx_en<=0;octet<=0;
            from_history<=0;repair<=0;have_frame<=0;expected<=0;ninth<=0;
            credit<=0;live_packets<=0;still_packets<=0;cut_packets<=0;
            frame_stills<=0;parity_packets<=0;frames<=0;
        end else if(bad || fault)begin
            tx_en<=0;pending_en<=0;fault<=1;credit<=0;
            if(!fault)cut_packets<=cut_packets+1'b1;
        end else begin
            pending_en<=present;pending_octet<=selected;
            tx_en<=pending_en;octet<=pending_octet;
            if(present)begin
                length<=length+1'b1;
                if(length>=50 && length<=113)tag<={tag[503:0],selected};
            end else length<=0;
            case(state)
                POLL_LIVE:begin state<=WAIT_LIVE;timer<=3;end
                POLL_HISTORY:begin state<=WAIT_HISTORY;timer<=3;end
                WAIT_LIVE,WAIT_HISTORY:begin
                    if(present)begin
                        state<=SENDING;
                        from_history<=still_en;
                    end else if(timer!=0)timer<=timer-1'b1;
                    else if(state==WAIT_LIVE && eligible)state<=POLL_HISTORY;
                    else state<=POLL_LIVE;
                end
                SENDING:if(ending)begin
                    state<=IFG;timer<=10;
                    if(from_history)begin
                        still_packets<=still_packets+1'b1;
                        frame_stills<=frame_stills+1'b1;
                        credit<=frame_stills==191 ? 2'd0 : credit-1'b1;
                    end else if(phase==PARITIES)begin
                        parity_packets<=parity_packets+1'b1;
                        if(ordinal==29)begin
                            frames<=frames+1'b1;
                            phase<=NEW_FRAME;
                        end else expected<=expected+1'b1;
                    end else begin
                        live_packets<=live_packets+1'b1;
                        if(phase==NEW_FRAME)begin
                            have_frame<=1;seq<=packet_seq;identity<=tag[415:160];
                            swap<=flags[2];repair<=repair_enabled;
                            phase<=ORIGINALS;expected<=1;
                            frame_stills<=0;credit<=0;ninth<=1;
                        end else begin
                            if(ninth==8)begin
                                ninth<=0;
                                if(credit<2 && frame_stills<192)credit<=credit+1'b1;
                            end else ninth<=ninth+1'b1;
                            if(last_original)begin
                                certificate<=tag[127:0];
                                expected<=0;
                                if(repair)phase<=PARITIES;
                                else begin phase<=NEW_FRAME;frames<=frames+1'b1;end
                            end else expected<=expected+1'b1;
                        end
                    end
                end
                IFG:if(timer!=0)timer<=timer-1'b1;
                    else state<=eligible ? POLL_HISTORY : POLL_LIVE;
                default:begin fault<=1;state<=POLL_LIVE;end
            endcase
        end
    end
endmodule
