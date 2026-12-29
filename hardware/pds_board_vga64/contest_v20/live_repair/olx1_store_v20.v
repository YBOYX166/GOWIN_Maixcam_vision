// TX-domain sidecar. Inputs describe only words actually consumed by the
// OSH4 MAC. begin_packet precedes data. retire may coincide with word 255.
// hold blocks a new original until the terminal decision and parity drain.
module olx1_store_v20 (
    input wire tx,trst,enable,abort,
    input wire begin_packet,valid,retire,
    input wire [383:0] header,
    input wire [127:0] tail,
    input wire [7:0] index,
    input wire [39:0] payload,
    output wire hold,
    output reg request,rejected,completed,
    // Same synchronous read timing and byte order as osh4_mac_v20.
    input wire [3:0] tag_addr,
    output reg [31:0] tag_word,
    input wire [7:0] addr,
    output wire [39:0] word,
    output reg [127:0] proof,
    input wire parity_done
);
    reg tracking,opened,sealing,have_start;
    reg [15:0] ordinal;
    reg [4:0] column,send_column;
    reg [8:0] count;
    reg [31:0] sequence_id,crc;
    reg [19:0] invalid,excluded;
    reg [255:0] identity;
    reg swap;
    assign hold=sealing || request;

    // The identity contains width through line_r inclusive. All 1800
    // original headers must agree, including on the swap bit.
    wire [15:0] packet=header[319:304];
    wire first=packet==0;
    wire terminal=packet==16'd1799;
    wire [31:0] delta_id=header[351:320]-sequence_id;
    wire [63:0] delta_tick=header[191:128]-identity[159:96];
    wire fresh=!have_start || (identity[95:64]==header[127:96] &&
               delta_id!=0 && !delta_id[31] && delta_tick!=0 && !delta_tick[63]);
    wire [15:0] left_line=header[63:48],right_line=header[47:32];
    wire [15:0] shorter=left_line<right_line ? left_line : right_line;
    wire [15:0] gap=left_line<right_line ? right_line-left_line : left_line-right_line;
    wire [31:0] abs_dt=header[95] ? ~header[95:64]+1'b1 : header[95:64];
    wire same=tracking && packet==ordinal && header[351:320]==sequence_id &&
              header[287:32]==identity && header[26]==swap;
    wire format_ok=header[383:352]==32'h4f534834 && packet<1800 &&
              header[303:256]=={16'd1800,16'd1280,16'd720} &&
              header[255:224]!=0 && header[223:192]!=0 && header[127:96]!=0 &&
              shorter>=16 && gap<=4 && abs_dt<={16'd0,shorter} &&
              header[31:0]=={5'd0,header[26],1'b0,terminal,8'd6,8'd20,8'd1} &&
              (terminal || tail==0) && (first ? fresh : same);

    // A copy of the source exposure check covers the actual TX RAM data.
    // Codes 0 and 6144 are invalid. Other codes above 6143 are illegal.
    wire [12:0] qa=payload[12:0],qb=payload[28:16];
    wire bad_a=qa==0 || qa==6144,bad_b=qb==0 || qb==6144;
    wire skip_a=bad_a || !payload[13] || payload[14];
    wire skip_b=bad_b || !payload[29] || payload[30];
    wire [31:0] crc_next;
    osh4_crc40_v20 digest(crc,payload,crc_next);
    wire cert_ok=proof=={~crc,12'd0,invalid,12'd0,excluded,proof[31:0]} &&
                 proof[31:0]!=0 && invalid<=excluded && excluded<=20'd921600;
    wire collision=hold && (begin_packet || valid || retire);
    wire malformed=collision || (parity_done && !request) ||
        (begin_packet && (opened || valid || retire || !format_ok)) ||
        (valid && (!opened || count[8] || index!=count[7:0] || qa>6144 || qb>6144)) ||
        (retire && (!opened || count!=(valid ? 9'd255 : 9'd256)));
    wire cut=abort || !enable || malformed;

    // A 7680 x 40 simple dual-port RAM. A synchronous read is followed
    // by a registered-address write, one word per clock. In the first
    // sweep the previous contents are ignored, even after an interrupted
    // frame. Consecutive original words never alias the pending write.
    (* syn_ramstyle="block_ram" *) reg [39:0] sums[0:7679];
    wire [12:0] incoming={column,index};
    wire [12:0] read_addr=request ? {send_column,addr} : incoming;
    reg [39:0] old_value,delayed;
    reg [12:0] delayed_addr;
    reg write_en,overwrite,final_word,final_written;
    wire final_commit=write_en && final_word && delayed_addr=={5'd29,8'hff};
    assign word=old_value;
    always @(posedge tx)begin
        old_value<=sums[read_addr];
        if(write_en)sums[delayed_addr]<=overwrite ? delayed : old_value^delayed;
    end
    always @(posedge tx)begin
        write_en<=!trst && !cut && valid;
        if(valid)begin
            delayed<=payload;
            delayed_addr<=incoming;
            overwrite<=ordinal<30;
            final_word<=ordinal==1799 && index==8'hff;
        end
        if(trst || cut || (begin_packet && first))final_written<=0;
        else if(final_commit)final_written<=1;
    end

    // e.g. p29[255] may be written on this very sealing edge. No MAC
    // request is visible until the write and all four checks have retired.
    always @(posedge tx)begin
        rejected<=0;
        completed<=0;
        if(trst || cut)begin
            tracking<=0;opened<=0;sealing<=0;request<=0;
            ordinal<=0;column<=0;send_column<=0;count<=0;
            if(trst)have_start<=0;
            else rejected<=tracking || hold || (enable && malformed);
        end else if(sealing)begin
            sealing<=0;tracking<=0;
            if(cert_ok && (final_written || final_commit) && column==29 && count==256)begin
                send_column<=0;
                request<=1;
            end else rejected<=1;
        end else if(request)begin
            if(parity_done)begin
                if(send_column==29)begin
                    request<=0;
                    completed<=1;
                end else send_column<=send_column+1'b1;
            end
        end else if(begin_packet)begin
            opened<=1;count<=0;
            if(first)begin
                rejected<=tracking;
                tracking<=1;have_start<=1;
                sequence_id<=header[351:320];identity<=header[287:32];swap<=header[26];
                ordinal<=0;column<=0;crc<=32'hffffffff;invalid<=0;excluded<=0;
            end
            if(terminal)proof<=tail;
        end else begin
            if(valid)begin
                count<=count+1'b1;
                crc<=crc_next;
                invalid<=invalid+{19'd0,bad_a}+{19'd0,bad_b};
                excluded<=excluded+{19'd0,skip_a}+{19'd0,skip_b};
            end
            if(retire)begin
                opened<=0;
                if(ordinal==1799)sealing<=1;
                else begin
                    ordinal<=ordinal+1'b1;
                    column<=column==29 ? 5'd0 : column+1'b1;
                end
            end
        end
    end

    // Only the twelve application tag words differ from an original.
    // The existing MAC serializes proof, payload, UDP CRC and Ethernet FCS.
    always @(posedge tx)begin
        case(tag_addr)
            0: tag_word<=32'h4f4c5831;
            1: tag_word<=sequence_id;
            2: tag_word<={11'd0,send_column,16'd30};
            3: tag_word<=identity[255:224];
            4: tag_word<=identity[223:192];
            5: tag_word<=identity[191:160];
            6: tag_word<=identity[159:128];
            7: tag_word<=identity[127:96];
            8: tag_word<=identity[95:64];
            9: tag_word<=identity[63:32];
            10:tag_word<=identity[31:0];
            11:tag_word<={5'b00001,swap,2'b00,8'd6,8'd20,8'd1};
            default:tag_word<=0;
        endcase
    end
endmodule
