// Experimental OHX1 history-only source. No changes to OSH4 LIVE.
// DDR tuple -> one 1348-byte UDP payload at a time, synchronous valid/ready.
// A packet RAM + asynchronous bridge to the existing GMII scheduler belongs
// downstream. tx_* here is NOT a combinational 125 MHz Ethernet interface.
// Production GROUPS=60. Simulation can exercise 12 rows using GROUPS=1.
module ohx1_history_v20 #(
    parameter integer GROUPS = 60
)(
    input wire clk, rst,
    input wire s_valid, s_sof, s_eol, s_abort, s_commit,
    output wire s_ready, s_complete,  // m_ready, m_complete on osh4_history_v20
    input wire [55:0] s_pixel, // {conf,q6,rect_r,rect_l,raw_r,raw_l}
    input wire [31:0] s_seq, s_session, s_calib, s_epoch, s_ticks,
    input wire [63:0] s_timestamp,
    input wire [31:0] s_dt,
    input wire [15:0] s_line_l, s_line_r,
    input wire s_swap,
    input wire [31:0] s_grid_crc, s_burst, s_first_seq,
    input wire [2:0] s_slot,
    output wire tx_valid, tx_sop, tx_eop,
    output wire [7:0] tx_byte,
    input wire tx_ready,
    output reg done, fault
);
    localparam integer PIXELS = GROUPS*32*480;
    localparam [15:0] HEIGHT = GROUPS*12;
    localparam [15:0] PACKETS = GROUPS*33;
    localparam [2:0] FILL=0, WRITE=1, PREP=2, SEND=3;
    reg [2:0] state;
    reg [19:0] used;
    reg [10:0] x;
    reg [15:0] index;
    reg [5:0] stripe;
    reg [10:0] p, j;
    reg [4:0] lane;
    reg [127:0] samples;
    reg [39:0] extra;
    reg [167:0] block;
    reg commit;
    reg [31:0] seq, session, calib, epoch, age, dt, grid, batch, first;
    reg [63:0] stamp;
    reg [15:0] l, r;
    reg [2:0] slot;
    reg swap;
    reg [31:0] invalid, excluded, full_crc, live_crc;
    reg [15:0] even_code;
    reg [3:0] even_level;
    reg [31:0] packet_crc, trailer;
    reg [671:0] head;

    wire [7:0] conf=s_pixel[55:48];
    wire [15:0] q=s_pixel[47:32];
    wire legal=q < 16'd6144 || q==16'hffff;
    wire coded=q!=0 && q < 16'd6144;
    wire trusted=coded && (conf & 8'h12)==8'h02;
    wire [4:0] missing={conf[6],conf[5],conf[3],conf[2],conf[0]};
    wire [15:0] live_code={conf[7],conf[4],conf[1],q==16'hffff ? 13'd6144 : q[12:0]};
    wire [39:0] pair={s_pixel[23:20],even_level,live_code,even_code};
    wire [31:0] crc7, crc5;
    contest_crc_v9 original(used==0 ? 32'hffffffff : full_crc,s_pixel,crc7);
    osh4_crc40_v20 compact(used==1 ? 32'hffffffff : live_crc,pair,crc5);

    wire leading=used==0;
    assign s_ready=!rst && !fault && !s_abort && state==FILL && used<PIXELS;
    assign s_complete=!rst && !fault && !s_abort && !commit && used==PIXELS;
    wire take=s_ready && s_valid;
    wire [15:0] min_line=s_line_l<s_line_r ? s_line_l : s_line_r;
    wire [15:0] gap=s_line_l<s_line_r ? s_line_r-s_line_l : s_line_l-s_line_r;
    wire [31:0] skew=s_dt[31] ? ~s_dt+1'b1 : s_dt;
    wire bad_start=leading && (s_session==0 || s_calib==0 || s_epoch==0 ||
                   s_burst==0 || s_seq!=s_first_seq+{29'd0,s_slot} ||
                   min_line<16 || gap>4 || skew>{16'd0,min_line});
    wire malformed=take && (s_sof!=leading || s_eol!=(x==1279) || !legal || bad_start);
    // DDR asserts m_valid across stalls. Replacing or withdrawing even
    // one offered sample would shift every subsequent source coordinate.
    reg hold;
    reg [57:0] locked;
    wire [57:0] offer={s_sof,s_eol,s_pixel};
    wire changed=hold && (!s_valid || offer!=locked);
    wire premature=s_commit && (commit || s_ticks==0 ||
                       !(used==PIXELS || (take && used==PIXELS-1)));
    wire poison=s_abort || malformed || premature || changed;
    wire parity=stripe==32;
    // Both final data AND its parity carry the complete exposure certificate.
    wire terminal=index>=PACKETS-2;
    wire [7:0] flags={4'd0,parity,swap,1'b1,terminal};
    wire [127:0] tail=terminal ? {~full_crc,invalid,excluded,age} : 128'd0;
    wire [671:0] metadata={
        32'h4f485831,seq,index,PACKETS,16'd1280,HEIGHT,calib,epoch,stamp,
        session,dt,l,r,flags,8'd6,8'd21,8'd1,tail,
        grid,batch,first,5'd0,slot,8'd8,16'd0,terminal ? ~live_crc : 32'd0
    };
    assign tx_valid=state==SEND && !rst && !fault && !poison;
    assign tx_sop=tx_valid && j==0;
    assign tx_eop=tx_valid && j==1347;

    // One write-only phase followed by read-only delivery. The accumulated
    // parity word at address p is written at t+1. The next access is p+1.
    (* syn_ramstyle="block_ram" *) reg [7:0] payload[0:1259];
    (* syn_ramstyle="block_ram" *) reg [7:0] recovery[0:1259];
    reg [7:0] pixel_out, xor_out, data_d;
    reg [10:0] p_d;
    reg fresh, pending;
    wire fire=tx_valid && tx_ready;
    wire writing=state==WRITE && !poison && !rst && !fault;
    wire [10:0] read_at=j<84 || j>=1344 || (j==1343 && fire) ?
                        11'd0 : j-11'd84+{10'd0,fire};
    wire [10:0] address=writing ? p : read_at;
    always @(posedge clk) begin
        if(writing) payload[p]<=block[7:0];
        pixel_out<=payload[read_at];
        xor_out<=recovery[address];
        if(pending && !rst && !poison && !fault)
            recovery[p_d]<=fresh ? data_d : data_d ^ xor_out;
        pending<=writing;
        fresh<=stripe==0;
        p_d<=p;
        data_d<=block[7:0];
    end
    assign tx_byte=j<84 ? head[671:664] : j<1344 ?
                   (parity ? xor_out : pixel_out) : trailer[31:24];

    function [31:0] update;
        input [31:0] previous;
        input [7:0] byte_in;
        reg [31:0] v;
        integer i;
        begin
            v=previous ^ {24'd0,byte_in};
            for(i=0;i<8;i=i+1)
                v=(v>>1) ^ (v[0] ? 32'hedb88320 : 32'd0);
            update=v;
        end
    endfunction
    wire [31:0] next_crc=update(packet_crc,tx_byte);

    always @(posedge clk) begin
        done<=0;
        if(rst)begin
            state<=FILL; fault<=0; used<=0; x<=0; hold<=0;
            index<=0; stripe<=0; p<=0; j<=0; lane<=0; commit<=0;
        end else if(fault || poison)begin
            fault<=1;
        end else begin
            hold<=s_valid && !s_ready;
            if(s_valid && !s_ready)locked<=offer;
            if(s_commit)begin commit<=1; age<=s_ticks; end
            case(state)
                FILL: if(take)begin
                    if(leading)begin
                        seq<=s_seq; session<=s_session; calib<=s_calib; epoch<=s_epoch;
                        stamp<=s_timestamp; dt<=s_dt; l<=s_line_l; r<=s_line_r;
                        swap<=s_swap; grid<=s_grid_crc; batch<=s_burst;
                        first<=s_first_seq; slot<=s_slot;
                    end
                    invalid<=(leading ? 0 : invalid)+!coded;
                    excluded<=(leading ? 0 : excluded)+!trusted;
                    full_crc<=crc7;
                    if(!used[0])begin
                        even_code<=live_code;
                        even_level<=s_pixel[23:20];
                    end else live_crc<=crc5;
                    used<=used+1'b1;
                    x<=s_eol ? 0 : x+1'b1;
                    samples<={s_pixel[15:0],samples[127:16]};
                    extra<={missing,extra[39:5]};
                    if(used[2:0]==7)begin
                        block<={missing,extra[39:5],s_pixel[15:0],samples[127:16]};
                        state<=WRITE;
                        lane<=0;
                    end
                end
                WRITE: begin
                    block<={8'd0,block[167:8]};
                    lane<=lane+1'b1;
                    if(p==1259)begin
                        p<=0;
                        state<=PREP;
                    end else begin
                        p<=p+1'b1;
                        if(lane==20)state<=FILL;
                    end
                end
                PREP: if(!terminal || commit)begin
                    head<=metadata;
                    packet_crc<=32'hffffffff;
                    j<=0;
                    state<=SEND;
                end
                SEND: if(fire)begin
                    if(j<84)head<={head[663:0],8'd0};
                    if(j<1344)packet_crc<=next_crc;
                    if(j==1343)trailer<=~next_crc;
                    else if(j>1343)trailer<={trailer[23:0],8'd0};
                    if(j==1347)begin
                        j<=0;
                        if(index==PACKETS-1)begin
                            state<=FILL; used<=0; x<=0;
                            index<=0; stripe<=0; commit<=0;
                            done<=1;
                        end else begin
                            index<=index+1'b1;
                            stripe<=parity ? 0 : stripe+1'b1;
                            state<=stripe==31 ? PREP : FILL;
                        end
                    end else j<=j+1'b1;
                end
                default: fault<=1;
            endcase
        end
    end
endmodule
