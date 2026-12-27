// One-clock synchronous reads, fixed IPv4 datagrams (no VLAN, no fragments).
// Upstream must keep the selected slot stable until done. Output is GMII.
// The stream CRC protects RAM contents separately from these two wire CRCs.
module osh4_mac_v20 #(
    parameter [47:0] SRC_MAC=0, DST_MAC=0,
    parameter [31:0] SRC_IP=0, DST_IP=0,
    parameter [15:0] PORT=16'd52010
)(
    input wire tx,trst,start,
    input wire [127:0] tail,
    output wire [3:0] tag_addr,
    input wire [31:0] tag_word,
    output reg [7:0] addr,
    input wire [39:0] word,
    output reg busy,done,en,
    output reg [7:0] data
);
    localparam [15:0] IP_BYTES=16'd1376, UDP_BYTES=16'd1356;
    function [15:0] checksum;
        input [31:0] src,dst;
        reg [19:0] total;
        reg [16:0] fold;
        begin
            total=20'h04500+{4'd0,IP_BYTES}+20'h04000+20'h04011+
                  {4'd0,src[31:16]}+{4'd0,src[15:0]}+
                  {4'd0,dst[31:16]}+{4'd0,dst[15:0]};
            fold={1'b0,total[15:0]}+{13'd0,total[19:16]};
            checksum=~(fold[15:0]+{15'd0,fold[16]});
        end
    endfunction
    localparam [399:0] PREFIX={
        64'h55555555555555d5,DST_MAC,SRC_MAC,16'h0800,
        16'h4500,IP_BYTES,16'd0,16'h4000,16'h4011,checksum(SRC_IP,DST_IP),
        SRC_IP,DST_IP,PORT,PORT,UDP_BYTES,16'd0};
    localparam [10:0] APP=50, END_TAG=98, PIXELS=114, TRAILER=1394,
                      FCS=1398, END_FCS=1402, RELEASE=1412;
    function [31:0] step;
        input [31:0] c;
        input [7:0] b;
        integer i;
        reg [31:0] a;
        begin
            a=c;
            for(i=0;i<8;i=i+1)
                a=(a>>1)^((a[0]^b[i]) ? 32'hedb88320 : 32'd0);
            step=a;
        end
    endfunction

    // Read ordinal/count (word 2) during idle. During the prefix, prefetch
    // word 0. A request for the next word is issued on byte 0 of each group.
    reg [3:0] head;
    assign tag_addr=busy ? head : 4'd2;
    reg [10:0] pos;
    reg [2:0] phase;
    reg [399:0] ethernet;
    reg [23:0] tag_left;
    reg [127:0] cert;
    reg [31:0] rest;
    reg [7:0] oct;
    reg a_en,a_body,a_tail,a_eth,a_fcs;
    always @(posedge tx)begin
        if(trst)begin
            busy<=0;done<=0;pos<=0;phase<=0;head<=0;addr<=0;oct<=0;
            a_en<=0;a_body<=0;a_tail<=0;a_eth<=0;a_fcs<=0;
        end else begin
            done<=0;
            a_en<=busy && pos<END_FCS;
            a_body<=busy && pos>=APP && pos<TRAILER;
            a_tail<=busy && pos>=TRAILER && pos<FCS;
            a_eth<=busy && pos>=8 && pos<FCS;
            a_fcs<=busy && pos>=FCS && pos<END_FCS;
            if(start && !busy)begin
                ethernet<=PREFIX;cert<=tail;pos<=0;phase<=0;head<=0;addr<=0;busy<=1;
            end else if(busy)begin
                if(pos<APP)begin
                    oct<=ethernet[399:392];ethernet<={ethernet[391:0],8'd0};
                end else if(pos<END_TAG)begin
                    if(phase==0)begin
                        oct<=tag_word[31:24];tag_left<=tag_word[23:0];head<=head+1'b1;
                    end else begin
                        oct<=tag_left[23:16];tag_left<={tag_left[15:0],8'd0};
                    end
                    phase<=phase==3 ? 3'd0 : phase+1'b1;
                end else if(pos<PIXELS)begin
                    oct<=cert[127:120];cert<={cert[119:0],8'd0};
                end else if(pos<TRAILER)begin
                    if(phase==0)begin
                        oct<=word[7:0];rest<=word[39:8];addr<=addr+1'b1;
                    end else begin
                        oct<=rest[7:0];rest<={8'd0,rest[31:8]};
                    end
                    phase<=phase==4 ? 3'd0 : phase+1'b1;
                end
                if(pos==RELEASE)begin busy<=0;done<=1;end
                else pos<=pos+1'b1;
            end
        end
    end

    // Stage the UDP application CRC and Ethernet FCS separately. They have
    // different byte order and coverage. No two CRC feedback arcs in series.
    reg [31:0] app_crc,eth_crc;
    reg [7:0] wire_oct;
    reg b_en,b_eth,b_fcs;
    always @(posedge tx)begin
        if(trst)begin
            app_crc<=32'hffffffff;eth_crc<=32'hffffffff;
            b_en<=0;b_eth<=0;b_fcs<=0;wire_oct<=0;en<=0;data<=0;
        end else begin
            b_en<=a_en;b_eth<=a_eth;b_fcs<=a_fcs;
            wire_oct<=a_tail ? ~app_crc[31:24] : oct;
            if(a_body)app_crc<=step(app_crc,oct);
            else if(a_tail)app_crc<=app_crc<<8;
            else app_crc<=32'hffffffff;
            en<=b_en;
            data<=b_fcs ? ~eth_crc[7:0] : wire_oct;
            if(b_eth)eth_crc<=step(eth_crc,wire_oct);
            else if(b_fcs)eth_crc<=eth_crc>>8;
            else eth_crc<=32'hffffffff;
        end
    end
endmodule
