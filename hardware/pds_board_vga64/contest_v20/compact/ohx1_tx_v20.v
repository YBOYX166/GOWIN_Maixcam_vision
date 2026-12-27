// Optional OHX1 UDP-payload queue. 54 MHz → 125 MHz. Synchronous assertion
// of both resets is required during arm/cancel. Abort or link fault poisons
// the whole burst; no independently re-created application CRC on the MAC.
// tx_pause, tx_en and octet go to osh4_mux_v20's history interface.
module ohx1_tx_v20 #(
    parameter [47:0] SRC_MAC=0, DST_MAC=0,
    parameter [31:0] SRC_IP=0, DST_IP=0,
    parameter [15:0] PORT=16'd52010
)(
    input wire clk, rst, abort,
    input wire valid, sop, eop,
    input wire [7:0] value,
    output wire ready,
    output reg rx_fault,
    input wire tx, trst, link, tx_pause,
    output reg tx_en, output reg [7:0] octet,
    output reg tx_fault,
    output reg [31:0] packets
);
    localparam CONFIG_OK=SRC_MAC!=0 && DST_MAC!=0 && SRC_MAC!=DST_MAC &&
                         SRC_IP!=0 && DST_IP!=0 && SRC_IP!=DST_IP && PORT!=0;
    function [15:0] checksum;
        input [31:0] src, dst;
        reg [19:0] sum;
        reg [16:0] fold;
        begin
            sum=20'h04500+20'd1376+20'h04000+20'h04011+
                {4'd0,src[31:16]}+{4'd0,src[15:0]}+
                {4'd0,dst[31:16]}+{4'd0,dst[15:0]};
            fold={1'b0,sum[15:0]}+{13'd0,sum[19:16]};
            checksum=~(fold[15:0]+{15'd0,fold[16]});
        end
    endfunction
    localparam [399:0] PREFIX={
        64'h55555555555555d5,DST_MAC,SRC_MAC,16'h0800,
        16'h4500,16'd1376,16'd0,16'h4000,16'h4011,checksum(SRC_IP,DST_IP),
        SRC_IP,DST_IP,PORT,PORT,16'd1356,16'd0};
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

    (* syn_ramstyle="block_ram" *) reg [7:0] mem[0:8191];
    reg [2:0] wp, wg, rp, rg;
    (* ASYNC_REG="TRUE" *) reg [2:0] rs1,rs2,ws1,ws2,link_sync,bad_sync;
    wire [2:0] wn=wp+1'b1, rn=rp+1'b1;
    wire full=wg=={~rs2[2:1],rs2[0]};
    wire empty=rg==ws2;
    reg [10:0] offset;
    assign ready=!full && CONFIG_OK && !rst && !rx_fault && !abort;
    wire take=valid && ready;
    wire broken=take && (sop!=(offset==0) || eop!=(offset==1347));
    always @(posedge clk) begin
        if(take)mem[{wp[1:0],offset}]<=value;
        if(rst)begin
            rs1<=0;rs2<=0;wp<=0;wg<=0;offset<=0;rx_fault<=0;
        end else begin
            rs1<=rg;rs2<=rs1;
            if(abort || !CONFIG_OK || broken)rx_fault<=1;
            else if(take)begin
                if(eop)begin
                    offset<=0;
                    wp<=wn;wg<=wn^(wn>>1);
                end else offset<=offset+1'b1;
            end
        end
    end

    reg active,armed;
    reg [10:0] pos;
    reg [399:0] head;
    reg [7:0] data;
    wire [10:0] next_byte=pos>=49 && pos<1397 ? pos-11'd49 : 11'd0;
    wire [7:0] oct=pos<50 ? head[399:392] : data;
    reg [31:0] fcs;
    always @(posedge tx)begin
        data<=mem[{rp[1:0],next_byte}];
        if(trst)begin
            ws1<=0;ws2<=0;link_sync<=0;bad_sync<=0;tx_fault<=0;
            rp<=0;rg<=0;pos<=0;active<=0;armed<=0;tx_en<=0;octet<=0;packets<=0;
        end else begin
            ws1<=wg;ws2<=ws1;
            link_sync<={link_sync[1:0],link};
            bad_sync<={bad_sync[1:0],rx_fault};
            if(link_sync[2])armed<=1;
            if((armed && !link_sync[2]) || bad_sync[2])tx_fault<=1;
            // If a fault arrives mid-frame, finish that physical frame;
            // TX fault blocks the subsequent batch receipt.
            tx_en<=active && pos<1402;
            if(!active)begin
                if(!empty && !tx_fault && !bad_sync[2] && link_sync[2] && !tx_pause)begin
                    active<=1; pos<=0; head<=PREFIX; fcs<=32'hffffffff;
                end
            end else begin
                pos<=pos+1'b1;
                if(pos<50)head<={head[391:0],8'd0};
                if(pos>=8 && pos<1398)fcs<=step(fcs,oct);
                else if(pos>=1398)fcs<=fcs>>8;
                octet<=pos<1398 ? oct : ~fcs[7:0];
                if(pos==1412)begin
                    rp<=rn;rg<=rn^(rn>>1);active<=0;pos<=0;
                    packets<=packets+1'b1;
                end
            end
        end
    end
endmodule
