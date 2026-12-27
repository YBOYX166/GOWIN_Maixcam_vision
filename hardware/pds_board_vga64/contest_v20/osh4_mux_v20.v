// Standalone packet scheduler for two unmodified osh4_stream_v20 queues.
// LIVE gets the first poll after every packet. Each ninth complete LIVE
// packet earns one replay opportunity, up to 192 per distinct LIVE frame.
// At most two credits are retained. No carry-over at the next ordinal 0.
// Pausing a queue affects grant only. A started datagram is never sliced.
//
// Both queues must share tx, trst and link. tie m_still to 0 on LIVE and
// 1 on STILL. Four response clocks include the MAC's three pipeline stages.
module osh4_mux_v20(
    input wire tx,trst,
    input wire live_en,still_en,
    input wire [7:0] live_octet,still_octet,
    output wire live_pause,still_pause,
    output reg tx_en,output reg [7:0] octet,
    output reg fault,
    output reg [31:0] live_packets,still_packets,cut_packets,
    output reg [7:0] frame_stills
);
    localparam [2:0] POLL_LIVE=0, WAIT_LIVE=1, POLL_STILL=2, WAIT_STILL=3,
                     SENDING=4, IFG=5;
    reg [2:0] state;
    reg [3:0] timer;
    reg [1:0] credit;
    reg [10:0] length;
    reg [15:0] ordinal,due;
    reg from_still,mode_bit;
    wire conflict=(live_en && still_en) ||
                  (live_en && !(state==WAIT_LIVE || (state==SENDING && !from_still))) ||
                  (still_en && !(state==WAIT_STILL || (state==SENDING && from_still)));
    wire present=live_en || still_en;
    wire [7:0] selected=live_en ? live_octet : still_octet;
    assign live_pause=trst || fault || state!=POLL_LIVE;
    assign still_pause=trst || fault || state!=POLL_STILL;
    always @(posedge tx)begin
        if(trst)begin
            tx_en<=0;octet<=0;fault<=0;length<=0;credit<=0;timer<=0;
            state<=POLL_LIVE;ordinal<=0;due<=16'hffff;
            from_still<=0;mode_bit<=0;frame_stills<=0;
            live_packets<=0;still_packets<=0;cut_packets<=0;
        end else begin
            tx_en<=present && !conflict && !fault;
            octet<=selected;
            if(conflict)fault<=1;
            if(present)begin
                length<=length+1'b1;
                // Application header bytes 8..9 and 44, after Ethernet/IPv4/UDP.
                if(length==58)ordinal[15:8]<=selected;
                if(length==59)ordinal[7:0]<=selected;
                if(length==94)mode_bit<=selected[1];
            end else length<=0;
            case(state)
                POLL_LIVE:begin state<=WAIT_LIVE;timer<=3;end
                POLL_STILL:begin state<=WAIT_STILL;timer<=3;end
                WAIT_LIVE,WAIT_STILL:begin
                    if(present)begin
                        state<=SENDING;from_still<=still_en;
                        if(still_en)credit<=credit-1'b1;
                    end else if(timer!=0)timer<=timer-1'b1;
                    else if(state==WAIT_LIVE && credit!=0)state<=POLL_STILL;
                    else state<=POLL_LIVE;
                end
                SENDING:if(!present)begin
                    // Include the local MAC's retire cycle before polling
                    // again. This also leaves a full IFG on a queue switch.
                    state<=IFG;timer<=10;
                    if(length!=1402)begin
                        cut_packets<=cut_packets+1'b1;credit<=0;due<=16'hffff;
                    end else if(mode_bit!=from_still)fault<=1;
                    else if(from_still)begin
                        still_packets<=still_packets+1'b1;
                        if(frame_stills>=192)fault<=1;
                        frame_stills<=frame_stills+1'b1;
                    end else begin
                        live_packets<=live_packets+1'b1;
                        if(ordinal==0)begin
                            frame_stills<=0;credit<=0;due<=8;
                        end else if(ordinal==due && due<1728)begin
                            if(credit<2)credit<=credit+1'b1;
                            due<=due+16'd9;
                        end
                    end
                end
                IFG:if(timer==0)state<=POLL_LIVE;
                     else timer<=timer-1'b1;
                default:begin fault<=1;state<=POLL_LIVE;end
            endcase
        end
    end
endmodule
