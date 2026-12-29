// Shared original/parity MAC. Its registered RAM outputs still obey the
// osh4_stream_v20 timing. The tap observes address advances, never wall time.
module olx1_mac_v20 #(
    parameter [47:0] SRC_MAC=0,DST_MAC=0,
    parameter [31:0] SRC_IP=0,DST_IP=0,
    parameter [15:0] PORT=16'd52010
)(
    input wire tx,trst,start,
    input wire [127:0] tail,
    output wire [3:0] tag_addr,
    input wire [31:0] tag_word,
    output wire [7:0] addr,
    input wire [39:0] word,
    output wire busy,done,en,
    output wire [7:0] data,
    input wire enable,abort,tx_pause,
    // Original monitor and arbitration ports to olx1_store_v20.
    output wire begin_packet,valid,retire,cut,
    output wire [383:0] header,
    output reg [127:0] original_tail,
    output reg [7:0] index,
    input wire hold,request,
    input wire [31:0] parity_tag,
    input wire [39:0] parity_word,
    input wire [127:0] proof,
    output wire parity_done,
    output reg parity
);
    wire mac_busy,mac_done,mac_en;
    reg tap;
    reg [3:0] previous_tag;
    reg [351:0] prefix;
    wire next_tag=tap && !mac_done && previous_tag!=tag_addr;
    assign valid=tap && !mac_done && index!=addr;
    assign header={prefix,tag_word};
    assign begin_packet=next_tag && previous_tag==11;
    assign retire=tap && mac_done;
    assign cut=abort || (start && busy) ||
        (next_tag && (previous_tag>=12 || tag_addr!=previous_tag+1'b1)) ||
        (valid && addr!=index+1'b1);

    assign busy=mac_busy || hold || parity;
    assign done=mac_done && !parity;
    assign parity_done=mac_done && parity;
    wire original=start && !busy;
    wire repair=request && enable && !cut && !tx_pause && !parity && !mac_done && !mac_busy;
    wire cancel=parity && (!enable || cut);
    assign en=mac_en && !cancel;

    // After addr increments, the one-cycle synchronous word still holds
    // the preceding address. This includes the wrap 255 -> 0. The idle
    // tag read at address 2 is outside the monitored interval.
    always @(posedge tx)begin
        if(trst || cancel)parity<=0;
        else if(repair)parity<=1;
        else if(mac_done)parity<=0;
        if(trst || !enable || cut)tap<=0;
        else if(original)begin
            tap<=1;previous_tag<=0;index<=0;
            original_tail<=tail;
        end else if(tap)begin
            if(next_tag)begin
                previous_tag<=tag_addr;
                prefix<={prefix[319:0],tag_word};
            end
            if(valid)index<=addr;
            if(mac_done)tap<=0;
        end
    end

    osh4_mac_v20 #(.SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),
        .SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(PORT)) mac(
        .tx(tx),.trst(trst || cancel),.start(original || repair),
        .tail(repair ? proof : tail),.tag_addr(tag_addr),
        .tag_word(parity ? parity_tag : tag_word),.addr(addr),
        .word(parity ? parity_word : word),
        .busy(mac_busy),.done(mac_done),.en(mac_en),.data(data));
endmodule
