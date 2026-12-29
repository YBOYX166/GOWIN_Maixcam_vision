// Opt-in replacement for the LIVE queue's osh4_mac_v20 instance only.
// All added inputs belong to tx. The scheduler must distinguish parity
// from original grants and must not let a parity retirement pop the FIFO.
module olx1_sender_v20 #(
    parameter [47:0] SRC_MAC=0,DST_MAC=0,
    parameter [31:0] SRC_IP=0,DST_IP=0,
    parameter [15:0] PORT=16'd52010,
    parameter ALLOW_OLX1=1'b0
)(
    input wire tx,trst,start,
    input wire [127:0] tail,
    output wire [3:0] tag_addr,
    input wire [31:0] tag_word,
    output wire [7:0] addr,
    input wire [39:0] word,
    output wire busy,done,en,
    output wire [7:0] data,
    input wire negotiated,abort,tx_pause,
    output wire pending,parity,rejected,completed
);
    wire enable=ALLOW_OLX1 && negotiated;
    wire begin_packet,valid,retire,cut,request,parity_done;
    wire [383:0] header;
    wire [127:0] original_tail,proof;
    wire [7:0] index;
    wire [31:0] parity_tag;
    wire [39:0] parity_word;

    olx1_mac_v20 #(.SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),
        .SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(PORT)) shared_mac(
        .tx(tx),.trst(trst),.start(start),.tail(tail),.tag_addr(tag_addr),
        .tag_word(tag_word),.addr(addr),.word(word),.busy(busy),.done(done),
        .en(en),.data(data),.enable(enable),.abort(abort),.tx_pause(tx_pause),
        .begin_packet(begin_packet),.valid(valid),.retire(retire),.cut(cut),
        .header(header),.original_tail(original_tail),.index(index),
        .hold(pending),.request(request),.parity_tag(parity_tag),
        .parity_word(parity_word),.proof(proof),.parity_done(parity_done),.parity(parity));
    olx1_store_v20 store(
        .tx(tx),.trst(trst),.enable(enable),.abort(cut),
        .begin_packet(begin_packet),.valid(valid),.retire(retire),
        .header(header),.tail(original_tail),.index(index),.payload(word),
        .hold(pending),.request(request),.rejected(rejected),.completed(completed),
        .tag_addr(tag_addr),.tag_word(parity_tag),.addr(addr),.word(parity_word),
        .proof(proof),.parity_done(parity_done));
endmodule
