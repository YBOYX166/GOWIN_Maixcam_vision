"""A storage-only substitution for the sealed OSR3 Guard42 TX queue.

The transform is a pure bytes-to-bytes function. It never writes an existing
tree. The public queue interface and its one TX clock read latency are fixed.
"""
from hashlib import sha256


ORIGINAL = "6afe0d4f9d9440e8305e036659011f495760986bdd6120b36132c78a9bf60831"
CANDIDATE = "91ba2ba4cddc698d7b88c08173a4ebe87d11e13a63d84094e0b8fd6dc5e00f64"


_EDITS = (
    (b"""    // Each slot takes 144 pairs, including unused words after the tail.
    // The slot base (144*i) changes only on a pointer increment.
    (* syn_ramstyle="block_ram" *) reg [71:0] payload[0:DEPTH*144-1];
    (* syn_ramstyle="block_ram" *) reg [95:0] tags[0:DEPTH-1];
    function [AW+7:0] block_base;
        input [AW-1:0] slot;
        begin block_base={1'b0,slot,7'd0}+{4'd0,slot,4'd0};end
    endfunction
""", b"""    // Bank42: each slot owns all 144 pairs. Split the 128+16 ranges
    // before indexing so each true dual-clock array has power-of-two depth.
    (* syn_ramstyle="block_ram" *) reg [71:0] payload0[0:DEPTH*128-1];
    (* syn_ramstyle="block_ram" *) reg [71:0] payload1[0:DEPTH*16-1];
    (* syn_ramstyle="block_ram" *) reg [95:0] tags[0:DEPTH-1];
"""),
    (b"    reg [AW+7:0] wbase,rbase;\n", b""),
    (b"""    wire [AW+7:0] write_at=wbase+{{AW{1'b0}},addr};
    always @(posedge clk)begin
        if(push && odd)payload[write_at]<={encoded,even_word};
""", b"""    always @(posedge clk)begin
        if(push && odd && !addr[7])payload0[{wslot,addr[6:0]}]<={encoded,even_word};
        if(push && odd &&  addr[7])payload1[{wslot,addr[3:0]}]<={encoded,even_word};
"""),
    (b";wbase<=0;", b";"),
    (b";wbase<=block_base(wn[AW-1:0]);", b";"),
    (b"    reg [71:0] datum;\n", b"""    reg [71:0] q0,q1;
    reg hi_q;
    wire [71:0] datum=hi_q ? q1 : q0;
"""),
    (b"""    wire [AW+7:0] read_at=rbase+{{AW{1'b0}},rd};
    always @(posedge tx)begin
        meta<=tags[rslot];
        datum<=payload[read_at];
""", b"""    // Both banks and the select bit sample the same TX request.
    // No additional cycle on either XYZ probes or payload reads.
    always @(posedge tx)begin
        meta<=tags[rslot];
        q0<=payload0[{rslot,rd[6:0]}];
        q1<=payload1[{rslot,rd[3:0]}];
        hi_q<=rd[7];
"""),
    (b";rbase<=0;", b";"),
    (b";rbase<=block_base(rn[AW-1:0]);", b";"),
)


def transform(original: bytes) -> bytes:
    """Reject edits, duplicate transforms, alternate encodings and bad input."""
    if type(original) is not bytes or sha256(original).hexdigest() != ORIGINAL:
        raise ValueError("Bank42 needs the original sealed OSR3 queue")
    result = original
    for old, new in _EDITS:
        if result.count(old) != 1:
            raise ValueError("Bank42 edit site changed")
        result = result.replace(old, new)
    if sha256(result).hexdigest() != CANDIDATE:
        raise ValueError("Bank42 queue differs from the reviewed transform")
    return result
