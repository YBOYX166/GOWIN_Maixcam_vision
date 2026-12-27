// Optional 54 MHz recorder storage for the existing OSH4 history owner.
// The packet format, native DDR beat, CRC, address and arbitration are unchanged.
// A four-pixel beat arrives at most once in four cycles. The earliest pop
// after a pop is three cycles later (address, write data, next free cycle).
module osh4_record_bank_v20(
    input wire clk,rst,
    input wire push,pop,
    input wire [7:0] write_slot,read_slot,
    input wire [255:0] in_beat,
    output wire [255:0] out_beat,
    input wire [2:0] frame,
    input wire first,last,load,
    input wire [256:0] fields,
    input wire [31:0] age,
    output reg [256:0] header,
    output reg [31:0] ticks
);
    // One simple-dual-port 512x128 array. Low and high halves are consecutive.
    // An empty queue may be popped on the cycle immediately after its first
    // push. This reads the even half while the odd half is being written.
    // A full queue may be refilled immediately after a pop. This writes the
    // even half while the old odd half is being read. Both cases are disjoint.
    (* syn_ramstyle="block_ram" *) reg [127:0] memory[0:511];
    reg put_odd,get_odd;
    reg [7:0] w,r;
    reg [127:0] upper,returned,lower;
    wire [8:0] wa=put_odd ? {w,1'b1} : {write_slot,1'b0};
    wire [8:0] ra=get_odd ? {r,1'b1} : {read_slot,1'b0};
    wire [127:0] data=put_odd ? upper : in_beat[127:0];
    wire we=push || put_odd;
    wire re=pop || get_odd;
    always @(posedge clk)begin
        if(rst)begin
            put_odd<=0;get_odd<=0;
        end else begin
            put_odd<=push;get_odd<=pop;
        end
        if(push)begin
            upper<=in_beat[255:128];
            w<=write_slot;
        end
        if(pop)r<=read_slot;
        if(get_odd)lower<=returned;
    end
    always @(posedge clk)begin
        if(we)memory[wa]<=data;
        if(re)returned<=memory[ra];
    end
    // First half is consumed in WA, second half by the start of WD. No
    // early sampling in WA is permitted by the local bridge contract.
    assign out_beat={returned,lower};

    // Only eight descriptors. Preserve all dynamic and constant fields,
    // including the capture-time session, epoch, camera order and age.
    wire [288:0] slots[0:7];
    genvar k;
    generate for(k=0;k<8;k=k+1)begin:descriptor
        reg [256:0] saved;
        reg [31:0] saved_age;
        always @(posedge clk)begin
            if(first && frame==k)saved<=fields;
            if(last && frame==k)saved_age<=age;
        end
        assign slots[k]={saved,saved_age};
    end endgenerate
    always @(posedge clk)if(load){header,ticks}<=slots[frame];
endmodule
