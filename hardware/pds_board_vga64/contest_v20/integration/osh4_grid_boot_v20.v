// Synchronous, 30108-byte ROM. 81 * 46 * 8 payload bytes in thirty V9
// packets (29 * 1034 + 122). Wait for ACK after each and final seal.
module osh4_grid_boot_v20 #(parameter [31:0] EXPECT_CRC=0)(
    input wire clk,rst,ack,installed,grid_error,
    output wire [14:0] address,input wire [7:0] data,
    output wire valid,sop,eop,output wire [7:0] payload,
    output wire ready,failed,
    output wire [31:0] measured_crc,
    output reg [14:0] node_bytes,
    output wire [4:0] acked_chunks
);
    localparam [2:0] FETCH=0,SEND=1,WAIT_ACK=2,SEAL=3,DONE=4,ERROR=5;
    reg [2:0] state;
    reg [14:0] cursor;
    reg [10:0] index;
    reg [4:0] packet;
    reg [14:0] age;
    reg [31:0] accum;
    function [31:0] digest;
        input [31:0] current;
        input [7:0] sample;
        integer i;
        reg [31:0] v;
        begin
            v=current^{24'd0,sample};
            for(i=0;i<8;i=i+1)
                v=(v>>1)^({32{v[0]}} & 32'hedb88320);
            digest=v;
        end
    endfunction
    assign measured_crc=~accum;
    assign acked_chunks=packet;
    always @(posedge clk)begin
        if(rst)begin accum<=32'hffffffff;node_bytes<=0;end
        else if(valid && index>=8 && index<(packet==29 ? 120 : 1032))begin
            accum<=digest(accum,data);
            node_bytes<=node_bytes+1'b1;
        end
    end
    assign valid=state==SEND;
    assign sop=valid && index==0;
    assign eop=valid && index==(packet==29 ? 121 : 1033);
    assign address=cursor+{14'd0,valid};
    assign payload=data;
    assign ready=state==DONE && installed && !grid_error;
    assign failed=state==ERROR || grid_error;
    always @(posedge clk)begin
        if(rst)begin state<=FETCH;cursor<=0;index<=0;packet<=0;age<=0;end
        else if(grid_error || &age)state<=ERROR;
        else case(state)
            FETCH:state<=SEND;
            SEND:begin
                cursor<=cursor+1'b1;
                index<=index+1'b1;
                if(eop)begin index<=0;age<=0;state<=WAIT_ACK;end
            end
            WAIT_ACK:begin
                age<=age+1'b1;
                if(ack)begin
                    state<=packet==29 ? SEAL : FETCH;
                    packet<=packet+1'b1;age<=0;
                end
            end
            SEAL:begin
                age<=age+1'b1;
                if(installed && cursor==30108 && packet==30)begin
                    age<=0;
                    state<=(node_bytes==29808 && measured_crc==EXPECT_CRC) ? DONE : ERROR;
                end
            end
            DONE:if(!installed)state<=ERROR;
            default:state<=ERROR;
        endcase
    end
endmodule
