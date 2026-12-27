// Read-only query plus explicitly authorized sessions at 115200 baud, 8N1.
// 16 bytes big-endian request OHC4, op, version=1, zero16, id, CRC32.
// No implicit capture on power-up, cable insertion, or a malformed request.
module osh4_control_v20 #(
    parameter RAW_ONLY=1'b1, SWAP=1'b0, CANDIDATE=1'b0,
    parameter [7:0] MODE=0, parameter [31:0] BUILD_ID=0,
    parameter [31:0] SRC_IP=0, GRID_ID=0,
    parameter [15:0] PORT=16'd52010, EPOCH=16'd1,
    parameter [9:0] DIV=10'd469
)(
    input wire clk,rst,uart_rx,
    output wire uart_tx,
    input wire link,sensor,grid_ready,available,busy,done,
    input wire [11:0] ddr_errors,
    input wire [3:0] history_fault,captured,replayed,
    input wire [7:0] fault,
    input wire [31:0] issued,
    input wire grid_sealed,grid_fault,
    input wire [31:0] grid_crc,
    input wire [14:0] grid_bytes,
    input wire [4:0] grid_acks,
    output reg arm,live,
    output reg [31:0] session_id
);
    function [31:0] crc;
        input [31:0] rem;
        input [7:0] payload;
        reg [31:0] v;
        integer i;
        begin
            v=rem^{24'b0,payload};
            for(i=0;i<8;i=i+1)
                v=(v>>1)^({32{v[0]}} & 32'hedb88320);
            crc=v;
        end
    endfunction

    (* ASYNC_REG="TRUE" *) reg [2:0] levels;
    reg [9:0] rxdiv,txdiv;
    reg [3:0] nr,nt;
    reg [7:0] sample;
    reg [9:0] shift;
    wire received=nr==10 && rxdiv==0 && levels[2];
    wire send;
    wire [7:0] value;
    assign uart_tx=shift[0];
    always @(posedge clk)begin
        if(rst)begin
            levels<=7;nr<=0;nt<=0;rxdiv<=0;txdiv<=0;shift<=10'h3ff;sample<=0;
        end else begin
            levels<={levels[1:0],uart_rx};
            if(nr==0)begin
                if(!levels[2])begin nr<=1;rxdiv<=(DIV>>1)-1'b1;end
            end else if(rxdiv!=0)rxdiv<=rxdiv-1'b1;
            else begin
                rxdiv<=DIV-1'b1;
                if(nr==10 || (nr==1 && levels[2]))nr<=0;
                else begin nr<=nr+1'b1;sample<={levels[2],sample[7:1]};end
            end
            if(send)begin
                shift<={1'b1,value,1'b0};nt<=10;txdiv<=DIV-1'b1;
            end else if(nt!=0)begin
                if(txdiv!=0)txdiv<=txdiv-1'b1;
                else begin shift<={1'b1,shift[9:1]};nt<=nt-1'b1;txdiv<=DIV-1'b1;end
            end
        end
    end

    localparam [2:0] COLLECT=0,CHECK=1,EXECUTE=2,SNAPSHOT=3,REPLY=4;
    reg [2:0] state;
    reg [127:0] window;
    reg [95:0] body;
    reg [319:0] payload;
    reg [31:0] accum,batches;
    reg was_done;
    reg [5:0] index;
    reg [7:0] result;
    reg [15:0] silence;
    wire [7:0] op=window[95:88];
    wire [31:0] id=window[63:32];
    wire [127:0] incoming={window[119:0],sample};
    wire [7:0] status={SWAP,done,live,grid_ready,busy,sensor,link,available};
    wire [7:0] profile=CANDIDATE ? 8'd3 : RAW_ONLY ? 8'd1 : 8'd2;
    wire [31:0] calibration=(RAW_ONLY || CANDIDATE) ? 32'd0 : GRID_ID;
    wire bad_op=op>4;
    wire grid_query=(op==5 && id==0);
    wire wrong_mode=(RAW_ONLY && op>1) || (!RAW_ONLY && op==1) || (CANDIDATE && op!=0);
    wire duplicate=(op==1 && id==session_id) || (op==2 && live);
    wire mismatch=(op==0)!=(id==0) ||
                 (!RAW_ONLY && session_id!=0 && op!=0 && id!=session_id) ||
                 ((op==3 || op==4) && !live);
    wire blocked=!link || !sensor || !grid_ready ||
                 ((op==1 || op==3) && !available);
    wire [7:0] decision=bad_op ? 6 : wrong_mode ? 1 : mismatch ? 2 :
                         op==0 ? 0 : busy ? 4 : duplicate ? 5 :
                         (blocked && op!=4) ? 3 : 0;
    assign value=index<40 ? payload[319:312] : ~accum[31:24];
    assign send=state==REPLY && nt==0;
    always @(posedge clk)begin
        if(rst)begin
            state<=COLLECT;window<=0;index<=0;accum<=0;session_id<=0;
            arm<=0;live<=0;silence<=0;batches<=0;was_done<=0;
        end else begin
            arm<=0;was_done<=done;
            if(done && !was_done)batches<=batches+1'b1;
            if(received)silence<=0;
            else if(!(&silence))silence<=silence+1'b1;
            case(state)
                COLLECT:begin
                    if(&silence)window<=0;
                    if(received)begin
                        window<=incoming;
                        if(incoming[127:96]=="OHC4" && incoming[87:64]==24'h010000)begin
                            body<=incoming[127:32];
                            accum<=32'hffffffff;index<=0;state<=CHECK;
                        end
                    end
                end
                CHECK:begin
                    accum<=crc(accum,body[95:88]);body<=body<<8;
                    index<=index+1'b1;
                    if(index==11)state<=EXECUTE;
                end
                EXECUTE:begin
                    if(~accum!=window[31:0])state<=COLLECT;
                    else begin
                        state<=SNAPSHOT;index<=0;result<=decision;
                        if(decision==0 && op!=0)begin
                            session_id<=id;
                            if(op==1 || op==3)arm<=1;
                            if(op==2)live<=1;
                            if(op==4)live<=0;
                        end
                    end
                end
                SNAPSHOT:begin
                    index<=index+1'b1;
                    if(index==4)begin
                        state<=REPLY;index<=0;accum<=32'hffffffff;
                        if(grid_query)
                            payload<={"OHG4",8'd1,MODE,profile,5'd0,SWAP,grid_fault,grid_sealed,
                                      BUILD_ID,16'd0,EPOCH,calibration,grid_crc,17'd0,grid_bytes,
                                      27'd0,grid_acks,SRC_IP,16'd0,PORT};
                        else payload<={"OHA4",op,result,profile,status,session_id,16'd0,EPOCH,
                                  calibration,SRC_IP,PORT,4'd0,ddr_errors,
                                  4'd0,history_fault,4'd0,captured,4'd0,replayed,fault,
                                  issued,batches};
                    end
                end
                REPLY:if(send)begin
                    if(index<40)begin
                        accum<=crc(accum,value);payload<=payload<<8;
                    end else accum<=accum<<8;
                    index<=index+1'b1;
                    if(index==43)begin state<=COLLECT;window<=0;end
                end
                default:state<=COLLECT;
            endcase
        end
    end
endmodule
