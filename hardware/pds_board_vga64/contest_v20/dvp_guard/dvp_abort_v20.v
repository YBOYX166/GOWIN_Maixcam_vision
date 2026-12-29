// Independent of row ownership. The event describes signals immediately
// BEFORE the edge which cancelled the exposure. ID and fields are little
// endian in a dedicated low-priority 22-byte UART slot.
module dvp_abort_v20(
    input wire clk,rst,cancel,
    input wire [31:0] id,left,right,
    input wire [19:0] position,
    input wire [15:0] cause,core_detail,
    output reg event_valid,
    output reg [175:0] event_data,
    output reg first_valid,
    output reg [175:0] first_data,
    output reg [31:0] abort_count
);
    // Valid bits in cause gate potentially stale RAM data at an empty FIFO.
    wire [175:0] record={8'hc2,4'h1,core_detail,cause,position,
        cause[6] ? right : 32'd0,cause[5] ? left : 32'd0,id,16'h4da5};
    always @(posedge clk) begin
        if(rst) begin
            event_valid<=0;event_data<=0;first_valid<=0;first_data<=0;abort_count<=0;
        end else begin
            event_valid<=cancel;
            if(cancel) begin
                event_data<=record;
                abort_count<=abort_count+1'b1;
                if(!first_valid) begin first_valid<=1;first_data<=record;end
            end
        end
    end
endmodule

// The existing HDMI query/reply mailbox and its ready signal stay separate.
// A full passive slot never stalls the imager. Record bit 167 indicates
// that one or more previous diagnostics were lost since the last reset.
module dvp_uart_slot_v20(
    input wire clk,rst,
    input wire event_valid,
    input wire [175:0] event_data,
    input wire uart_ready,
    output wire uart_valid,
    output wire [175:0] uart_data,
    output reg overrun
);
    reg pending;
    reg [175:0] held;
    wire pop=pending && uart_ready;
    assign uart_valid=pending;
    assign uart_data={held[175:168],overrun,held[166:0]};
    always @(posedge clk) begin
        if(rst) begin pending<=0;held<=0;overrun<=0;end
        else begin
            if(pop) pending<=0;
            if(event_valid) begin
                if(!pending || pop) begin pending<=1;held<=event_data;end
                else overrun<=1;
            end
        end
    end
endmodule
