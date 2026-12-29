// Passive PCLK observer. It NEVER drives push, luma, the FIFO or the parser.
// The tagged parser writes this word into the same slot as its descriptor.
// A long row records the first excess byte, even if HREF stays high.
module dvp_row_diag_v20 #(
    parameter W=640,H=480
)(
    input wire pclk,reset,frame,seen,vsync,href,h1,half,poison,full,
    input wire [10:0] x,y,
    output wire [31:0] detail
);
    wire closing=seen && h1 && !href && !vsync;
    wire byte_in=seen && !vsync && href;
    wire [11:0] bytes={x,half}+{11'b0,byte_in};
    wire end_fault=seen && frame;
    wire [7:0] reason={
        seen && full && (href || closing || frame),
        byte_in && x>=W,
        closing && x<W,
        (closing && half) || (byte_in && x==W && !half) || (end_fault && half),
        byte_in && y>=H,
        end_fault && y!=H,
        seen && vsync && href,
        end_fault && h1
    };
    wire [31:0] sample={reason,h1,href,y[9:0],bytes};
    reg [31:0] first;
    reg have;
    always @(posedge pclk or posedge reset) begin
        if(reset) begin have<=0;first<=0;end
        else if(frame) begin
            // The simultaneous old terminal uses the old snapshot. Overlap
            // also poisons the new frame, whose first coordinate is (0,0).
            have<=href;
            first<={8'h02,1'b0,href,10'd0,12'd0};
        end else if(!have && |reason) begin
            have<=1;
            first<=sample;
        end
    end
    // poison is the legacy sticky bit. If a new poison source is added
    // without a matching reason, expose its zero reason rather than guessing.
    assign detail=(have && poison) ? first : sample;
endmodule
