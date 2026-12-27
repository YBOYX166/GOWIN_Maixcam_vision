// 27 MHz control. 750 VTS, 720 HREF. Integer VTS steps in this mode are
// provisionally treated as one observed HREF each. A command is always
// restored, then checked against a new pair. Bad dynamics never qualify.
module hd_phase_v20 #(
    parameter integer MODE=0, STALE=5400000, COMMAND_LIMIT=9000000
)(
    input wire clk,rst,enable,pair_valid,lines_valid,
    input wire [31:0] line_a,line_b,t_a,t_b,
    input wire signed [31:0] delta,
    output reg cmd_valid,cmd_eye,output reg [15:0] cmd_value,
    input wire cmd_ready,cmd_done,cmd_failed,
    output wire locked,output reg fault,output reg [15:0] corrections,
    output wire line_ok,output reg period_ok
);
    localparam integer PCLK10 = MODE==0 ? 864 : 944;
    localparam integer HTS = MODE==2 ? 1512 : 1892;
    localparam integer VTS = 750;
    localparam integer LINE = (540*HTS+PCLK10/2)/PCLK10;
    localparam integer PERIOD = (540*HTS*VTS+PCLK10/2)/PCLK10;
    localparam integer LDEV = LINE/500+2;
    localparam integer FDEV = PERIOD/500+2;
    localparam TRACK=0, STEP=1, SEND=2, ACK=3, SETTLE=4;
    reg [2:0] state,streak;
    reg [1:0] pauses,strikes;
    reg seen,holding,restoring,check_step;
    reg [31:0] age,command_age,prev_a,prev_b;
    reg [19:0] previous_error,residual;
    reg [5:0] amount;
    wire [31:0] ta=t_a-prev_a,tb=t_b-prev_b;
    wire [31:0] magnitude=delta[31] ? -delta : delta;
    wire period=seen && ta>=PERIOD-FDEV && ta<=PERIOD+FDEV &&
                     tb>=PERIOD-FDEV && tb<=PERIOD+FDEV;
    wire stale=age>=STALE;
    wire in_command=state==SEND || state==ACK;
    assign line_ok=lines_valid && line_a>=LINE-LDEV && line_a<=LINE+LDEV &&
                   line_b>=LINE-LDEV && line_b<=LINE+LDEV &&
                   line_a<=line_b+4 && line_b<=line_a+4;
    wire in_phase=magnitude<=(holding ? (LINE*3/4) : (LINE*9/16));
    wire improved=magnitude+LINE/4<previous_error;
    assign locked=holding && period_ok && line_ok && !fault && enable && !rst &&
                  !stale && !cmd_failed && state==TRACK;

    always @(posedge clk)begin
        if(rst)begin
            state<=TRACK;seen<=0;streak<=0;holding<=0;pauses<=0;
            restoring<=0;age<=0;command_age<=0;cmd_valid<=0;cmd_eye<=0;
            cmd_value<=VTS;fault<=0;corrections<=0;prev_a<=0;prev_b<=0;
            period_ok<=0;residual<=0;amount<=0;strikes<=0;
            previous_error<=0;check_step<=0;
        end else begin
            if(pair_valid)begin
                prev_a<=t_a;prev_b<=t_b;seen<=enable;age<=0;
                period_ok<=period && enable;
            end else if(!stale)age<=age+1'b1;
            if(!in_command)command_age<=0;
            else if(command_age<COMMAND_LIMIT)command_age<=command_age+1'b1;
            if(!enable || cmd_failed || fault || MODE<0 || MODE>2 ||
               (in_command && command_age>=COMMAND_LIMIT))begin
                if(cmd_failed || in_command || MODE<0 || MODE>2)fault<=1;
                state<=TRACK;holding<=0;streak<=0;restoring<=0;
                check_step<=0;strikes<=0;seen<=0;period_ok<=0;cmd_valid<=0;
            end else case(state)
                TRACK:begin
                    if(stale || !line_ok)begin holding<=0;streak<=0;end
                    if(pair_valid)begin
                        if(!line_ok || !period || magnitude>PERIOD/2+LINE)begin
                            streak<=0;holding<=0;
                        end else if(in_phase)begin
                            check_step<=0;strikes<=0;
                            if(streak<4)streak<=streak+1'b1;
                            if(streak>=3)holding<=1;
                        end else begin
                            holding<=0;streak<=0;restoring<=0;
                            // Positive delta means A arrived later. Delay B.
                            cmd_eye<=!delta[31];
                            previous_error<=magnitude[19:0];check_step<=1;
                            residual<=magnitude[19:0]+LINE/2;amount<=0;
                            if(check_step && !improved && strikes==2)fault<=1;
                            else begin
                                if(check_step && !improved)strikes<=strikes+1'b1;
                                else strikes<=0;
                                state<=STEP;
                            end
                        end
                    end
                end
                STEP:begin
                    if(!line_ok || pair_valid || stale)state<=TRACK;
                    else if(amount<32 && residual>=LINE)begin
                        residual<=residual-LINE;amount<=amount+1'b1;
                    end else begin
                        cmd_value<=VTS+(amount==0 ? 1 : amount);
                        cmd_valid<=1;state<=SEND;
                    end
                end
                SEND:if(cmd_ready)begin cmd_valid<=0;state<=ACK;end
                ACK:if(cmd_done)begin
                    if(!restoring)begin
                        restoring<=1;cmd_value<=VTS;cmd_valid<=1;state<=SEND;
                    end else begin
                        corrections<=corrections+1'b1;restoring<=0;
                        pauses<=2;state<=SETTLE;
                    end
                end
                SETTLE:if(pair_valid)begin
                    pauses<=pauses-1'b1;if(pauses==1)state<=TRACK;
                end
                default:begin fault<=1;holding<=0;cmd_valid<=0;state<=TRACK;end
            endcase
        end
    end
endmodule
