// Isolated Guard42 gain-only transaction monitor. No SCCB writer.
// Feed offer from the existing paired meter's apply pulse. The only
// candidate change is a static 372-code limit. Never gate the first new
// committed pair with pending: it is required to complete the transaction.
module dim_gain_v19 #(
    parameter [9:0] CEILING=10'd248,
    parameter integer TIMEOUT=27000000
)(
    input wire clk,rst,
    input wire offer,permit,
    input wire [19:0] proposed_e,
    input wire [9:0] proposed_g,
    input wire [31:0] offer_id,
    input wire vts_request,controller_ready,ae_locked,flip_verified,cameras_ok,
    input wire [3:0] errors,
    input wire phase_locked,phase_fault,
    input wire [19:0] locked_e,
    input wire [9:0] locked_g,
    input wire pair_commit,
    input wire [31:0] pair_id,
    output wire issue,
    output wire pending,
    output reg accepted,read_back,effective,refused,ignored,
    output wire fault,
    output reg [3:0] reason,
    output reg [31:0] requests,accepts,verified,applied
);
    localparam [2:0] IDLE=0, CHECK=1, VERIFY=2, FRAME=3, STOP=4;
    localparam [31:0] LAST=TIMEOUT-1;
    localparam CONFIG_OK=(CEILING==248 || CEILING==372) && TIMEOUT>=4;
    reg [2:0] state;
    reg prior,saw_unlock;
    reg [31:0] base_id,age;
    reg [9:0] goal,previous;
    wire [31:0] delta=pair_id-base_id;
    wire newer=delta!=0 && !delta[31];
    wire incoming=offer && !prior;
    wire [10:0] up={1'b0,locked_g}+{2'd0,locked_g[9:1]};
    wire [10:0] down={1'b0,locked_g}-(({1'b0,locked_g}+11'd3)>>2);
    wire [9:0] raise_to=up>{1'b0,CEILING} ? CEILING : up[9:0];
    wire [9:0] lower_to=down<16 ? 10'd16 : down[9:0];
    // Preserve the controller's exposure-first and gain-first recovery
    // policy. This experiment owns only gain steps at the existing shutter.
    wire legal=CONFIG_OK && locked_e==20'd15680 && proposed_e==locked_e &&
               locked_g>=16 && locked_g<=CEILING && proposed_g!=locked_g &&
               (proposed_g==raise_to || proposed_g==lower_to);
    wire error_seen=(|errors) || !cameras_ok || phase_fault;
    wire ready=controller_ready && ae_locked && flip_verified;
    wire allowed=permit && !vts_request && phase_locked && !error_seen && ready;
    assign issue=!rst && state==IDLE && incoming && legal && allowed;
    assign pending=state==CHECK || state==VERIFY || state==FRAME;
    assign fault=state==STOP;
    wire same=(locked_e==20'd15680 && locked_g==goal);
    // In Guard42 the successful S_DONE transition simultaneously captures
    // the candidate and drops all three qualifiers. They must be low on
    // the very next clock. Shadow values alone are never readback proof.
    wire took=!controller_ready && !ae_locked && !flip_verified && same;

    always @(posedge clk)begin
        accepted<=0;read_back<=0;effective<=0;refused<=0;ignored<=0;
        if(rst)begin
            state<=IDLE;prior<=0;saw_unlock<=0;
            base_id<=0;age<=0;goal<=0;previous<=0;reason<=0;
            requests<=0;accepts<=0;verified<=0;applied<=0;
        end else begin
            prior<=offer;
            if(incoming && state!=IDLE)ignored<=1;
            if(pending)age<=age+1'b1;
            if(pending && (error_seen || age>=LAST))begin
                // Any error, including one followed by a controller retry,
                // quarantines the monitor until the common synchronous reset.
                state<=STOP;reason<=error_seen ? 4'd5 : 4'd6;
            end else case(state)
                IDLE:if(incoming)begin
                    requests<=requests+1'b1;
                    if(!legal || !allowed)begin
                        refused<=1;reason<=!legal ? 4'd1 : 4'd2;
                    end else begin
                        previous<=locked_g;goal<=proposed_g;base_id<=offer_id;
                        state<=CHECK;age<=0;saw_unlock<=0;reason<=0;
                    end
                end
                CHECK:begin
                    if(took)begin
                        accepts<=accepts+1'b1;accepted<=1;state<=VERIFY;
                        saw_unlock<=!phase_locked;
                    end else if(ready && locked_g==previous && locked_e==20'd15680)begin
                        // Existing 248-limited S_DONE may ignore a 372 request.
                        refused<=1;reason<=4'd3;state<=IDLE;
                    end else begin state<=STOP;reason<=4'd4;end
                end
                VERIFY:begin
                    if(!phase_locked)saw_unlock<=1;
                    if(!same)begin state<=STOP;reason<=4'd7;end
                    else if(ready)begin
                        if(!saw_unlock && phase_locked)begin state<=STOP;reason<=4'd8;end
                        else begin
                            verified<=verified+1'b1;read_back<=1;state<=FRAME;
                        end
                    end
                end
                FRAME:begin
                    // The controller may temporarily be occupied by a VTS
                    // recovery. An old frame, a lost lock or a pending VTS
                    // correction can never advance the applied counter.
                    if(!same || !ae_locked || !flip_verified)begin state<=STOP;reason<=4'd7;end
                    else if(pair_commit && newer && allowed)begin
                        applied<=applied+1'b1;effective<=1;state<=IDLE;
                    end
                end
                STOP:state<=STOP;
                default:begin state<=STOP;reason<=4'd9;end
            endcase
        end
    end
endmodule
