// Diagnostic-only sideband for zncc11_refine_v6. No connection to the old
// verdict, confidence, WTA, transport or pixel datapath. One R2 token/clk.
// Tap at the R2 registers BEFORE M0. For r=0..4, i=0..3, j=0..12:
//   l[(4*r+i)*8+:8] = r2_win_l[1+2*r][2+2*i];
//   r[(13*r+j)*8+:8] = r2_col_r[j][(1+2*r)*8+:8].
// The two vectors are samples of the current 11x11 L / 13x11 R support.
// Horizontal differences span 2 pixels. Candidate k=0..6 means d+(k-3).
// No measured pixels are replaced. The sideband exits alongside out_valid.
module surface_check_v20 (
    input wire clk,rst_n,flush,
    input wire in_valid,in_sof,in_eol,in_do_ref,
    input wire [15:0] in_med_q6,
    input wire [7:0] in_d,in_conf,
    input wire [159:0] l,
    input wire [519:0] r,
    output wire out_valid,out_sof,out_eol,out_assessed,
    output wire [7:0] out_d,
    output wire [15:0] out_med_q6,
    output wire [12:0] out_local,out_remote,
    output wire [3:0] out_risk
);
    // Each 8-bit gradient has quantisation uncertainty <=1 code. Each
    // absolute gradient disagreement has uncertainty <=2. A comparison
    // between two sums over N sites is intrinsically ambiguous within 4N.
    localparam [12:0] GAP15=13'd60;
    localparam [11:0] GAP6=12'd24;
    wire [16:0] rounded={1'b0,in_med_q6}+17'd32;
    wire assess=in_do_ref && (in_conf & 8'h12)==8'h02 &&
                in_med_q6>0 && in_med_q6<6144 &&
                rounded[16:6]=={3'b000,in_d} && in_d>=4 && in_d<=92;

    // R2 -> M0, M1, M2, M3, V0, LG1..3, T0, DV0..6, OUT.
    // Clock bubbles advance too. Flush invalidates all outstanding evidence.
    reg [16:0] v,sof,eol,eligible;
    reg [23:0] context_q [0:16];
    integer s;
    always @(posedge clk) begin
        if (!rst_n || flush) begin
            v<=0; sof<=0; eol<=0; eligible<=0;
        end else begin
            v<={v[15:0],in_valid};
            sof<={sof[15:0],in_sof};
            eol<={eol[15:0],in_eol};
            eligible<={eligible[15:0],assess};
        end
        context_q[0]<={in_d,in_med_q6};
        for(s=1;s<17;s=s+1) context_q[s]<=context_q[s-1];
    end
    assign out_valid=v[16];
    assign out_sof=v[16] && sof[16];
    assign out_eol=v[16] && eol[16];
    assign out_assessed=v[16] && eligible[16];
    assign {out_d,out_med_q6}=out_valid ? context_q[16] : 24'd0;

    // S1. Fifteen left and fifty-five right two-tap derivatives.
    reg signed [8:0] gl [0:14];
    reg signed [8:0] gr [0:54];
    genvar y,x,k;
    generate for (y=0;y<5;y=y+1) begin: gradients
        for (x=0;x<3;x=x+1) begin: left
            always @(posedge clk) gl[3*y+x] <=
                $signed({1'b0,l[(4*y+x+1)*8+:8]})-$signed({1'b0,l[(4*y+x)*8+:8]});
        end
        for (x=0;x<11;x=x+1) begin: right
            always @(posedge clk) gr[11*y+x] <=
                $signed({1'b0,r[(13*y+x+2)*8+:8]})-$signed({1'b0,r[(13*y+x)*8+:8]});
        end
    end endgenerate

    // S2..7. Candidate #7 is the left horizontal aperture. It uses the
    // same adder pipeline as a candidate but no right-eye difference.
    reg signed [9:0] delta [0:119];
    reg [8:0] loss [0:119];           // max 510
    reg [9:0] pair_cost [0:39];
    reg [8:0] odd_cost [0:39];
    reg [10:0] row_cost [0:39];       // max 1530
    reg [11:0] top [0:7],bottom [0:7];
    reg [10:0] middle [0:7];
    reg [12:0] cost [0:7];            // max 7650
    generate for (k=0;k<8;k=k+1) begin: scores
        for (y=0;y<5;y=y+1) begin: stripes
            for (x=0;x<3;x=x+1) begin: taps
                localparam I=15*k+3*y+x;
                wire signed [9:0] a = {gl[3*y+x][8],gl[3*y+x]};
                if (k==7) begin: amplitude
                    always @(posedge clk) delta[I]<=a;
                end else begin: error
                    localparam J=11*y+6+2*x-k;
                    wire signed [9:0] b = {gr[J][8],gr[J]};
                    always @(posedge clk) delta[I]<=a-b;
                end
                always @(posedge clk) loss[I]<=delta[I][9] ?
                   (~delta[I][8:0]+9'd1) : delta[I][8:0];
            end
            localparam T=5*k+y;
            always @(posedge clk) begin
                pair_cost[T]<={1'b0,loss[3*T]}+{1'b0,loss[3*T+1]};
                odd_cost[T]<=loss[3*T+2];
                row_cost[T]<={1'b0,pair_cost[T]}+{2'b0,odd_cost[T]};
            end
        end
        always @(posedge clk) begin
            top[k]<={1'b0,row_cost[5*k]}+{1'b0,row_cost[5*k+1]};
            bottom[k]<={1'b0,row_cost[5*k+3]}+{1'b0,row_cost[5*k+4]};
            middle[k]<=row_cost[5*k+2];
            cost[k]<={1'b0,top[k]}+{1'b0,bottom[k]}+{2'b0,middle[k]};
        end
    end endgenerate

    function [12:0] smaller;
        input [12:0] a,b;
        begin smaller=(a<b)?a:b; end
    endfunction
    // S7. A cross-row disagreement measures opposite slopes, not their cause.
    reg split7,split8,split9;
    reg [12:0] near8,mid8,far8a,far8b,mag8;
    reg [12:0] near9,far9,mag9;
    reg [29:0] result [0:7];
    integer p;
    always @(posedge clk) begin
        split7 <= ((top[2]+GAP6<top[4]) && (bottom[4]+GAP6<bottom[2])) ||
                  ((top[4]+GAP6<top[2]) && (bottom[2]+GAP6<bottom[4]));
        // S8..9. Minimum costs only. No alternate disparity estimate.
        near8<=smaller(cost[2],cost[4]); mid8<=cost[3];
        far8a<=smaller(cost[0],cost[1]); far8b<=smaller(cost[5],cost[6]);
        mag8<=cost[7]; split8<=split7;
        near9<=smaller(near8,mid8); far9<=smaller(far8a,far8b);
        mag9<=mag8; split9<=split8;
        // S10..17. Risk bits [3:0] = row disagreement, weak left
        // gradient vs residual, stronger remote, no clear local advantage.
        // [1] implies [0]. [0] alone includes unresolved ties.
        result[0]<={near9,far9,split9,
                    (mag9<=13'd15 || near9>=mag9),
                    (far9+GAP15<near9),(near9+GAP15>=far9)};
        for (p=1;p<8;p=p+1) result[p]<=result[p-1];
    end
    assign {out_local,out_remote,out_risk}=out_assessed ? result[7] : 30'd0;
endmodule
