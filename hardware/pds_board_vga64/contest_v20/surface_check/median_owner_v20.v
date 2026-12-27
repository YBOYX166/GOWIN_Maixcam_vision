// Optional earlier monitor at stereo_vision_top.post_v, post_sof, post_eol,
// post_raw_q4 / post_med_q4 (both Q6 when FRAC=6), post_conf_u. No feedback.
// Every possible refined result is within 32 Q6 codes of the integer centre.
// A bypass also lies within that interval. Thus the triangle inequality
// certifies an unavoidable change from the RAW observation behind LRC.
module median_owner_v20 (
    input wire clk,rst_n,flush,
    input wire in_valid,in_sof,in_eol,
    input wire [15:0] in_raw_q6,in_med_q6,
    input wire [7:0] in_conf,
    output wire out_valid,out_sof,out_eol,out_assessed,
    output wire [12:0] out_minimum_shift_q6,
    output wire out_over_one_pixel
);
    wire allowed=(in_conf&8'h13)==8'h03 && in_raw_q6!=0 && in_raw_q6<6144 &&
                 in_med_q6!=0 && in_med_q6<6144;
    reg [2:0] valid,sof,eol,qualified;
    reg [12:0] raw,centre,distance,lower;
    always @(posedge clk) begin
        if (!rst_n || flush) begin
            valid<=0;sof<=0;eol<=0;qualified<=0;
        end else begin
            valid<={valid[1:0],in_valid};
            sof<={sof[1:0],in_sof};
            eol<={eol[1:0],in_eol};
            qualified<={qualified[1:0],allowed};
        end
        raw<=in_raw_q6[12:0];
        centre<=(in_med_q6[12:0]+13'd32)&13'h1fc0;
        distance<=(centre>=raw)?centre-raw:raw-centre;
        lower<=(distance>13'd32)?distance-13'd32:13'd0;
    end
    assign out_valid=valid[2];
    assign out_sof=valid[2] && sof[2];
    assign out_eol=valid[2] && eol[2];
    assign out_assessed=valid[2] && qualified[2];
    assign out_minimum_shift_q6=out_assessed ? lower:13'd0;
    assign out_over_one_pixel=out_assessed && lower>13'd64;
endmodule
