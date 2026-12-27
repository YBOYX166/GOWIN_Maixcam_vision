// HD window contract, instantiated only by the warp32 profile. The existing
// loader owns CRC, address order, idle interlock and atomic copy. A profile
// with a valid CRC must also fit both source-line and raw-pair buffers.
module hd_grid_guard_v20 #(
    parameter integer IMG_W=1280, IMG_H=720, BUF_ROWS=32,
    parameter integer LOOKAHEAD_Y=12, LOOKBACK_Y=12,
    parameter [31:0] EXPECT_CRC=32'h00000000
)(
    input wire clk,rst_n,byte_valid,chunk_last,packet_bad,
    input wire [23:0] byte_address,input wire [7:0] byte_data,input wire idle,
    output wire admit,installed,fault,commit_pulse,node_valid,
    output wire [7:0] node_x,node_y,output wire [63:0] node_data
);
    localparam PROFILE_OK=(IMG_W==1280 && IMG_H==720 && BUF_ROWS==32 &&
                            LOOKAHEAD_Y>0 && LOOKAHEAD_Y<=12 && LOOKBACK_Y>=0 &&
                            LOOKAHEAD_Y+LOOKBACK_Y+3<=BUF_ROWS);
    wire inner_admit,inner_installed,inner_fault,inner_seal;
    grid_commit_v9 #(.IMG_W(IMG_W),.IMG_H(IMG_H),.EXPECT_CRC(EXPECT_CRC)) loader(
        .clk(clk),.rst_n(rst_n),.byte_valid(byte_valid),.chunk_last(chunk_last),
        .packet_bad(packet_bad),.byte_address(byte_address),.byte_data(byte_data),
        .idle(idle),.admit(inner_admit),.installed(inner_installed),.fault(inner_fault),
        .commit_pulse(inner_seal),.node_valid(node_valid),
        .node_x(node_x),.node_y(node_y),.node_data(node_data)
    );

    // Differences are signed Q4. Integer grid y is reproduced exactly by
    // bilinear interpolation. Nonnegative weights sum to 256. The rounded
    // result stays within the node extrema. Reserve y+1 even when ay==0.
    wire signed [17:0] origin=$signed({2'b00,node_y,8'h00});
    wire signed [17:0] dl=$signed({{2{node_data[31]}},node_data[31:16]})-origin;
    wire signed [17:0] dr=$signed({{2{node_data[63]}},node_data[63:48]})-origin;
    localparam signed [17:0] LOWER=-LOOKBACK_Y*16, UPPER=LOOKAHEAD_Y*16;
    wire invalid=(dl<LOWER || dr<LOWER || dl>=UPPER || dr>=UPPER);
    wire first=node_x==0 && node_y==0;
    reg seen_last,outside,checked;
    // Nothing can read a partially copied or rejected bank. A complete
    // new load may replace a failed one without resetting the cameras.
    always @(posedge clk)begin
        if(!rst_n)begin outside<=0;checked<=0;seen_last<=0;end
        else if(node_valid)begin
            outside<=invalid || (outside && !first);
            seen_last<=node_x==80 && node_y==45;
            checked<=0;
        end else if(inner_seal)begin
            checked<=seen_last && !outside && !inner_fault;
            seen_last<=0;
        end
    end
    assign fault=inner_fault || outside || !PROFILE_OK;
    assign commit_pulse=inner_seal && seen_last && !fault;
    assign installed=inner_installed && checked && !fault;
    assign admit=installed && inner_admit;
endmodule
