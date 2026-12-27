// Only candidate grid bytes and a deterministic ramp. No camera fixtures.
module tb_warp32_receipt;
    localparam W=1280, H=720, N=W*H;
    reg clk=0, rst_n=0, rx=0, sop=0, eop=0, raw=0;
    reg [7:0] data=0;
    integer seq=0;
    wire wr,last,bad,commit,admit,installed,fault,node;
    wire [23:0] address;
    wire [7:0] gx,gy,byte_out;
    wire [63:0] pair;
    always #1 clk=~clk;
    udp_packet_framer #(.STRICT_LUT_V9(1),.LUT_EPOCH_V9(8'd1)) framer(
        .clk(clk),.rst_n(rst_n),.tx_start(1'b0),.tx_msg_type(8'd0),.tx_frame_id(8'd0),
        .tx_row_id(16'd0),.tx_payload_len(16'd0),.tx_pay_byte(8'd0),
        .udp_rx_valid(rx),.udp_rx_sop(sop),.udp_rx_eop(eop),.udp_rx_byte(data),
        .rx_pkt_err(bad),.lut_wr_en(wr),.lut_wr_addr(address),
        .lut_wr_data(byte_out),.lut_ack_req(last)
    );
    hd_grid_guard_v20 #(.EXPECT_CRC(`CAL_CRC)) guard(
        .clk(clk),.rst_n(rst_n),.byte_valid(wr),.chunk_last(last),.packet_bad(bad),
        .byte_address(address),.byte_data(byte_out),.idle(1'b1),.admit(admit),
        .installed(installed),.fault(fault),.commit_pulse(commit),.node_valid(node),
        .node_x(gx),.node_y(gy),.node_data(pair)
    );
    wire q,qs,qe,win;
    wire first=seq==0, final_col=seq%W==W-1;
    wire [7:0] ramp=(seq%W)*37+(seq/W)*17+((seq%W)^(seq/W))*5+31;
    remap_scheduler_v6 #(.IMG_W(W),.IMG_H(H),.BUF_ROWS(32),
        .LOOKAHEAD_Y(12),.LOOKBACK_Y(12)) scheduler(
        .clk(clk),.rst_n(rst_n),.flush(1'b0),.wr_valid(raw),.wr_sof(raw && first),
        .wr_eol(raw && final_col),.cfg_lookahead_y(12'd0),.qry_ready(1'b1),
        .qry_valid(q),.qry_sof(qs),.qry_eol(qe),.wr_window_ok(win)
    );
    wire [1:0] gv,gs,ge,pv,ps,pe,valid;
    wire [15:0] x[0:1],y[0:1];
    wire [7:0] luma[0:1];
    wire [31:0] misses[0:1],collisions[0:1],poisons[0:1];
    genvar eye;
    for(eye=0;eye<2;eye=eye+1)begin: eyes
        grid_lut_interp #(.IMG_W(W),.IMG_H(H)) lut(
            .clk(clk),.rst_n(rst_n),.lut_wr_en(node),.lut_wr_gx(gx),.lut_wr_gy(gy),
            .lut_wr_sx_q4(pair[32*eye+:16]),.lut_wr_sy_q4(pair[32*eye+16+:16]),
            .in_valid(q),.in_sof(qs),.in_eol(qe),.out_valid(gv[eye]),
            .out_sof(gs[eye]),.out_eol(ge[eye]),.out_px_q4(x[eye]),.out_py_q4(y[eye])
        );
        remap_bilinear #(.IMG_W(W),.IMG_H(H),.BUF_ROWS(32)) render(
            .clk(clk),.rst_n(rst_n),.in_valid(raw),.in_sof(raw && first),
            .in_eol(raw && final_col),.in_data(eye==0 ? ramp : ~ramp),
            .qry_valid(gv[eye]),.qry_sof(gs[eye]),.qry_eol(ge[eye]),
            .qry_px_q4(x[eye]),.qry_py_q4(y[eye]),.out_valid(pv[eye]),
            .out_sof(ps[eye]),.out_eol(pe[eye]),.out_data(luma[eye]),
            .out_rect_valid(valid[eye]),.out_miss_cnt(misses[eye]),
            .out_poison_cnt(poisons[eye]),.out_coll_cnt(collisions[eye])
        );
    end
    integer count=0, seals=0, chunks=0, coords=0, pixels=0, fxy, fimg, fbytes;
    reg [63:0] reference;
    reg [23:0] display;
    always @(posedge clk) if(rst_n)begin
        if(bad || fault || (node && admit) || (raw && !win))$fatal(1,"loader/window fault");
        if(node)count=count+1;
        if(commit)seals=seals+1;
        if(last)chunks=chunks+1;
        if(gv[0]!==gv[1] || pv[0]!==pv[1])$fatal(1,"eye skew");
        if(gv[0])begin
            if(gs!=={2{coords==0}} || ge!=={2{coords%W==W-1}}) $fatal(1,"grid framing");
            if($fread(reference,fxy)!=8 || {x[0],y[0],x[1],y[1]}!==reference)
                $fatal(1,"coordinates %d",coords);
            coords=coords+1;
        end
        if(pv[0])begin
            if(ps!=={2{pixels==0}} || pe!=={2{pixels%W==W-1}}) $fatal(1,"pixel framing");
            if($fread(display,fimg)!=3 || {6'b0,valid,luma[0],luma[1]}!==display)
                $fatal(1,"pixel %d expected=%h got=%h",pixels,display,{valid,luma[0],luma[1]});
            pixels=pixels+1;
        end
    end
    integer i,j,n,k,waited;
    initial begin
        fbytes=$fopen("packets.bin","rb");
        fxy=$fopen("xy.bin","rb");
        fimg=$fopen("luma.bin","rb");
        if(!fbytes || !fxy || !fimg)$fatal(1,"missing vectors");
        repeat(6)@(negedge clk);rst_n=1;
        for(i=0;i<30;i=i+1)begin
            n=(i==29 ? 112 : 1024)+10;
            for(j=0;j<n;j=j+1)begin
                rx=1;sop=j==0;eop=(j==n-1);
                if($fread(data,fbytes)!=1)$fatal(1,"short input");
                @(negedge clk);
            end
            rx=0;sop=0;eop=0;waited=0;
            while(chunks<=i && waited<1200) begin @(negedge clk);waited=waited+1;end
            if(chunks!=i+1)$fatal(1,"missing chunk acknowledgment");
            repeat(4)@(negedge clk);
        end
        repeat(3900)@(negedge clk);
        if(installed!==1'b1 || !admit || seals!=1 || count!=3726)$fatal(1,"uninstalled");
        for(k=0;k<N;k=k+1)begin
            if(k%1031==760)begin raw=0;repeat(3)@(negedge clk);end
            raw=1;seq=k;@(negedge clk);
        end
        raw=0;repeat(20000)@(negedge clk);
        if(pixels!=N || coords!=N)$fatal(1,"length");
        for(i=0;i<2;i=i+1)if(misses[i]!==0 || collisions[i]!==0 || poisons[i]!==0)
            $fatal(1,"coverage");
        $display("PASS chunks=30 commits=1 nodes=3726 coordinates=3686400 samples=1843200 masks=1843200 miss=0 collision=0 poison=0");
        $finish;
    end
endmodule
