// Dedicated history bank. Source byte addresses, native 32-bit columns.
// Sixteen consecutive 256-bit beats per command. The Pango IP has no
// WVALID or RREADY. Joint resets must release in their respective domains.
module osh4_ddr_bridge_v20 #(
    parameter ENABLE=1'b0,
    parameter [1:0] BANK=2'd1
)(
    input wire clk,rst,dclk,drst,ddr_init_done,
    input wire [27:0] s_awaddr,s_araddr,
    input wire s_awvalid,s_arvalid,
    input wire [255:0] s_wdata,
    input wire [31:0] s_wstrb,
    output wire s_awready,s_wready,s_arready,s_rvalid,
    output reg [255:0] s_rdata,
    output wire ready,
    output wire [11:0] errors,
    output reg [3:0] peak_blocks,
    output reg [31:0] write_blocks,read_blocks,
    output wire [27:0] axi_awaddr,axi_araddr,
    output wire [3:0] axi_awlen,axi_awuser_id,axi_arlen,axi_aruser_id,
    output wire axi_awvalid,axi_arvalid,
    output wire [255:0] axi_wdata,
    output wire [31:0] axi_wstrb,
    input wire axi_awready,axi_wready,axi_arready,axi_rvalid,
    input wire [3:0] axi_wusero_id,axi_rid,
    input wire axi_wusero_last,axi_rlast,
    input wire [255:0] axi_rdata
);
    localparam [3:0] WID=4'd1, RID=4'd2;
    function [3:0] gray;
        input [3:0] b;
        begin gray=b^(b>>1);end
    endfunction
    function [3:0] binary;
        input [3:0] g;
        begin binary={g[3],^g[3:2],^g[3:1],^g};end
    endfunction
    // Commit complete blocks only. An AR descriptor owns its slot
    // until all read data are in the cache. No in-flight overwrites.
    (* syn_ramstyle="block_ram" *) reg [275:0] commands[0:127];
    (* syn_ramstyle="block_ram" *) reg [255:0] cache[0:15];
    reg [3:0] wp,wgray,rp,rgray;
    (* ASYNC_REG="TRUE" *) reg [3:0] r1,r2,w1,w2;
    (* ASYNC_REG="TRUE" *) reg ok1,ok2;
    (* ASYNC_REG="TRUE" *) reg [5:0] err1,err2;
    reg [5:0] fault,d_fault;
    reg [5:0] up;
    wire running=&up && !drst && ddr_init_done && ENABLE;
    always @(posedge clk)begin
        if(rst)begin r1<=0;r2<=0;ok1<=0;ok2<=0;err1<=0;err2<=0;end
        else begin
            r1<=rgray;r2<=r1;
            ok1<=running;ok2<=ok1;
            err1<=d_fault;err2<=err1;
        end
    end
    always @(posedge dclk)begin
        if(drst)begin w1<=0;w2<=0;up<=0;end
        else begin
            w1<=wgray;w2<=w1;
            if(!ddr_init_done)up<=0;
            else if(!(&up))up<=up+1'b1;
        end
    end
    wire [3:0] fill=wp-binary(r2);
    wire full=wgray=={~r2[3:2],r2[1:0]};
    wire empty=wgray==r2;
    assign errors={err2,fault};
    wire healthy=ok2 && errors==0 && !rst && ENABLE;

    // Write two adjacent blocks in each slot tail before checking all 16.
    // Last camera beat 230399, test range 230400..230431 only.
    localparam [2:0] BOOT_AW=0, BOOT_W=1, BOOT_AR=2, BOOT_R=3, PASS=4;
    reg [2:0] test_state;
    reg [7:0] probe;
    wire [27:0] probe_addr={BANK,probe[7:5],13'd7200,probe[4:0],5'b0};
    wire [31:0] pattern={8'ha6,probe,8'h39,~probe};
    wire [255:0] test_data={pattern,~pattern,pattern^32'hc0dec0de,pattern^32'h5a5a5a5a,
                             pattern^32'h12345678,pattern^32'h9abcdef0,~pattern,pattern};
    wire boot=test_state!=PASS;
    assign ready=healthy && !boot;
    wire [27:0] wa=boot ? probe_addr : s_awaddr;
    wire [27:0] ra=boot ? probe_addr : s_araddr;
    wire [255:0] wd=boot ? test_data : s_wdata;
    wire av=boot ? test_state==BOOT_AW : s_awvalid;
    wire rv=boot ? test_state==BOOT_AR : s_arvalid;
    reg [27:0] accepted;
    reg writing,waiting,respond;
    reg [3:0] offset,read_offset;
    reg [18:0] write_tag,read_tag;
    reg valid_tag;
    reg [15:0] timeout;
    wire available=healthy && !writing && !waiting && !respond;
    wire aw_accept=available && !full && av;
    wire give=healthy && writing;
    wire ar_accept=available && !av && rv && offset==0 && empty;
    wire hit=valid_tag && ra[27:9]==read_tag;
    wire miss=ar_accept && !hit;
    wire fetch=(ar_accept && hit) || (waiting && empty);
    wire post=miss || (give && &offset);
    assign s_awready=ready && available && !full;
    assign s_wready=ready && writing;
    assign s_arready=ready && available && !av && offset==0 && empty;
    assign s_rvalid=ready && respond;
    wire illegal_w=wa[27:26]!=BANK || wa[4:0]!=0 || wa[8:5]!=offset ||
                  (offset!=0 && wa[27:9]!=write_tag) || (!boot && wa[22:5]>=230400);
    wire illegal_r=ra[27:26]!=BANK || ra[4:0]!=0 || (!boot && ra[22:5]>=230400);
    wire partial=give && !boot && !(&s_wstrb);
    always @(posedge clk)begin
        if(give || miss)
            commands[{wp[2:0],offset}]<={miss,(miss ? ra[27:9] : accepted[27:9]),wd};
        if(fetch)s_rdata<=cache[waiting ? read_offset : ra[8:5]];
    end
    always @(posedge clk)begin
        if(rst)begin
            wp<=0;wgray<=0;fault<=0;writing<=0;waiting<=0;respond<=0;
            offset<=0;valid_tag<=0;test_state<=BOOT_AW;probe<=0;
            timeout<=0;peak_blocks<=0;write_blocks<=0;read_blocks<=0;
        end else if(healthy)begin
            if(fill>peak_blocks)peak_blocks<=fill;
            if(av && rv)fault[0]<=1;
            if(aw_accept && illegal_w)fault[1]<=1;
            if(partial)fault[2]<=1;
            if(rv && (offset!=0 || illegal_r))fault[3]<=1;
            if(&timeout)fault[4]<=1;
            if(aw_accept || give || ar_accept || respond || (!av && !rv && !waiting))
                timeout<=0;
            else timeout<=timeout+1'b1;
            if(post && !partial && !(miss && illegal_r))begin
                wp<=wp+1'b1;
                wgray<=gray(wp+1'b1);
                if(miss)read_blocks<=read_blocks+1'b1;
                else write_blocks<=write_blocks+1'b1;
            end
            if(aw_accept)begin
                writing<=1;accepted<=wa;write_tag<=wa[27:9];valid_tag<=0;
            end
            if(give)begin writing<=0;offset<=offset+1'b1;end
            if(miss)begin
                waiting<=1;read_tag<=ra[27:9];read_offset<=ra[8:5];valid_tag<=0;
            end
            respond<=fetch;
            if(fetch)begin valid_tag<=1;waiting<=0;end
            case(test_state)
                BOOT_AW:if(aw_accept)test_state<=BOOT_W;
                BOOT_W:if(give)begin
                    probe<=probe+1'b1;
                    test_state<=&probe ? BOOT_AR : BOOT_AW;
                end
                BOOT_AR:if(ar_accept)test_state<=BOOT_R;
                BOOT_R:if(respond)begin
                    if(s_rdata!=test_data)fault[5]<=1;
                    probe<=probe+1'b1;
                    test_state<=&probe ? PASS : BOOT_AR;
                end
                default:test_state<=PASS;
            endcase
        end
    end
    localparam [2:0] IDLE=0, PREP=1, AW=2, WD=3, AR=4, RD=5;
    reg [2:0] state;
    reg [3:0] beat;
    reg [275:0] block_data;
    reg [27:0] addr;
    reg [15:0] wait_counter;
    wire go=running && d_fault==0;
    wire start=go && state==IDLE && w2!=rgray;
    assign axi_awaddr=addr;
    assign axi_araddr=addr;
    assign axi_awlen=15;
    assign axi_arlen=15;
    assign axi_awuser_id=WID;
    assign axi_aruser_id=RID;
    assign axi_awvalid=go && state==AW;
    assign axi_arvalid=go && state==AR;
    assign axi_wdata=block_data[255:0];
    assign axi_wstrb=32'hffffffff;
    wire aw=axi_awvalid && axi_awready;
    wire ar=axi_arvalid && axi_arready;
    // Accept a data beat even if the IP has zero command-to-data latency.
    wire take_w=go && (state==WD || aw) && axi_wready;
    wire take_r=go && (state==RD || ar) && axi_rvalid;
    wire [3:0] next_beat=beat+1'b1;
    always @(posedge dclk)begin
        if(start || (take_w && !(&beat)))
            block_data<=commands[{rp[2:0],(start ? 4'd0 : next_beat)}];
        if(take_r)cache[beat]<=axi_rdata;
    end
    always @(posedge dclk)begin
        if(drst)begin
            rp<=0;rgray<=0;d_fault<=0;state<=IDLE;beat<=0;addr<=0;wait_counter<=0;
        end else begin
            if(&up && !ddr_init_done)d_fault[0]<=1;
            if(go)begin
                if(state==IDLE || take_w || take_r || aw || ar)wait_counter<=0;
                else wait_counter<=wait_counter+1'b1;
                if(&wait_counter)d_fault[1]<=1;
                if(take_w && (axi_wusero_id!=WID || axi_wusero_last!=(&beat)))d_fault[2]<=1;
                if(take_r && (axi_rid!=RID || axi_rlast!=(&beat)))d_fault[3]<=1;
                if(axi_rvalid && !take_r)d_fault[4]<=1;
                if(state==PREP && block_data[274:273]!=BANK)d_fault[5]<=1;
                if(start)state<=PREP;
                if(state==PREP)begin
                    addr<={2'b0,block_data[274:256],7'b0};
                    state<=block_data[275] ? AR : AW;
                end
                if(aw)state<=WD;
                if(ar)state<=RD;
                if(take_w || take_r)begin
                    beat<=next_beat;
                    if(&beat)begin
                        rp<=rp+1'b1;
                        rgray<=gray(rp+1'b1);
                        state<=IDLE;
                    end
                end
            end
        end
    end
endmodule
