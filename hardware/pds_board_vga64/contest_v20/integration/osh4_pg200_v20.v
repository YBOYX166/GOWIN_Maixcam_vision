// Standalone Pango PG2L200H-6 FBB676 acquisition target.
// All camera/network destinations and memory writes are opt-in. Keep this
// build isolated from the active VGA/HDMI target and any other DDR master.
module osh4_pg200_v20 #(
    parameter integer MODE=0,
    parameter [31:0] BUILD_ID=0, parameter CANDIDATE=1'b0,
    parameter ENABLE=1'b0, RAW_ONLY=1'b1, ENABLE_HISTORY=1'b0, SWAP=1'b0,
    parameter [47:0] SRC_MAC=0, DST_MAC=0,
    parameter [31:0] SRC_IP=0, DST_IP=0,
    parameter [15:0] PORT=16'd52010, EPOCH=16'd1,
    parameter [31:0] GRID_ID=0, GRID_CRC=0,
    parameter integer FX_INT=0, FY_INT=0, CX_INT=0, CY_INT=0, FB_MM_Q6=0,
    parameter RECOVER_SHORT=1'b0
)(
    input wire clk,rstn,ref_clk_p,ref_clk_n,
    input wire uart_rx,output wire uart_tx,
    output wire [7:0] led,
    input wire cam1_pclk,cam1_vsync,cam1_href,cam2_pclk,cam2_vsync,cam2_href,
    input wire [7:0] cam1_data,cam2_data,
    output wire cam1_reset,cam2_reset,
    inout wire [2:1] i2c_scl,i2c_sda,
    output wire rstn_out,mdc,txc,txctl,output wire [3:0] txd,inout wire mdio,
    output wire mem_cs_n,mem_rst_n,mem_ck,mem_ck_n,mem_cke,
    output wire mem_ras_n,mem_cas_n,mem_we_n,mem_odt,
    output wire [14:0] mem_a,output wire [2:0] mem_ba,
    inout wire [3:0] mem_dqs,mem_dqs_n,
    inout wire [31:0] mem_dq,output wire [3:0] mem_dm
);
    wire core,tx,lock,dclk,rst27,rst,trst,drst;
    wire blocked=!rstn || !lock || !ENABLE;
    osh4_clocks_v20 clocks(.clk(clk),.core(core),.tx(tx),.locked(lock));
    osh4_reset_v20 boots(.clk(clk),.arst(blocked),.rst(rst27));
    osh4_reset_v20 stream_reset(.clk(core),.arst(blocked),.rst(rst));
    osh4_reset_v20 eth_reset(.clk(tx),.arst(blocked),.rst(trst));
    osh4_reset_v20 ddr_reset(.clk(dclk),.arst(blocked),.rst(drst));
    // Shared MS7210 / RTL8211F reset. HDMI pixels are not driven.
    reg [22:0] por;
    always @(posedge clk)begin
        if(rst27)por<=0;
        else if(!por[22])por<=por+1'b1;
    end
    assign rstn_out=por>=23'd1350000;
    wire link,found;
    phy_v8 phy(.clk(clk),.rst(rst27 || !por[22]),.mdc(mdc),.mdio(mdio),.link(link),.found(found));
    wire tx_en;
    wire [7:0] octet;
    osh4_rgmii_v20 lanes(.tx(tx),.trst(trst),.en(tx_en),.octet(octet),
                         .txc(txc),.txctl(txctl),.txd(txd));

    wire init_ok,phase_ok;
    // Optional metric-mode lock retention. RAW and ROM inspection stay strict.
    hd_sensor_v20 #(.MODE(MODE),
        .RECOVER_SHORT(RECOVER_SHORT && !RAW_ONLY && !CANDIDATE)) sensors(
        .clk(clk),.rst(rst27),.pclk_a(cam1_pclk),.pclk_b(cam2_pclk),
        .vs_a(cam1_vsync),.vs_b(cam2_vsync),.href_a(cam1_href),.href_b(cam2_href),
        .cam1_reset(cam1_reset),.cam2_reset(cam2_reset),
        .i2c_scl(i2c_scl),.i2c_sda(i2c_sda),
        .init_ok(init_ok),.phase_ok(phase_ok),.status());

    wire ref_clk,ddr_init_done;
    GTP_INBUFDS ref_buffer(.I(ref_clk_p),.IB(ref_clk_n),.O(ref_clk));
    // Keep this instance at the root; the DDR3 IP FDC refers to it by name.
    wire [27:0] axi_awaddr,axi_araddr;
    wire [3:0] axi_awlen,axi_awuser_id,axi_arlen,axi_aruser_id;
    wire axi_awvalid,axi_arvalid;
    wire [255:0] axi_wdata;
    wire [31:0] axi_wstrb;
    wire axi_awready,axi_wready,axi_arready,axi_rvalid;
    wire [3:0] axi_wusero_id,axi_rid;
    wire axi_wusero_last,axi_rlast;
    wire [255:0] axi_rdata;
    ddr3_test u_ddr3_ip(
        .ref_clk(ref_clk),.resetn(!rst27),.core_clk(dclk),.ddr_init_done(ddr_init_done),
        .pll_lock(),.phy_pll_lock(),.gpll_lock(),.rst_gpll_lock(),.ddrphy_cpd_lock(),
        .axi_awuser_ap(1'b0),.axi_aruser_ap(1'b0),
        .axi_awaddr(axi_awaddr),.axi_araddr(axi_araddr),
        .axi_awlen(axi_awlen),.axi_arlen(axi_arlen),
        .axi_awuser_id(axi_awuser_id),.axi_aruser_id(axi_aruser_id),
        .axi_awvalid(axi_awvalid),.axi_arvalid(axi_arvalid),
        .axi_awready(axi_awready),.axi_arready(axi_arready),
        .axi_wdata(axi_wdata),.axi_wstrb(axi_wstrb),.axi_wready(axi_wready),
        .axi_wusero_id(axi_wusero_id),.axi_wusero_last(axi_wusero_last),
        .axi_rdata(axi_rdata),.axi_rvalid(axi_rvalid),.axi_rid(axi_rid),.axi_rlast(axi_rlast),
        .mem_ck(mem_ck),.mem_ck_n(mem_ck_n),.mem_cke(mem_cke),.mem_rst_n(mem_rst_n),
        .mem_cs_n(mem_cs_n),.mem_ras_n(mem_ras_n),.mem_cas_n(mem_cas_n),
        .mem_we_n(mem_we_n),.mem_odt(mem_odt),.mem_a(mem_a),.mem_ba(mem_ba),
        .mem_dq(mem_dq),.mem_dqs(mem_dqs),.mem_dqs_n(mem_dqs_n),.mem_dm(mem_dm),
        .apb_clk(clk),.apb_rst_n(!rst27),.apb_sel(1'b0),.apb_enable(1'b0),
        .apb_addr(8'd0),.apb_write(1'b0),.apb_ready(),.apb_wdata(16'd0),.apb_rdata(),
        .dbg_gate_start(1'b0),.dbg_cpd_start(1'b0),.dbg_ddrphy_rst_n(1'b1),
        .dbg_gpll_scan_rst(1'b0),.samp_position_dyn_adj(1'b0),
        .init_samp_position_even(32'd0),.init_samp_position_odd(32'd0),
        .wrcal_position_dyn_adj(1'b0),.init_wrcal_position(32'd0),
        .force_read_clk_ctrl(1'b0),.init_slip_step(16'd0),.init_read_clk_ctrl(12'd0),
        .debug_cpd_offset_adj(1'b0),.debug_cpd_offset_dir(1'b0),.debug_cpd_offset(10'd0),
        .ck_dly_en(1'b0),.init_ck_dly_step(8'd0));

    wire lut_v,lut_sop,lut_eop,lut_ack,installed,grid_error,grid_ready,grid_fail;
    wire [7:0] lut_byte;
    wire [31:0] grid_crc;
    wire [14:0] grid_bytes;
    wire [4:0] grid_acks;
    generate if(RAW_ONLY)begin:bypass
        assign lut_v=0;
        assign lut_sop=0;
        assign lut_eop=0;
        assign lut_byte=0;
        assign grid_ready=1;
        assign grid_fail=0;
        assign grid_crc=0;
        assign grid_bytes=0;
        assign grid_acks=0;
    end else begin:calibration
        wire [14:0] address;
        wire [7:0] data;
        // Generated from the agreed calibration during private staging.
        osh4_grid_rom_v20 rom(.clk(core),.address(address),.data(data));
        osh4_grid_boot_v20 #(.EXPECT_CRC(GRID_CRC)) loader(
            .clk(core),.rst(rst),.ack(lut_ack),.installed(installed),.grid_error(grid_error),
            .address(address),.data(data),.valid(lut_v),.sop(lut_sop),.eop(lut_eop),
            .payload(lut_byte),.ready(grid_ready),.failed(grid_fail),
            .measured_crc(grid_crc),.node_bytes(grid_bytes),.acked_chunks(grid_acks));
    end endgenerate
    wire available,busy,done,streaming;
    wire [7:0] fault;
    wire [11:0] ddr_errors;
    wire [3:0] history_fault;
    osh4_pipeline_v20 #(
        .ENABLE(ENABLE),.RAW_ONLY(RAW_ONLY),.ENABLE_HISTORY(ENABLE_HISTORY),.SWAP(SWAP),
        .MODE(MODE[7:0]),.BUILD_ID(BUILD_ID),.CANDIDATE(CANDIDATE),
        .SRC_MAC(SRC_MAC),.DST_MAC(DST_MAC),.SRC_IP(SRC_IP),.DST_IP(DST_IP),.PORT(PORT),
        .GRID_ID(GRID_ID),.GRID_CRC(GRID_CRC),.EPOCH(EPOCH),
        .FX_INT(FX_INT),.FY_INT(FY_INT),.CX_INT(CX_INT),.CY_INT(CY_INT),.FB_MM_Q6(FB_MM_Q6)
    ) pipeline(
        .clk(core),.rst(rst),.tx(tx),.trst(trst),.dclk(dclk),.drst(drst),
        .ddr_init_done(ddr_init_done),.link(link),.sensor_ok(phase_ok && grid_ready),
        .uart_rx(uart_rx),.uart_tx(uart_tx),
        .pclk_a(cam1_pclk),.vs_a(cam1_vsync),.href_a(cam1_href),.a(cam1_data),
        .pclk_b(cam2_pclk),.vs_b(cam2_vsync),.href_b(cam2_href),.b(cam2_data),
        .lut_v(lut_v),.lut_sop(lut_sop),.lut_eop(lut_eop),.lut_byte(lut_byte),
        .grid_sealed(!RAW_ONLY && grid_ready),.grid_fault(grid_fail),.grid_crc(grid_crc),
        .grid_bytes(grid_bytes),.grid_acks(grid_acks),
        .lut_ack(lut_ack),.installed(installed),.grid_error(grid_error),
        .tx_en(tx_en),.octet(octet),.busy(busy),.done(done),.available(available),
        .streaming(streaming),.session(),.issued(),.broken(),.refused(),.overflow(),
        .live_commits(),.live_rejects(),.live_packets(),.hist_packets(),.live_peak(),
        .hist_peak(),.peak_writes(),.peak_blocks(),.write_blocks(),.read_blocks(),
        .captured(),.replayed(),.history_fault(history_fault),.ddr_errors(ddr_errors),.fault(fault),
        .axi_awaddr(axi_awaddr),.axi_araddr(axi_araddr),
        .axi_awlen(axi_awlen),.axi_arlen(axi_arlen),
        .axi_awuser_id(axi_awuser_id),.axi_aruser_id(axi_aruser_id),
        .axi_awvalid(axi_awvalid),.axi_arvalid(axi_arvalid),
        .axi_awready(axi_awready),.axi_arready(axi_arready),
        .axi_wdata(axi_wdata),.axi_wstrb(axi_wstrb),.axi_wready(axi_wready),
        .axi_wusero_id(axi_wusero_id),.axi_wusero_last(axi_wusero_last),
        .axi_rdata(axi_rdata),.axi_rvalid(axi_rvalid),.axi_rid(axi_rid),.axi_rlast(axi_rlast));
    // Non-controlling status only. Host receipts are checked separately.
    assign led={|fault || |ddr_errors || |history_fault || grid_fail,
                done,busy || streaming,available,phase_ok,init_ok,link,found};
endmodule
