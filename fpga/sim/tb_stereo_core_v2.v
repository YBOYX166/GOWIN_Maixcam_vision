`timescale 1ns / 1ps

module tb_stereo_core_v2;
    localparam integer IMG_W      = 64;
    localparam integer IMG_H      = 24;
    localparam integer LINE_BEATS = 4;    // 64 px / 16 px per beat
    localparam integer MAX_DISP_H = 15;   // 0..15 half-res (0..30 full-res px)
    localparam integer TRUE_D_PX  = 8;    // x_R = x_L - 8 (half-res d = 4)

    reg clk = 1'b0;
    always #5 clk = ~clk;

    reg rst_n = 1'b0;
    reg start = 1'b0;

    wire busy, done;
    wire [7:0] invalid_pct;
    wire rd_req;
    wire [28:0] rd_addr;
    reg  [255:0] rd_data = 256'd0;
    reg          rd_valid = 1'b0;
    reg          rd_ack   = 1'b0;

    wire wr_req;
    wire [28:0] wr_addr;
    wire [255:0] wr_data;
    reg          wr_ack = 1'b0;

    localparam [28:0] BASE_L = 29'h0000_0000;
    localparam [28:0] BASE_R = 29'h0001_0000;
    localparam [28:0] BASE_D = 29'h0002_0000;

    reg [15:0] mem_l [0:IMG_H*IMG_W-1];
    reg [15:0] mem_r [0:IMG_H*IMG_W-1];
    reg [15:0] mem_d [0:IMG_H*IMG_W-1];

    stereo_core_v2 #(
        .IMG_W(IMG_W),
        .IMG_H(IMG_H),
        .LINE_BEATS(LINE_BEATS),
        .MAX_DISP_H(MAX_DISP_H)
    ) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .rect_a_base(BASE_L), .rect_b_base(BASE_R), .depth_base(BASE_D),
        .cmap_sel(2'd0),
        .busy(busy), .done(done), .invalid_pct(invalid_pct),
        .rd_req(rd_req), .rd_addr(rd_addr), .rd_data(rd_data),
        .rd_valid(rd_valid), .rd_ack(rd_ack),
        .wr_req(wr_req), .wr_addr(wr_addr), .wr_data(wr_data), .wr_ack(wr_ack)
    );

    // 简易 DDR3 应答模型
    reg [1:0] rd_lat;
    reg [28:0] rd_addr_q;
    integer i, y, x, beat, pix_off, seed;
    reg [7:0] base_tex [0:IMG_H*(IMG_W+16)-1];
    integer nz_tex, z_flat, wr_cnt;

    function [15:0] gray_to_565;
        input [7:0] g;
        begin
            gray_to_565 = {g[7:3], g[7:2], g[7:3]};
        end
    endfunction

    always @(posedge clk) begin
        rd_ack   <= 1'b0;
        rd_valid <= 1'b0;
        wr_ack   <= 1'b0;

        if (rd_req && rd_lat == 0) begin
            rd_ack    <= 1'b1;
            rd_addr_q <= rd_addr;
            rd_lat    <= 2'd2;
        end else if (rd_lat != 0) begin
            rd_lat <= rd_lat - 2'd1;
            if (rd_lat == 2'd1) begin
                rd_valid <= 1'b1;
                beat = (rd_addr_q[15:3]);
                pix_off = beat * 16;
                for (i = 0; i < 16; i = i + 1) begin
                    if (rd_addr_q >= BASE_R && rd_addr_q < BASE_D)
                        rd_data[i*16 +: 16] <= mem_r[pix_off + i];
                    else
                        rd_data[i*16 +: 16] <= mem_l[pix_off + i];
                end
            end
        end

        if (wr_req && !wr_ack) begin
            wr_ack <= 1'b1;
            beat = (wr_addr[15:3]);
            pix_off = beat * 16;
            for (i = 0; i < 16; i = i + 1)
                mem_d[pix_off + i] <= wr_data[i*16 +: 16];
            wr_cnt <= wr_cnt + 1;
        end
    end

    initial begin
        seed = 32'h12345678;
        wr_cnt = 0;
        rd_lat = 0;
        // 构造带高纹理区域 + 左侧低纹理白墙的测试双目图
        for (y = 0; y < IMG_H; y = y + 1) begin
            for (x = 0; x < IMG_W + 16; x = x + 1) begin
                if (x < 22 && y >= 4 && y < 20)
                    base_tex[y*(IMG_W+16) + x] = 8'd200; // 纯平白墙 (应输出纯黑 0)
                else
                    base_tex[y*(IMG_W+16) + x] = $random(seed) & 8'hFF;
            end
        end
        for (y = 0; y < IMG_H; y = y + 1) begin
            for (x = 0; x < IMG_W; x = x + 1) begin
                mem_l[y*IMG_W + x] = gray_to_565(base_tex[y*(IMG_W+16) + x]);
                if (x + TRUE_D_PX < IMG_W + 16)
                    mem_r[y*IMG_W + x] = gray_to_565(base_tex[y*(IMG_W+16) + x + TRUE_D_PX]);
                else
                    mem_r[y*IMG_W + x] = 16'h0000;
                mem_d[y*IMG_W + x] = 16'hDEAD;
            end
        end

        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);
        start = 1'b1;
        @(posedge clk);
        start = 1'b0;

        // 等待 done
        wait (done == 1'b1);
        @(posedge clk);

        // 统计高纹理区与纯平死区
        nz_tex = 0;
        z_flat = 0;
        for (y = 6; y < IMG_H - 4; y = y + 1) begin
            for (x = 28; x < IMG_W - 6; x = x + 1) begin
                if (mem_d[y*IMG_W + x] != 16'h0000 && mem_d[y*IMG_W + x] !== 16'hxxxx)
                    nz_tex = nz_tex + 1;
            end
            for (x = 4; x < 16; x = x + 1) begin
                if (mem_d[y*IMG_W + x] == 16'h0000)
                    z_flat = z_flat + 1;
            end
        end

        $display("[TB] DONE! wr_beats=%0d invalid_pct=%0d%% tex_nonzero=%0d flat_black=%0d sample_flat=%04x sample_tex=%04x",
                 wr_cnt, invalid_pct, nz_tex, z_flat, mem_d[10*IMG_W+10], mem_d[10*IMG_W+40]);
        if (wr_cnt == IMG_H * LINE_BEATS && nz_tex > 0)
            $display("[TB] PASS");
        else
            $display("[TB] CHECK NEEDED");
        $finish;
    end
endmodule
