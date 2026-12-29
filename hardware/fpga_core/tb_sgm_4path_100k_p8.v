`timescale 1ns/1ps
// =============================================================================
// tb_sgm_4path_100k_p8.v — 双核背靠背 Bit-Exact 对比仿真
//   把同一帧 AD-Census 代价流同时喂给:
//     1) 仓库原版全展开 sgm_4path_opt     (PG2L200H 参考)
//     2) 改造版 P=8 折叠 sgm_4path_100k_p8 (PG2L100H 适配)
//   逐像素逐视差比对 S_total (8-bit * DMAX) 并导出可视化的视差图供绘图脚本渲染!
// =============================================================================
module tb_sgm_4path_100k_p8;
    localparam W    = 64;
    localparam H    = 24;
    localparam DMAX = 32;
    localparam P    = 8;
    localparam N    = W * H;

    reg clk, rst_n;
    reg in_valid, in_sof, in_eol;
    reg [7:0] in_left, in_right;

    wire cen_v, cen_sof, cen_eol;
    wire [7:0] cen_luma;
    wire [DMAX*5-1:0] cen_cost;

    wire ref_v, ref_sof, ref_eol;
    wire [7:0] ref_luma;
    wire [DMAX*8-1:0] ref_s;

    wire dut_ready, dut_v, dut_sof, dut_eol;
    wire [7:0] dut_luma;
    wire [DMAX*8-1:0] dut_s;

    // 从 ad_census7_opt 缓冲到小 FIFO 模拟背压给 P=8 折叠核
    reg [DMAX*5-1:0] cost_q [0:N-1];
    reg [7:0]        luma_q [0:N-1];
    reg              sof_q  [0:N-1];
    reg              eol_q  [0:N-1];
    integer q_wr, q_rd;

    reg [7:0] mem_l [0:N-1];
    reg [7:0] mem_r [0:N-1];

    ad_census7_opt #(.IMG_W(W), .IMG_H(H), .DMAX(DMAX)) u_cen (
        .clk(clk), .rst_n(rst_n),
        .in_valid(in_valid), .in_sof(in_sof), .in_eol(in_eol),
        .in_left(in_left), .in_right(in_right),
        .out_valid(cen_v), .out_sof(cen_sof), .out_eol(cen_eol),
        .out_left_luma(cen_luma), .out_cost_vec(cen_cost)
    );

    sgm_4path_opt #(.IMG_W(W), .IMG_H(H), .DMAX(DMAX)) u_ref (
        .clk(clk), .rst_n(rst_n),
        .in_valid(cen_v), .in_sof(cen_sof), .in_eol(cen_eol),
        .in_luma(cen_luma), .in_cost_vec(cen_cost),
        .out_valid(ref_v), .out_sof(ref_sof), .out_eol(ref_eol),
        .out_luma(ref_luma), .out_s_vec(ref_s)
    );

    reg dut_in_v, dut_in_sof, dut_in_eol;
    reg [7:0] dut_in_luma;
    reg [DMAX*5-1:0] dut_in_cost;

    sgm_4path_100k_p8 #(.IMG_W(W), .IMG_H(H), .DMAX(DMAX), .P(P)) u_dut (
        .clk(clk), .rst_n(rst_n),
        .in_ready(dut_ready),
        .in_valid(dut_in_v), .in_sof(dut_in_sof), .in_eol(dut_in_eol),
        .in_luma(dut_in_luma), .in_cost_vec(dut_in_cost),
        .out_valid(dut_v), .out_sof(dut_sof), .out_eol(dut_eol),
        .out_luma(dut_luma), .out_s_vec(dut_s)
    );

    // 简单 WTA 导出整数视差用于图形化对比
    function [7:0] wta_d;
        input [DMAX*8-1:0] s_vec;
        integer d;
        reg [7:0] best_c, best_d, cur_c;
        begin
            best_c = 8'd255;
            best_d = 8'd0;
            for (d = 0; d < DMAX; d = d + 1) begin
                cur_c = s_vec[d*8 +: 8];
                if (cur_c < best_c) begin
                    best_c = cur_c;
                    best_d = d[7:0];
                end
            end
            wta_d = best_d;
        end
    endfunction

    reg [DMAX*8-1:0] ref_store [0:N-1];
    reg [7:0] ref_disp [0:N-1];
    reg [7:0] dut_disp [0:N-1];
    integer ref_cnt, dut_cnt, errs, d_chk;

    always @(posedge clk) begin
        if (!rst_n) begin
            q_wr <= 0; ref_cnt <= 0;
        end else begin
            if (cen_v) begin
                cost_q[q_wr] <= cen_cost;
                luma_q[q_wr] <= cen_luma;
                sof_q[q_wr]  <= cen_sof;
                eol_q[q_wr]  <= cen_eol;
                q_wr <= q_wr + 1;
            end
            if (ref_v) begin
                ref_store[ref_cnt] <= ref_s;
                ref_disp[ref_cnt]  <= wta_d(ref_s);
                ref_cnt <= ref_cnt + 1;
            end
        end
    end

    always @(posedge clk) begin
        if (!rst_n) begin
            dut_in_v <= 1'b0; q_rd <= 0; dut_cnt <= 0; errs <= 0;
        end else begin
            dut_in_v <= 1'b0;
            if (dut_ready && (q_rd < q_wr) && !dut_in_v) begin
                dut_in_v    <= 1'b1;
                dut_in_sof  <= sof_q[q_rd];
                dut_in_eol  <= eol_q[q_rd];
                dut_in_luma <= luma_q[q_rd];
                dut_in_cost <= cost_q[q_rd];
                q_rd <= q_rd + 1;
            end
            if (dut_v) begin
                dut_disp[dut_cnt] <= wta_d(dut_s);
                if (dut_s !== ref_store[dut_cnt]) begin
                    if (errs < 10)
                        $display("MISMATCH px=%0d (x=%0d,y=%0d) d0 got=%0d exp=%0d",
                                 dut_cnt, dut_cnt % W, dut_cnt / W, dut_s[7:0], ref_store[dut_cnt][7:0]);
                    errs = errs + 1;
                end
                dut_cnt <= dut_cnt + 1;
            end
        end
    end

    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer i, fd;
    initial begin
        $readmemh("verification/sim_python/vectors/stereo_left.hex", mem_l);
        $readmemh("verification/sim_python/vectors/stereo_right.hex", mem_r);

        rst_n = 1'b0;
        in_valid = 1'b0; in_sof = 1'b0; in_eol = 1'b0;
        in_left = 8'd0; in_right = 8'd0;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;

        for (i = 0; i < N; i = i + 1) begin
            @(posedge clk);
            in_valid <= 1'b1;
            in_sof   <= (i == 0);
            in_eol   <= ((i % W) == (W - 1));
            in_left  <= mem_l[i];
            in_right <= mem_r[i];
        end
        @(posedge clk);
        in_valid <= 1'b0; in_sof <= 1'b0; in_eol <= 1'b0;

        // 等待 P=8 折叠核全部算完
        while (dut_cnt < N) @(posedge clk);
        repeat (10) @(posedge clk);

        fd = $fopen("/tmp/sim_p8_ref_disp.hex", "w");
        for (i = 0; i < N; i = i + 1) $fwrite(fd, "%02x\n", ref_disp[i]);
        $fclose(fd);

        fd = $fopen("/tmp/sim_p8_dut_disp.hex", "w");
        for (i = 0; i < N; i = i + 1) $fwrite(fd, "%02x\n", dut_disp[i]);
        $fclose(fd);

        if (errs == 0 && dut_cnt == N && ref_cnt == N)
            $display("PASS tb_sgm_4path_100k_p8: %0d/%0d pixels (x%0d disp lanes) 100%% BIT-EXACT 0 error!", dut_cnt, N, DMAX);
        else
            $display("FAIL tb_sgm_4path_100k_p8: ref=%0d dut=%0d errs=%0d", ref_cnt, dut_cnt, errs);
        $finish;
    end
endmodule
