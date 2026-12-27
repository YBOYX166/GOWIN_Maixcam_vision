// Reduced raster exercises the actual unmodified R2 register bundle.
// It does not instantiate SGM, the board shell or a new depth producer.
module tb_surface_check;
    localparam W=112,H=17,N=W*H;
    reg clk=0,rst_n=0,flush=0;
    reg in_valid=0,in_sof=0,in_eol=0;
    reg [7:0] ll,rr,conf;
    reg valid_l,valid_r;
    reg [15:0] med;
    reg [41:0] words[0:N-1];
    wire ov,os,oe,oref,otex,oborder,oinvalid;
    wire [15:0] op;
    wire [7:0] ol,orr,oc;
    always #5 clk=~clk;

    zncc11_refine_v6 #(.IMG_W(W),.IMG_H(H),.DMAX(96)) old (
        .clk(clk),.rst_n(rst_n),.flush(flush),.in_valid(in_valid),.in_sof(in_sof),
        .in_eol(in_eol),.in_left(ll),.in_right(rr),.in_left_ok(valid_l),
        .in_right_ok(valid_r),.in_med_q6(med),.in_conf(conf),.out_valid(ov),
        .out_sof(os),.out_eol(oe),.out_luma(ol),.out_right_luma(orr),.out_conf(oc),
        .out_disp_q6(op),.out_refined(oref),.out_tex_ok(otex),
        .out_curv_ok(),.out_border(oborder),.out_rect_invalid(oinvalid));

    wire [159:0] l;
    wire [519:0] r;
    genvar y,x;
    generate for(y=0;y<5;y=y+1) begin: bundle
        for(x=0;x<4;x=x+1) begin: left
            assign l[(4*y+x)*8+:8]=old.r2_win_l[1+y*2][2+x*2];
        end
        for(x=0;x<13;x=x+1) begin: right
            assign r[(13*y+x)*8+:8]=old.r2_col_r[x][(1+y*2)*8+:8];
        end
    end endgenerate

    wire v,sof,eol,assessed;
    wire [7:0] d;
    wire [15:0] q;
    wire [12:0] a,b;
    wire [3:0] risk;
    surface_check_v20 dut(
        .clk(clk),.rst_n(rst_n),.flush(flush),
        .in_valid(old.r2_v),.in_sof(old.r2_sof),.in_eol(old.r2_eol),
        .in_do_ref(old.r2_do_ref),.in_med_q6(old.r2_q),
        .in_d(old.r2_d),.in_conf(old.r2_conf),.l(l),.r(r),
        .out_valid(v),.out_sof(sof),.out_eol(eol),.out_assessed(assessed),
        .out_d(d),.out_med_q6(q),.out_local(a),.out_remote(b),.out_risk(risk));

    integer i,count=0;
    reg check=0;
    always @(negedge clk) if (rst_n && !flush) begin
        if (ov!==v) $fatal(1,"valid at %0d",count);
        if (v && (os!==sof || oe!==eol || oref!==oc[7] || otex!==oc[6]))
            $fatal(1,"controls at %0d",count);
        if (check && v) begin
            if (sof!==(count==0) || eol!==(count%W==W-1)) $fatal(1,"order");
            $display("S %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
                count,ol,orr,op,oc,d,q,assessed,a,b,risk,oborder);
            count=count+1;
        end
    end

    task send;
        input integer number;
        integer idx;
        begin
            for (idx=0;idx<number;idx=idx+1) begin
                if ((idx%7)==4 || (idx%37)==17) begin
                    @(negedge clk);
                    in_valid=0; in_sof=0; in_eol=0;
                end
                @(negedge clk);
                in_valid=1; in_sof=(idx==0); in_eol=(idx%W==W-1);
                {valid_l,valid_r,ll,rr,med,conf}=words[idx];
            end
            @(negedge clk);
            in_valid=0; in_sof=0; in_eol=0;
        end
    endtask

    initial begin
        $readmemh("stim.hex",words);
        repeat(3) @(negedge clk);
        rst_n=1;
        send(W*6+1);
        flush=1;
        repeat(2) @(negedge clk);
        flush=0;
        check=1;
        send(N);
        repeat(W*6+100) @(negedge clk);
        if(count!=N) $fatal(1,"incorrect count %0d",count);
        $display("PASS %0d",count);
        $finish;
    end
endmodule
