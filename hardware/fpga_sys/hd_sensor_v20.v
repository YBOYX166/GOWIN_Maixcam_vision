// RGB565 bring-up option. Explicitly generated sensor ROM and checked
// sequencer come from verification/v20_verify/core/sensor.py.
// External J4/J5 XCLK is the board oscillator, NOT a PG200 output.
module hd_sensor_v20 #(
    parameter integer MODE=0, POR_TICKS=524288,
    parameter RECOVER_SHORT=1'b0
)(
    input wire clk,rst,pclk_a,pclk_b,vs_a,vs_b,href_a,href_b,
    inout wire [2:1] i2c_scl,i2c_sda,
    output wire cam1_reset,cam2_reset,init_ok,phase_ok,
    output wire [31:0] status
);
    reg [19:0] power_count;
    wire powered=power_count>=POR_TICKS;
    always @(posedge clk)begin
        if(rst)power_count<=0;
        else if(!powered)power_count<=power_count+1'b1;
    end
    wire init_fault,servo_fault,failed,done,locked;
    wire ca,cb,exposure,finished,flipped;
    wire unused_scl,unused_sda;
    wire req,eye,ready;
    wire [15:0] command,first_addr,adjustments;
    wire [3:0] errs;
    localparam VALID_MODE=(MODE>=0 && MODE<=2);
    assign cam1_reset=powered && VALID_MODE && !init_fault && !servo_fault && !failed;
    assign cam2_reset=cam1_reset;
    assign init_ok=cam1_reset && ca && cb && finished && flipped && exposure && !errs;
    hd_init_v20 #(.MODE(MODE),.FRAME_SYNC(1),.CLK_FREQ(27000000),
                  .POR_CYCLES(675000),.RST_CYCLES(270000),.AE_CYCLES(27000000)) init(
        .clk(clk),.rst(rst || !powered || !VALID_MODE),
        .i2c_scl({i2c_scl,unused_scl}),.i2c_sda({i2c_sda,unused_sda}),
        .vsync1(vs_a),.vsync2(vs_b),.cam1_ok(ca),.cam2_ok(cb),.ae_locked(exposure),
        .init_done(finished),.flip_verified(flipped),.startup_fault(init_fault),
        .vts_valid(req),.vts_eye(eye),.vts_value(command),
        .vts_ready(ready),.vts_done(done),.vts_failed(failed),
        .first_bad_addr(first_addr),.err_flags(errs)
    );

    // Optional 720p fast mode only. The low bit always means a strictly
    // complete exposure. The extra bit never authorizes a pixel or terminal.
    localparam integer REPORT_SHORT=(RECOVER_SHORT && MODE==2) ? 1 : 0;
    wire ta,tb;
    wire [REPORT_SHORT:0] good_a,good_b;
    hd_sensor_format_v20 #(.REPORT_SHORT(REPORT_SHORT)) monitor_a(
        pclk_a,!cam1_reset,vs_a,href_a,ta,good_a);
    hd_sensor_format_v20 #(.REPORT_SHORT(REPORT_SHORT)) monitor_b(
        pclk_b,!cam2_reset,vs_b,href_b,tb,good_b);
    (* ASYNC_REG="TRUE" *) reg [1:0] a1,a2;
    always @(posedge clk)begin
        if(rst || !cam1_reset)begin a1<=0;a2<=0;end
        else begin a1<={good_a[0],good_b[0]};a2<=a1;end
    end

    wire [63:0] stamp_a,stamp_b;
    wire pair,valid_lines,line_ok,period_ok;
    wire [31:0] line_a,line_b;
    wire signed [31:0] dt;
    // A constant 450k window can pair across the wrong exposure on the
    // fast profile, leaving a skew above half a period that never recovers.
    localparam integer RATE10=MODE==0 ? 864 : 944;
    localparam integer HT=MODE==2 ? 1512 : 1892;
    localparam integer LH=(540*HT+RATE10/2)/RATE10;
    localparam integer HALF=(540*HT*750+RATE10/2)/RATE10/2;
    pair_timestamp_v6 #(.MEASURE_HREF(1),.LINE_CYCLES(LH),.MAX_SKEW_CYC(HALF+LH)) stamps(
        .clk(clk),.rst_n(!rst && cam1_reset),.cam1_vs_tog_async(ta),.cam2_vs_tog_async(tb),
        .href_left_async(href_a),.href_right_async(href_b),
        .pair_valid(pair),.pair_t_left(stamp_a),.pair_t_right(stamp_b),
        .pair_dt_cyc(dt),.line_left(line_a),.line_right(line_b),.line_valid(valid_lines)
    );
    wire format_ok;
    generate if(REPORT_SHORT!=0)begin:short_recovery
        // Keep the original lock only after four *additional* strictly
        // clean pairs in lock. A short line still poisons hd_dvp_rows.
        // The guard can bridge one previous-frame report, never a second
        // one until requalified. It cannot establish a lock on startup.
        (* ASYNC_REG="TRUE" *) reg [1:0] q1,q2;
        reg [2:0] clean;
        reg bridged;
        wire eligible=(&q2) && (^a2);
        assign format_ok=(&a2) || (eligible && (clean==4 || bridged));
        always @(posedge clk)begin
            if(rst || !cam1_reset)begin q1<=0;q2<=0;end
            else begin q1<={good_a[1],good_b[1]};q2<=q1;end
            if(rst || !init_ok || !locked)begin clean<=0;bridged<=0;end
            else if(pair)begin
                bridged<=eligible && clean==4;
                if(!(&a2))clean<=0;
                else if(clean<4)clean<=clean+1'b1;
            end
        end
    end else begin:strict_format
        assign format_ok=&a2;
    end endgenerate
    hd_phase_v20 #(.MODE(MODE)) control(
        .clk(clk),.rst(rst || !powered),.enable(init_ok),.pair_valid(pair),
        .lines_valid(valid_lines && format_ok),.line_a(line_a),.line_b(line_b),
        .t_a(stamp_a[31:0]),.t_b(stamp_b[31:0]),.delta(dt),
        .cmd_valid(req),.cmd_eye(eye),.cmd_value(command),
        .cmd_ready(ready),.cmd_done(done),.cmd_failed(failed),
        .locked(locked),.fault(servo_fault),.corrections(adjustments),
        .line_ok(line_ok),.period_ok(period_ok)
    );
    assign phase_ok=init_ok && locked;
    assign status={first_addr,adjustments[3:0],MODE[1:0],period_ok,line_ok,
                   servo_fault,init_fault,finished,exposure,errs};
endmodule

// Check the actual byte packing independently from the nominal PLL math.
// Bit 0 preserves the strict format verdict. If requested, bit 1 also
// accepts exactly one row short by one or two bytes, for lock retention
// only. Both verdicts are registered and held until the next VSYNC.
module hd_sensor_format_v20 #(parameter integer REPORT_SHORT=0)(
    input wire pclk,arst,vs,href,output reg toggle,output reg [REPORT_SHORT:0] good
);
    (* ASYNC_REG="TRUE" *) reg [2:0] release_pipe;
    always @(posedge pclk or posedge arst)
        if(arst)release_pipe<=3'b111;
        else release_pipe<={release_pipe[1:0],1'b0};
    reg [11:0] count;
    reg [9:0] rows;
    reg prev_vs,prev_h,seen,bad,one_short;
    wire short_row=REPORT_SHORT!=0 && (count==12'd2558 || count==12'd2559);
    wire complete=seen && !bad && !prev_h && !href && rows==720 && count==0;
    wire [1:0] verdict={complete,complete && !one_short};
    always @(posedge pclk)begin
        if(release_pipe[2])begin
            toggle<=0;count<=0;rows<=0;seen<=0;bad<=0;
            good<=0;prev_vs<=0;prev_h<=0;one_short<=0;
        end else begin
            prev_vs<=vs;prev_h<=href;
            if(vs && !prev_vs)begin
                toggle<=~toggle;
                good<=verdict[REPORT_SHORT:0];
                count<=0;rows<=0;seen<=1;bad<=href;one_short<=0;
            end else if(seen && href)begin
                if(count>=2560 || rows>=720 || vs)bad<=1;
                else count<=count+1'b1;
            end else if(seen && prev_h)begin
                if((count!=2560 && !short_row) || rows>=720 || (short_row && one_short))bad<=1;
                else begin
                    rows<=rows+1'b1;
                    if(short_row)one_short<=1;
                end
                count<=0;
            end
        end
    end
endmodule
