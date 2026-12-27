// Delayed DDR, stalls at header/body/FCS boundaries, and a wrapping exposure id.
module tb_ohx1;
    localparam N=24*1280;
    reg clk=0;
    always #5 clk=!clk;
    reg rst=1, s_valid=0, s_sof=0, s_eol=0, s_abort=0, s_commit=0;
    wire s_ready, s_complete;
    reg [55:0] s_pixel=0;
    reg [31:0] s_seq=2, s_session=32'h12345678, s_calib=32'h08090a0b,
               s_epoch=20, s_ticks=647333, s_dt=-19,
               s_grid_crc=32'h750a0c44, s_burst=581, s_first_seq=32'hfffffffd;
    reg [2:0] s_slot=5;
    reg [15:0] s_line_l=864, s_line_r=863;
    reg [63:0] s_timestamp=64'habcdef1256fedc00;
    reg s_swap=1;
    wire tx_valid, tx_sop, tx_eop, done, fault;
    wire [7:0] tx_byte;
    reg tx_ready=0;
    ohx1_history_v20 #(.GROUPS(2)) dut(.*);
    reg [55:0] samples[0:N-1];
    integer n=0, j=0, packets=0, cycles=0, fd, delay=0, stalls=0;
    reg stall=0, held=0;
    reg [9:0] stable;
    reg [31:0] randq=51306921;
    reg test=0;
    task reset;
        begin
            @(negedge clk);
            rst=1; s_abort=0; s_valid=0; s_commit=0; s_sof=0; s_eol=0; s_pixel=0;
            repeat(2) @(negedge clk);
            rst=0;
        end
    endtask
    task bad;
        begin
            @(negedge clk);
            if(fault!==1 || s_ready || tx_valid || done)$fatal(1,"poison must fence");
            s_valid=0; s_commit=0; s_abort=0;
            repeat(3)@(negedge clk);
            if(fault!==1 || s_ready || tx_valid || done)$fatal(1,"poison must stick");
        end
    endtask
    initial begin
        $readmemh("stimulus.hex",samples);
        fd=$fopen("actual.bin","wb");
        if(fd==0)$fatal(1,"file");
        reset();s_valid=1;s_sof=1;s_pixel=56'h40180000010203;bad();
        reset();s_valid=1;s_sof=1;s_eol=1;bad();
        reset();s_valid=1;s_sof=0;bad();
        reset();s_valid=1;s_sof=1;s_slot=7;bad();s_slot=5;
        reset();s_valid=1;s_sof=1;s_dt=-865;bad();s_dt=-19;
        reset();s_commit=1;bad();
        reset();s_abort=1;bad();
        reset();s_valid=1;s_sof=1;
        @(negedge clk);s_sof=0;
        repeat(8)@(negedge clk);
        s_pixel=1;bad();
        reset();
        // A never-committed slot must not issue any terminal certificate.
        // Additionally cut a partially transmitted nonterminal packet.
        s_valid=1; s_sof=1;
        @(negedge clk);s_sof=0;
        while(!tx_valid)@(negedge clk);
        tx_ready=1;
        repeat(123)@(negedge clk);
        s_abort=1;bad();
        reset();
        test=1;
    end
    always @(negedge clk) if(test)begin
        if(done)begin
            if(n!=N || j!=0 || packets!=66 || delay<50 || fault)$fatal(1,"not complete");
            $fclose(fd);
            $display("PASS OHX1 accepted=%0d packets=%0d stalls=%0d cycles=%0d poison=9",
                     n,packets,stalls,cycles);
            $finish;
        end
        if(cycles>=400000 || fault)$fatal(1,"fault or timeout n=%d j=%d",n,j);
        randq={randq[30:0],randq[31]^randq[21]^randq[1]^randq[0]};
        if(!held)begin
            s_valid=(n<N && randq[2:1]!=0);
            s_pixel=n<N ? samples[n] : 0;
            s_sof=s_valid && n==0;
            s_eol=s_valid && n%1280==1279;
        end
        tx_ready=randq[6:5]!=0;
        if(tx_valid && !stall && (j==0 || j==83 || j==84 || j==1343 || j==1347))tx_ready=0;
        s_commit=(delay==50);
        if(s_complete)delay=delay+1;
        if(delay==50 && !s_complete)$fatal(1,"missing completion");
    end
    always @(posedge clk) if(test && !rst)begin
        cycles=cycles+1;
        held=s_valid && !s_ready;
        if(s_valid && s_ready)n=n+1;
        if(stall && (tx_valid!==1 || stable!=={tx_sop,tx_eop,tx_byte}))$fatal(1,"unstable hold");
        stall=tx_valid && !tx_ready;
        if(stall)begin
            stable={tx_sop,tx_eop,tx_byte};
            stalls=stalls+1;
        end
        if(tx_valid && tx_ready)begin
            if(tx_sop!==(j==0) || tx_eop!==(j==1347) || ^tx_byte===1'bx)$fatal(1,"tx");
            if(packets>=64 && delay<50)$fatal(1,"unsealed");
            $fwrite(fd,"%c",tx_byte);
            if(j==1347)begin packets=packets+1;j=0;end
            else j=j+1;
        end
    end
endmodule
