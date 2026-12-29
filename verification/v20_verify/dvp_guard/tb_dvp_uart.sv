`timescale 1ns/1ps
module tb_dvp_uart;
    reg clk=0,rst=1,cancel=0,guard_valid=0,sample=0;
    always #5 clk=~clk;
    reg [31:0] id=0;
    wire event_v,ready,tx;
    wire [175:0] event_data;
    localparam [175:0] GUARD={8'ha9,152'd5841,16'h64a5};
    localparam [159:0] REPORT={144'd3062,16'h39a5};
    // Left eye shortened by one byte, right eye intact, row 236.
    dvp_abort_v20 tap(.clk(clk),.rst(rst),.cancel(cancel),.id(id),
        .left({8'h30,2'b10,10'd236,12'd1279}),.right({8'd0,2'b10,10'd236,12'd1280}),
        .position({10'd236,10'd0}),.cause(16'h02e2),.core_detail(16'h8000),
        .event_valid(event_v),.event_data(event_data),.first_valid(),.first_data(),.abort_count());
    latency_uart_v9 uart(clk,rst,1'b1,tx,sample,REPORT,
        1'b0,32'd0,32'd0,64'd0,1'b0,176'd0,176'd0,guard_valid,GUARD,ready,event_v,event_data);

    task automatic receive(output reg [7:0] value);
        integer i;
        begin
            @(negedge tx);
            repeat(14) @(posedge clk);
            if(tx!==0) $fatal(1,"start");
            for(i=0;i<8;i=i+1) begin
                repeat(29) @(posedge clk);
                value[i]=tx;
            end
            repeat(29) @(posedge clk);if(tx!==1) $fatal(1,"stop 1");
            repeat(29) @(posedge clk);if(tx!==1) $fatal(1,"stop 2");
        end
    endtask
    integer i;
    reg [7:0] octet;
    initial begin
        repeat(4) @(negedge clk);
        rst=0;
        @(negedge clk);id=32'h12345678;cancel=1;
        @(negedge clk);sample=1;cancel=0;
        @(negedge clk);sample=0;id=32'h44444444;cancel=1;
        if(!ready) $fatal(1,"DVP stole reply credit");
        @(negedge clk);cancel=0;guard_valid=1;
        if(!ready) $fatal(1,"late HDMI guard reply blocked");
        @(negedge clk);guard_valid=0;
        repeat(3) @(negedge clk);
        if(!uart.dvp_overrun) $fatal(1,"diagnostic pressure not reported");
    end
    initial begin
        for(i=0;i<68;i=i+1) begin
            receive(octet);
            if(i<20 && octet!==REPORT[i*8+:8]) $fatal(1,"legacy report altered");
            if(i>=20 && i<42 && octet!==GUARD[(i-20)*8+:8]) $fatal(1,"query altered");
            $display("BYTE %02h",octet);
        end
        $display("PASS UART 8N2 legacy, query priority, overrun and abort");
        $finish;
    end
    initial begin #400000;$fatal(1,"UART timeout");end
endmodule
