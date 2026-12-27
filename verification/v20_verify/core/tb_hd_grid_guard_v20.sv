// Correct full-grid CRC is necessary but cannot certify a row envelope.
module tb_hd_grid_guard_v20;
    reg clk=0,rst_n=0,valid=0,last=0;
    reg [23:0] address=0;
    reg [7:0] data=0;
    wire [5:0] installed,admit,fault,commit,writing;
    always #1 clk=~clk;
    genvar k;
    for(k=0;k<6;k=k+1)begin: gates
        localparam [31:0] MAGIC = k==1 ? 32'h7c38f9bb : k==2 ? 32'h29fa3356 :
                                     k==3 ? 32'h26b103b3 : 32'h3fdd0e2f;
        hd_grid_guard_v20 #(.EXPECT_CRC(MAGIC),.LOOKAHEAD_Y(k==4 ? 13 : 12),
                             .LOOKBACK_Y(k==5 ? 18 : 12)) dut(
            .clk(clk),.rst_n(rst_n),.byte_valid(valid),.byte_address(address),
            .byte_data(data),.chunk_last(last),.packet_bad(1'b0),.idle(1'b1),
            .admit(admit[k]),.installed(installed[k]),.fault(fault[k]),
            .commit_pulse(commit[k]),.node_valid(writing[k])
        );
    end
    reg [5:0] sealed,inner;
    always @(posedge clk) if(rst_n)begin
        if(|(fault&(admit|installed|commit)))$fatal(1,"fault publicly accepted");
        if(|(writing&admit))$fatal(1,"admit during copy");
        if(|(sealed&commit))$fatal(1,"repeated seal");
        sealed <= sealed | commit;
        inner <= inner | {gates[5].dut.inner_seal,gates[4].dut.inner_seal,
                          gates[3].dut.inner_seal,gates[2].dut.inner_seal,
                          gates[1].dut.inner_seal,gates[0].dut.inner_seal};
    end
    task upload(input integer scenario,input [5:0] crc_ok,input [5:0] good);
        integer n,j;
        reg [15:0] x,y,ry,ly,rx;
        reg [63:0] word;
        begin
            @(negedge clk);
            sealed=0;inner=0;
            for(n=0;n<81*46;n=n+1)begin
                x=(n%81)*256;rx=x+16;
                y=(n/81)*248+176;ly=y;ry=y;
                // Corrupt independently, right first node vs left last.
                if(n==0 && scenario==1)ry=192;
                if(n==3725 && scenario==2)ly=45*256-193;
                if(n==0 && scenario==3)ry=191;
                if(n==3725 && scenario==3)ly=45*256-192;
                word={ry,rx,ly,x};
                for(j=0;j<8;j=j+1)begin
                    valid=1;address=8*n+j;data=word[j*8+:8];
                    last=(address[9:0]==1023 || address==29807);
                    @(negedge clk);
                end
            end
            valid=0;last=0;
            repeat(3800)@(negedge clk);
            if(inner!==crc_ok || installed!==good || admit!==good ||
               sealed!==good || fault!==(~good))
                $fatal(1,"case %d inner=%b admitted=%b sealed=%b faults=%b",scenario,inner,admit,sealed,fault);
            $display("case=%0d CRC accepted=%b sealed=%b fault=%b",scenario,inner,sealed,fault);
        end
    endtask
    initial begin
        repeat(5)@(negedge clk); rst_n=1;
        upload(0,6'b110001,6'b000001);
        upload(1,6'b000010,6'b000000);
        upload(2,6'b000100,6'b000000);
        upload(3,6'b001000,6'b001000);
        upload(0,6'b110001,6'b000001);
        $display("PASS bounds, impossible capacity, CRC and replacement");
        $finish;
    end
endmodule
