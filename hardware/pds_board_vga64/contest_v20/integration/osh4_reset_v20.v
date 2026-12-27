module osh4_reset_v20(input wire clk,arst,output wire rst);
    (* ASYNC_REG="TRUE" *) reg [3:0] sync;
    always @(posedge clk or posedge arst)
        if(arst)sync<=15;else sync<={sync[2:0],1'b0};
    assign rst=sync[3];
endmodule
