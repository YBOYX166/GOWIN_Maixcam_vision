`timescale 1ns/1ps
module tb_lcd_writer;
 bit clk=0,rst=0,hdr=0,pix=0,ack=0,done=0;
 always #5 clk=!clk;
 wire de,req,ready;
 wire [23:0] rgb;
 wire [28:0] addr;
 wire [255:0] data;
 logic [7:0] val;
 ddr3_lcd #(.TEST_FRAMES(1)) lcd(.lcd_pclk(clk),.lcd_rst_n(rst),
   .ddr_clk(clk),.ddr_rst_n(1'b0),.frame_valid_a(1'b0),.frame_valid_b(1'b0),
   .disp_bank_a(1'b0),.disp_bank_b(1'b0),.init_calib(1'b0),.ddr_clk_en(1'b0),
   .rd_data('0),.rd_ack(1'b0),.rd_valid(1'b0),.lcd_rgb(rgb),.lcd_de(de));
 ddr3_fb_writer #(.SRC_W(80),.SRC_H(1)) w(.clk(clk),.rst_n(rst),.hdr_valid(hdr),
   .hdr_w(80),.hdr_h(1),.hdr_fmt(2),.hdr_bpp(1),.hdr_bytes(80),
   .pix_valid(pix),.pix_byte(val),.frame_done(done),.disp_bank_sync(1'b0),
   .beat_ack(ack),.beat_req(req),.beat_addr(addr),.beat_data(data),.frame_ready(ready));
 initial begin
   repeat(3) @(negedge clk); rst=1;
   for(int run=0;run<2;run++) begin
     hdr=1; @(negedge clk); hdr=0; pix=1;
     for(int i=0;i<80;i++) begin
       val=i<16 ? 0 : 255;
       ack=run==1 && i==79;
       if(ack && (!req || addr!=5 || data!='0)) $fatal;
       @(negedge clk);
     end
     pix=0; ack=1; done=1;
     for(int j=0;j<4;j++) begin
       if (!req || addr!=5+j+run || (j+run>0 && data!='1)) $fatal;
       @(negedge clk); done=0;
     end
     ack=0; repeat(2) @(negedge clk);
     if(req || ready!=(run==1)) $fatal;
   end
   $display("FIFO PASS");
 end
 integer n=0,x,y,p;
 logic [23:0] expected;
 always @(negedge clk) if(de) begin
   x=n%480; y=n/480%800; p=n/384000;
   case(p)
    0: expected='hff0000;
    1: expected='h00ff00;
    2: expected='h0000ff;
    3: expected='hffffff;
    4: expected=0;
    5: expected=(x/60*255+3)/7*65793;
    6: expected=(128>>(x/60))<<(y<267?16:y<534?8:0);
    default: expected='hff0000;
   endcase
   if(rgb!==expected) $fatal(1,"pixel %d got %h expected %h",n,rgb,expected);
   n=n+1;
   if(n==2688001) begin $display("LCD PASS"); $finish; end
 end
 initial begin repeat(4500000) @(posedge clk); $fatal; end
endmodule
