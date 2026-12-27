`timescale 1ns/1ps
// Compare inferred storage against Pango memory primitives. Exercise only
// legal packer and local AW -> W owner cadence, including half-slot reuse.
module tb_record_model;
    reg clk=0,rst=1,push=0,pop=0;
    always #9.26 clk=!clk;
    reg [255:0] payload;
    reg [7:0] wp=0,rp=0;
    wire [255:0] rtl_data,hard_data,small_data;
    wire [256:0] h0,h1;
    wire [31:0] a0,a1;
    reg [2:0] slot=0;
    reg first=0,last=0,load=0;
    reg [256:0] fields=0;
    reg [31:0] age=0;
    reg compare_small=1;
    osh4_record_bank_v20 rtl(
        .clk(clk),.rst(rst),.push(push),.pop(pop),.write_slot(wp),.read_slot(rp),
        .in_beat(payload),.out_beat(rtl_data),.frame(slot),.first(first),.last(last),
        .load(load),.fields(fields),.age(age),.header(h0),.ticks(a0));
    osh4_record_model_v20 model(
        .clk(clk),.rst(rst),.push(push),.pop(pop),.write_slot(wp),.read_slot(rp),
        .in_beat(payload),.out_beat(hard_data),.frame(slot),.first(first),.last(last),
        .load(load),.fields(fields),.age(age),.header(h1),.ticks(a1));
    legacy_drm small_fifo(
        .clk(clk),.we(push && compare_small),.re(pop && compare_small),
        .wa(wp[4:0]),.ra(rp[4:0]),.data(payload),.q(small_data));

    integer count=0,consumed=0,issued=0,common_words=0,wr_overlap=0,rd_overlap=0;
    integer i,k;
    reg [255:0] expected[0:255];
    reg [255:0] readback;
    reg delayed=0;
    task automatic step(input integer wr,input integer rd);
        reg [255:0] now;
        integer j;
        begin
            @(negedge clk);
            push=wr!=0;
            pop=rd!=0;
            if((push && (count==256 || (compare_small && count==32))) || (pop && count==0))
                $fatal(1,"invalid occupancy %0d",count);
            if(push)begin
                for(j=0;j<8;j=j+1)payload[32*j+:32]=$urandom;
                expected[wp]=payload;
                issued=issued+1;
            end else payload={256{1'bx}};
            if(pop)now=expected[rp];
            @(posedge clk);
            if(model.re && model.we && model.wa==model.ra)$fatal(1,"RAM address collision");
            if(push && model.put_odd)$fatal(1,"back-to-back pushes");
            if(pop && model.get_odd)$fatal(1,"back-to-back pops");
            if(model.re && model.we && model.wa[8:1]==model.ra[8:1])begin
                if(model.wa[0])wr_overlap=wr_overlap+1;
                else rd_overlap=rd_overlap+1;
            end
            #4;
            if(delayed)begin
                if(rtl_data!==readback || hard_data!==readback)
                    $fatal(1,"bad sampled word %0d, WP=%0d RP=%0d",consumed,wp,rp);
                if(compare_small && small_data!==readback)$fatal(1,"old word changed");
                consumed=consumed+1;
                if(compare_small)common_words=common_words+1;
            end
            if(pop)begin
                if(compare_small && small_data!==now)$fatal(1,"old read data not valid by WA");
                readback=now;rp=rp+1'b1;
            end
            if(push)wp=wp+1'b1;
            count=count+wr-rd;
            delayed=pop;
        end
    endtask

    task automatic sweep(input integer depth);
        integer j;
        begin
            @(negedge clk);
            rst=1;pop=0;push=0;
            repeat(4)@(negedge clk);
            rst=0;
            if(count || delayed)$fatal(1,"undrained queue");
            wp=0;rp=0;
            // First possible read after write, including pointer wrapping.
            for(j=0;j<depth*2;j=j+1)begin
                step(1,0);step(0,1);step(0,0);step(0,0);
            end
            for(j=0;j<depth;j=j+1)begin
                step(1,0);repeat(3)step(0,0);
            end
            // First possible refill after draining one slot from full.
            for(j=0;j<depth*2;j=j+1)begin
                step(0,1);step(1,0);repeat(2)step(0,0);
            end
            for(j=0;j<depth/2;j=j+1)begin
                step(0,1);repeat(2)step(0,0);
            end
            // Concurrent access with both even halves selected.
            for(j=0;j<depth*2;j=j+1)begin
                step(1,1);repeat(3)step(0,0);
            end
            for(j=0;j<depth/2;j=j+1)begin
                step(0,1);repeat(2)step(0,0);
            end
            if(count || delayed || issued!=consumed)$fatal(1,"queue not empty");
        end
    endtask

    reg [288:0] want[0:7];
    initial begin
        repeat(10)@(negedge clk);
        sweep(32);
        compare_small=0;
        sweep(256);
        if(wr_overlap!=576 || rd_overlap!=512 || common_words!=224 || consumed!=2016)
            $fatal(1,"coverage %0d %0d %0d %0d",wr_overlap,rd_overlap,common_words,consumed);
        for(i=0;i<8;i=i+1)begin
            @(negedge clk);slot=i;
            fields[256]=i[0];
            for(k=0;k<8;k=k+1)fields[32*k+:32]=$urandom;
            first=1;age=$urandom;
            @(negedge clk);first=0;last=1;want[i]={fields,age};fields=0;
            @(negedge clk);last=0;age=0;
        end
        for(i=7;i>=0;i=i-1)begin
            @(negedge clk);slot=i;load=1;
            @(posedge clk);#4;
            if({h0,a0}!==want[i] || {h1,a1}!==want[i])$fatal(1,"descriptor %0d",i);
        end
        $display("PASS history words=%0d shared=%0d adjacent wr/rd=%0d/%0d descriptors=8",
                 consumed,common_words,wr_overlap,rd_overlap);
        $finish;
    end
    initial #500000 $fatal(1,"timeout");
endmodule
