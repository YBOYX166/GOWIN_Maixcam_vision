`timescale 1ns/1ps
// Adversarial controller-level handshakes. No sensor or SCCB master here.
module dim_gain_fault_tb;
    reg clk=0,rst=1,offer=0,allow=1,vts=0,ready=1,locked=1,flip=1;
    reg phase=1,phase_fault=0,commit=0;
    reg [9:0] g=248,next_g=372;
    reg [19:0] e=15680,next_e=15680;
    reg [3:0] err=0;
    wire issue,pending,accepted,read_back,effective,refused,ignored,fault;
    wire [3:0] reason;
    wire [31:0] requests,accepts,verified,applied;
    always #1 clk=!clk;
    dim_gain_v19 #(.CEILING(372),.TIMEOUT(9)) dut(
        clk,rst,offer,allow,next_e,next_g,32'd15,vts,ready,locked,flip,1'b1,err,
        phase,phase_fault,e,g,commit,32'd16,issue,pending,accepted,read_back,
        effective,refused,ignored,fault,reason,requests,accepts,verified,applied);
    wire default_issue,default_refused;
    dim_gain_v19 original(.clk(clk),.rst(rst),.offer(offer),.permit(1'b1),
        .proposed_e(20'd15680),.proposed_g(10'd372),.offer_id(32'd15),
        .vts_request(1'b0),.controller_ready(1'b1),.ae_locked(1'b1),
        .flip_verified(1'b1),.cameras_ok(1'b1),.errors(4'd0),.phase_locked(1'b1),
        .phase_fault(1'b0),.locked_e(20'd15680),.locked_g(10'd248),
        .pair_commit(1'b0),.pair_id(32'd16),.issue(default_issue),.refused(default_refused));
    task tick;
        begin @(negedge clk);end
    endtask
    task test(input integer code,input integer expected);
        integer t;
        begin
            rst=1;offer=0;allow=1;vts=0;ready=1;locked=1;flip=1;phase=1;
            phase_fault=0;err=0;g=248;e=15680;next_g=372;next_e=15680;commit=0;
            tick();tick();rst=0;offer=1;
            case(code)
                1:vts=1;
                2:next_g=373;
                3:next_e=15664;
                4:allow=0;
            endcase
            tick();offer=0;
            if(!default_refused || default_issue || requests!=1)$fatal(1,"default gate");
            if(code<=4)begin
                if(!refused || pending || fault || reason!=expected || accepts)
                    $fatal(1,"rejection %0d",code);
            end else begin
                g=code==5 ? 371:372;locked=0;flip=0;ready=0;phase=code==10;
                tick();
                if(code!=5 && !accepted)$fatal(1,"acceptance %0d",code);
                case(code)
                    6:err=2;
                    7:phase_fault=1;
                    8:g=116;
                    9:begin end // No time-bounded readback.
                    default:begin ready=1;locked=1;flip=1;end
                endcase
                if(code==11)offer=1;
                tick();offer=0;
                if(code==11 && (!ignored || requests!=1 || !read_back))
                    $fatal(1,"busy request not isolated");
                if(code==12)begin phase=1;commit=1;g=248;end
                // Late success after timeout must not clear a fault.
                for(t=0;t<10;t=t+1)tick();
                err=0;phase_fault=0;ready=1;locked=1;flip=1;phase=1;g=372;commit=1;
                tick();tick();
                if(!fault || pending || applied || effective || reason!=expected)
                    $fatal(1,"fault %0d got %0d expected %0d",code,reason,expected);
            end
        end
    endtask
    initial begin
        test(1,2);test(2,1);test(3,1);test(4,2);test(5,4);test(6,5);
        test(7,5);test(8,7);test(9,6);test(10,8);test(11,6);test(12,7);
        $display("FAULTS 12");
        $finish;
    end
endmodule
