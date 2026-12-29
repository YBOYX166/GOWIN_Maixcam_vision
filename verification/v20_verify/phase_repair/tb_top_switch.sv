`timescale 1ns/1ns
// Elaboration-only check. No clocks, IP simulation, or board activity.
module tb_top_switch;
    osh4_pg200_v20 #(.MODE(2),.RAW_ONLY(0)) defaults();
    osh4_pg200_v20 #(.MODE(2),.RAW_ONLY(0),.RECOVER_SHORT(1)) metric();
    osh4_pg200_v20 #(.MODE(2),.RAW_ONLY(1),.RECOVER_SHORT(1)) raw();
    osh4_pg200_v20 #(.MODE(2),.RAW_ONLY(0),.CANDIDATE(1),.RECOVER_SHORT(1)) probe();
    osh4_pg200_v20 #(.MODE(0),.RAW_ONLY(0),.RECOVER_SHORT(1)) slow();
    osh4_pg200_v20 #(.MODE(1),.RAW_ONLY(0),.RECOVER_SHORT(1)) middle();
    osh4_pg200_v20 #(.MODE(3),.RAW_ONLY(0),.RECOVER_SHORT(1)) other_format();
    initial begin
        if(defaults.sensors.REPORT_SHORT!==0 || metric.sensors.REPORT_SHORT!==1 ||
           raw.sensors.REPORT_SHORT!==0 || probe.sensors.REPORT_SHORT!==0 ||
           slow.sensors.REPORT_SHORT!==0 || middle.sensors.REPORT_SHORT!==0 ||
           other_format.sensors.REPORT_SHORT!==0)$fatal(1,"unexpected short-row profile");
        $display("PASS strict defaults, RAW, candidate, other modes and explicit MODE2 metric");
        $finish;
    end
endmodule
