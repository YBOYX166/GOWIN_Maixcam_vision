// Non-identity optical calibration -> 32-row remap -> D96 / Q6.
// Reuse the original clock only. No dependency on truth, pose or distance.
#define main original_main
#include "driver.cpp"
#undef main
#include <array>

void install(DUT& d) {
    d.rst=1; d.s_valid=d.s_sof=d.s_eol=d.s_cancel=d.s_end=0;
    d.s_raw_l=d.s_raw_r=d.s_frame_id=d.s_session_id=d.s_timestamp=0;
    d.s_swap=d.s_line_l=d.s_line_r=d.s_dt_cyc=0;
    d.lut_v=d.lut_sop=d.lut_eop=d.lut_byte=0;
    d.plane_enable=0; d.plane_a=d.plane_b=d.plane_c=d.plane_margin=0; d.m_ready=1;
    for (int i=0;i<8;++i)tick(d);
    d.rst=0;
    for (int i=0;i<4;++i)tick(d);
    check(!d.installed && !d.s_ready, "premature admission");
    FILE* fp=std::fopen("packets.bin","rb");
    check(fp, "packet file");
    for (unsigned n=0;n<30;++n) {
        const unsigned bytes=(n==29 ? 112 : 1024)+10;
        for (unsigned i=0;i<bytes;++i) {
            int b=std::fgetc(fp); check(b!=EOF,"short packet");
            d.lut_v=1; d.lut_byte=b; d.lut_sop=i==0; d.lut_eop=i+1==bytes;
            tick(d);
        }
        d.lut_v=d.lut_sop=d.lut_eop=d.lut_byte=0;
        for(unsigned i=0; !d.lut_ack && i<2200;++i)tick(d);
        check(d.lut_ack && !d.grid_error && !d.s_ready, "packet ACK or load interlock");
        tick(d);
    }
    check(std::fgetc(fp)==EOF && !std::fclose(fp), "additional grid data");
    for (unsigned i=0; !d.installed && i<5200;++i)tick(d);
    check(d.installed && d.s_ready && !d.grid_error && !d.m_calib_id, "diagnostic install");
    std::printf("boot=%llu chunks=30 synthetic=1 calibrated=0\n",(unsigned long long)clk);
}

int main(int argc,char** argv) {
    VerilatedContext context;
    context.threads(1); context.commandArgs(argc,argv);
    DUT d(&context);
    std::setvbuf(stdout,nullptr,_IONBF,0);
    install(d);
    FILE* in=std::fopen("pairs.bin","rb");
    FILE* out=std::fopen("stream.bin","wb");
    check(in && out, "io");
    std::vector<std::array<uint8_t,2>> src(N);
    std::vector<std::array<uint8_t,7>> result(N);
    for (unsigned id=1;id<=11;++id) {
        check(std::fread(src.data(),2,N,in)==N,"incomplete input");
        const auto stamp=ORIGIN+clk/2;
        const bool dense=(id==11);
        const unsigned row=dense ? W : 1728,limit=dense ? N+54000 : PERIOD;
        unsigned put=0,read=0,commit=0,first=0,last=0,done=0;
        for (unsigned t=0;t<limit;++t) {
            bool valid=(t/row<H && t%row<W);
            d.s_valid=valid; d.s_sof=valid && !put; d.s_eol=valid && put%W==W-1;
            d.s_end=dense ? (valid && put+1==N) : t==PERIOD-1728;
            d.s_raw_l=valid ? src[put][0] : 0;
            d.s_raw_r=valid ? src[put][1] : 0;
            d.s_frame_id=id; d.s_session_id=0x23202001; d.s_timestamp=stamp;
            d.s_swap=0; d.s_line_l=d.s_line_r=unsigned(row/2); d.s_dt_cyc=0;
            low(d);
            check(!d.m_abort && !d.join_errors && !d.grid_error && !d.faults,
                  "abort or alignment");
            if (valid) {
                check(d.s_ready && put==t/row*W+t%row,"stalled or shifted");
                ++put;
            }
            if (d.m_valid) {
                check(read<N && bool(d.m_sof)==!read && bool(d.m_eol)==(read%W==W-1),
                      "framing");
                check(d.m_timestamp==stamp && d.m_frame_id==id && !d.m_dt_cyc &&
                      d.m_session_id==0x23202001 && !d.m_swap && !d.m_calib_id &&
                      d.m_cfg_epoch==1 && d.m_line_l==row/2 && d.m_line_r==row/2,
                      "descriptor");
                check(d.m_raw_l==src[read][0] && d.m_raw_r==src[read][1],"raw pair");
                check((d.m_q6<6144 || d.m_q6==65535) && (d.m_conf>>7)==d.m_refined,
                      "q6 or confidence");
                if (!first) first=t+1;
                last=t+1;
                result[read++]={d.m_raw_l,d.m_raw_r,d.m_rect_l,d.m_rect_r,
                                uint8_t(d.m_q6),uint8_t(d.m_q6>>8),d.m_conf};
            }
            check(!d.loc_result_valid, "diagnostic metric output");
            rise(d);
            if (!done && d.core_done==id)done=t+1;
            if (d.m_commit) {
                check(!commit && d.m_commit_ticks==d.now_27-stamp && d.m_frame_id==id, "commit");
                commit=t+1;
            }
        }
        check(put==N && read==N && commit && done && d.commits==id && d.core_done==id &&
              !d.active && !d.aborts && !d.core_drops, "terminal credits");
        check(std::fwrite(result.data(),7,N,out)==N && !std::fflush(out),"stream write");
        std::printf("id=%u row=%u n=%u first=%u last=%u done=%u commit=%u raw=%u rect=%u\n",
                    id,row,read,first,last,done,commit,d.raw_peak,d.rect_peak);
    }
    check(std::fgetc(in)==EOF && !std::fclose(in) && !std::fclose(out), "file size");
    d.final();
    std::puts("PASS optical 10 images + 1 dense repeat");
    return 0;
}
