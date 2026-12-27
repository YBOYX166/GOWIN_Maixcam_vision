// Feed only synthetic binocular intensities through the actual Verilated
// D96 / Q6 RTL. Reuse only the fixture's checked grid loader and clock.
// The original driver's procedural texture is never sampled here.
#define main prior_fixture_main
#include "driver.cpp"
#undef main
#include <array>

int main(int argc, char** argv) {
    VerilatedContext context;
    context.threads(1);
    context.commandArgs(argc, argv);
    DUT d(&context);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    boot(d);
    FILE* in = std::fopen("pair.bin", "rb");
    FILE* out = std::fopen("q6.bin", "wb");
    check(in && out, "optical fixture files");
    std::vector<std::array<uint8_t,2>> src(N);
    std::vector<std::array<uint8_t,7>> dst(N);
    for (unsigned frame=1;frame<=8;++frame) {
        check(std::fread(src.data(), 2, N, in)==N, "two full eyes per exposure");
        const uint64_t stamp=ORIGIN+clk/2;
        unsigned int put=0, read=0, commit=0, refines=0;
        for (unsigned t=0;t<PERIOD;++t) {
            const bool v=t/1728<H && t%1728<W;
            d.s_valid=v; d.s_sof=v && !put; d.s_eol=v && put%W==W-1;
            d.s_end=t==PERIOD-1728;
            d.s_raw_l=v ? src[put][0] : 0;
            d.s_raw_r=v ? src[put][1] : 0;
            d.s_frame_id=frame; d.s_session_id=0xfa200001;
            d.s_timestamp=stamp; d.s_dt_cyc=0;
            d.s_line_l=d.s_line_r=864; d.s_swap=0;
            low(d);
            check(!d.m_abort && !d.join_errors && !d.grid_error, "grid, alignment, abort");
            if (v) {
                check(d.s_ready && put/W==t/1728 && put%W==t%1728, "undrained input");
                ++put;
            }
            if (d.m_valid) {
                check(read<N && bool(d.m_sof)==(read==0) && bool(d.m_eol)==(read%W==W-1), "raster");
                check(d.m_frame_id==frame && d.m_timestamp==stamp && d.m_session_id==0xfa200001 &&
                      !d.m_dt_cyc && !d.m_swap && d.m_line_l==864 && d.m_line_r==864 &&
                      !d.m_calib_id && d.m_cfg_epoch==1, "frame identity");
                const bool border=read%W==W-1 || read/W==H-1;
                check(d.m_raw_l==src[read][0] && d.m_raw_r==src[read][1], "raw location");
                check(d.m_rect_l==(border ? 0 : d.m_raw_l) && d.m_rect_r==(border ? 0 : d.m_raw_r),
                      "test grid alignment");
                check((d.m_q6<6144 || d.m_q6==65535) && (d.m_conf>>7)==d.m_refined, "Q6/conf");
                dst[read++] = {d.m_raw_l,d.m_raw_r,d.m_rect_l,d.m_rect_r,
                               uint8_t(d.m_q6),uint8_t(d.m_q6>>8),d.m_conf};
                refines += d.m_refined;
            }
            check(!d.loc_result_valid, "virtual grid must never advertise metric calibration");
            rise(d);
            if (d.m_commit) {
                check(!commit && d.m_commit_ticks==d.now_27-stamp && d.m_frame_id==frame, "commit");
                commit=t+1;
            }
        }
        check(put==N && read==N && commit && d.commits==frame && d.core_done==frame &&
              !d.active && !d.core_drops && !d.aborts, "frame accounting");
        check(std::fwrite(dst.data(), 7, N, out)==N && !std::fflush(out), "write");
        std::printf("frame=%u pixels=%u tick=%llu end=%u refined=%u\n", frame, read,
                    (unsigned long long)stamp, commit, refines);
    }
    check(std::fgetc(in)==EOF && !std::fclose(in) && !std::fclose(out), "file accounting");
    d.final();
    std::puts("PASS 8 exposures, synthetic eyes, real simulated Q6");
    return 0;
}
