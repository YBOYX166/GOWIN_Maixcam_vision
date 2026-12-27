// Synthetic pixel and descriptor tests. No camera or network inputs.
#include "Vhd_depth_path_v20.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>

namespace {
constexpr unsigned W=1280,H=720,N=W*H,PERIOD=1728*750;
constexpr uint64_t ORIGIN=(uint64_t(1)<<32)-43000;
using DUT=Vhd_depth_path_v20;
uint64_t clk=0;
void check(bool test,const char* message) {
    if(!test) {std::fprintf(stderr,"FAIL at cycle %llu: %s\n",(unsigned long long)clk,message);std::exit(1);}
}
void low(DUT &d) {d.now_27=ORIGIN+clk/2;d.clk=0;d.eval();}
void rise(DUT &d) {d.clk=1;d.eval();++clk;}
void tick(DUT &d) {low(d);rise(d);}
void boot(DUT &d) {
    d.rst=1;d.s_valid=d.s_sof=d.s_eol=d.s_cancel=d.s_end=0;
    d.s_raw_l=d.s_raw_r=d.s_frame_id=d.s_session_id=d.s_timestamp=0;
    d.s_swap=d.s_line_l=d.s_line_r=d.s_dt_cyc=0;
    d.lut_v=d.lut_sop=d.lut_eop=d.lut_byte=0;
    d.plane_enable=1;d.plane_a=d.plane_b=0;d.plane_c=512u<<16;d.plane_margin=64;d.m_ready=1;
    for(int i=0;i<8;++i)tick(d);
    d.rst=0;
    for(int i=0;i<4;++i)tick(d);
    check(!d.installed && !d.s_ready,"grid guard");
    std::vector<uint8_t> grid;
    for(unsigned y=0;y<=H/16;y++)for(unsigned x=0;x<=W/16;x++)
        for(int eye=0;eye<2;++eye)grid.insert(grid.end(),{0,uint8_t(x),0,uint8_t(y)});
    int chunks=0;
    for(unsigned off=0;off<grid.size();off+=1024) {
        unsigned size=std::min(1024u,unsigned(grid.size()-off));
        std::vector<uint8_t> packet={0xaa,0x55,0x10,1,uint8_t(chunks),0,uint8_t(size),uint8_t(size>>8)};
        packet.insert(packet.end(),grid.begin()+off,grid.begin()+off+size);
        uint16_t crc=0xffff;
        for(auto b:packet) {
            crc^=uint16_t(b)<<8;
            for(int k=0;k<8;++k)crc=(crc<<1)^((crc&0x8000) ? 0x1021:0);
        }
        packet.push_back(uint8_t(crc));packet.push_back(uint8_t(crc>>8));
        for(unsigned i=0;i<packet.size();++i) {
            d.lut_v=1;d.lut_sop=i==0;d.lut_eop=i+1==packet.size();d.lut_byte=packet[i];tick(d);
        }
        d.lut_v=d.lut_sop=d.lut_eop=d.lut_byte=0;
        for(unsigned i=0;!d.lut_ack && i<2200;++i)tick(d);
        check(d.lut_ack && !d.grid_error,"LUT ACK");
        ++chunks;tick(d);
    }
    for(int i=0;i<5000 && !d.installed;++i)tick(d);
    check(chunks==30 && d.installed && d.s_ready && !d.grid_error,"grid install");
    std::printf("boot=%llu grid_crc=5a0a959d chunks=%d metric=off\n",(unsigned long long)clk,chunks);
}
uint8_t scene(unsigned x,unsigned y,unsigned id) {
    uint32_t t=(x+1)*2654435761u ^ (y+id*41)*2246822519u;
    t^=t>>16;t*=0x7feb352d;t^=t>>15;
    return uint8_t((t%216)+20);
}
uint16_t pair_at(unsigned i,unsigned id) {
    unsigned x=i%W,y=i/W;
    unsigned disp=(x>=350 && x<790 && y>=180 && y<550) ? 45+id : 11+id;
    return uint16_t(scene(x,y,id))|(uint16_t(scene(std::min(W-1,x+disp),y,id))<<8);
}
void supply(DUT &d,unsigned frame,unsigned idx,unsigned tex,uint64_t stamp,bool valid) {
    uint16_t pair=pair_at(idx,tex);
    d.s_valid=valid;d.s_sof=valid && !idx;d.s_eol=valid && idx%W==W-1;
    d.s_raw_l=uint8_t(pair);d.s_raw_r=uint8_t(pair>>8);
    // Poison external metadata after the first accepted sample.
    d.s_frame_id=idx ? 0 : frame;d.s_session_id=idx ? 0 : 0xda123456;
    d.s_timestamp=idx ? 0 : stamp;d.s_dt_cyc=idx ? 0 : uint32_t(-104);
    d.s_line_l=d.s_line_r=idx ? 0 : 864;d.s_swap=idx ? 0 : 1;
}
void fault(DUT &d,bool malformed) {
    unsigned accepted=0,seen=0;
    unsigned before=d.aborts,was=d.commits,drop=d.core_drops;
    auto stamp=ORIGIN+clk/2;
    for(unsigned age=0;age<100000;++age) {
        supply(d,malformed ? 101:102,accepted,1,stamp,true);
        if(malformed && accepted==1241)d.s_eol=1;
        d.m_ready=malformed || seen<25;
        low(d);
        if(d.s_ready)++accepted;
        seen+=d.m_valid;
        rise(d);
        if(d.m_abort)break;
    }
    check(d.m_abort && d.aborts==before+1 && d.commits==was && (d.faults&(malformed?4:1)),
          "malformed line or MAC stall must emit one abort");
    supply(d,0,0,0,0,false);d.m_ready=1;
    unsigned wait=0;
    do { tick(d);++wait; } while(!d.s_ready && wait<230000);
    check(d.s_ready && d.core_drops==drop+1 && d.aborts==before+1 && d.commits==was && !d.active,
          "watchdog did not recover");
    std::printf("fault=%s accepted=%u emitted=%u recovery=%u\n",malformed?"short_row":"mac_stall",accepted,seen,wait);
}
} // namespace

double sc_time_stamp() { return 0; }
int main(int argc,char **argv) {
    VerilatedContext context;context.threads(1);context.commandArgs(argc,argv);
    DUT d(&context);
    std::setvbuf(stdout,nullptr,_IONBF,0);
    boot(d);
    FILE *runs=std::fopen("runs.csv","wb");
    check(runs!=nullptr,"trace open");
    std::fprintf(runs,"frame,start,length\n");
    std::vector<uint8_t> reference,frame;
    const uint64_t zero=clk;
    for(unsigned no=1;no<=6;++no) {
        if(no==6){fault(d,true);fault(d,false);}
        // 1..3 live 54 MHz. 4 injects 64-beat DDR bursts with 1..20
        // pauses. 5 drives maximal II=1. 6 replays scene 1 after errors.
        bool live=no<=3;
        unsigned scene_id=live ? no : 1;
        unsigned row_period=no==5 ? W : 1728, limit=no==5 ? N+50000 : PERIOD;
        unsigned input=0,output=0,ccl=0,ccl_error=0,obs=0,refines=0,usable=0;
        unsigned finish=0,first=0,last=0,done=0,committed=0,longest=0;
        unsigned prev_done=d.core_done,prev_commit=d.commits,prev_drop=d.core_drops;
        uint64_t start=clk,stamp=ORIGIN+clk/2;
        uint64_t segment=0;
        unsigned length=0;
        frame.clear();frame.reserve(8*N);
        auto flush=[&](){
            if(!length)return;
            if(live)std::fprintf(runs,"%u,%llu,%u\n",no,(unsigned long long)segment,length);
            longest=std::max(length,longest);length=0;
        };
        for(unsigned age=0;age<limit;++age) {
            unsigned row=age/row_period,col=age%row_period;
            unsigned gap=1+((row*13+7)%20);
            bool pending=(no==4) ? (row<H && col<20*(64+gap) && col%(64+gap)<64)
                                 : (row<H && col<W);
            supply(d,no,input,scene_id,stamp,pending);
            d.s_end=live ? age==limit-row_period : pending && input==N-1;
            low(d);
            check(!d.m_abort && !d.join_errors && !d.grid_error,"unexpected abort, join or grid error");
            if(pending) {
                check(d.s_ready && input/W==row,"source backpressure or wrong row");
                if(++input==N)finish=age+1;
            }
            if(d.m_valid) {
                check(output<N && d.m_sof==(output==0) && d.m_eol==(output%W==W-1),"output framing");
                check(d.m_frame_id==no && d.m_timestamp==stamp && d.m_session_id==0xda123456 &&
                      d.m_dt_cyc==uint32_t(-104) && d.m_swap && d.m_line_l==864 && d.m_line_r==864 &&
                      !d.m_calib_id && d.m_cfg_epoch==1,"metadata");
                uint16_t raw=pair_at(output,scene_id);
                bool border=output%W==W-1 || output/W==H-1;
                check(d.m_raw_l==uint8_t(raw) && d.m_raw_r==uint8_t(raw>>8),"raw raster");
                check(d.m_rect_l==(border ? 0:uint8_t(raw)) && d.m_rect_r==(border ? 0:uint8_t(raw>>8)),"identity raster");
                check((d.m_q6<6144 || d.m_q6==65535) && (d.m_conf>>7)==d.m_refined,"Q6/conf");
                frame.insert(frame.end(),{d.m_raw_l,d.m_raw_r,d.m_rect_l,d.m_rect_r,
                                        uint8_t(d.m_q6),uint8_t(d.m_q6>>8),d.m_conf,d.m_refined});
                if(!output)first=age;
                if(!length)segment=clk-zero;
                ++length;++output;last=age;refines+=d.m_refined;usable+=d.m_q6!=65535;
            } else flush();
            ccl+=d.loc_valid;ccl_error+=d.loc_valid && d.loc_frame_error;obs+=d.obs_valid;
            check(!d.loc_result_valid,"identity grid must not publish metric coordinates");
            rise(d);
            if(d.core_done!=prev_done && !done)done=age+1;
            if(d.m_abort) {
                std::printf("abort frame=%u age=%u input=%u output=%u errors=%u raw_peak=%u join=%u\n",
                            no,age,input,output,d.faults,d.raw_peak,d.join_errors);
                return 2;
            }
            if(d.m_commit) {
                check(!committed && d.m_commit_ticks==d.now_27-stamp && d.m_frame_id==no,"terminal");
                committed=age+1;
                if(!live)break;
            }
        }
        flush();std::fflush(runs);d.s_end=0;
        std::printf("frame=%u start=%llu accepted=%u emitted=%u input_end=%u first=%u last=%u done=%u commit=%u period=%llu raw_peak=%u rect_peak=%u longest=%u refined=%u usable=%u ccl_error=%u\n",
                    no,(unsigned long long)(start-zero),input,output,finish,first,last,done,committed,
                    (unsigned long long)(clk-start),d.raw_peak,d.rect_peak,longest,refines,usable,ccl_error);
        check(input==N && output==N && ccl==1 && obs==1 && finish && done && committed &&
              d.core_done==prev_done+1 && d.commits==prev_commit+1 && d.core_drops==prev_drop &&
              !d.active && usable>N/2 && refines>N/2 && !d.join_errors,"frame scoreboard");
        if(no==1)reference=frame;
        if(no>=4)check(frame==reference,"bit mismatch across bubble schedule or recovery");
        if(live) {
            char name[32];std::snprintf(name,sizeof(name),"frame%u.bin",no);
            FILE *raw=std::fopen(name,"wb");
            check(raw && std::fwrite(frame.data(),1,frame.size(),raw)==frame.size() &&
                  !std::fclose(raw),"binary output");
        }
    }
    check(!std::fclose(runs) && d.commits==6 && d.aborts==2 && d.core_drops==2 && d.faults==5,"counts");
    d.final();
    std::printf("PASS 3x54MHz, burst, dense, two negative controls, post-error recovery\n");
    return 0;
}
