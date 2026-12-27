// 54-MHz source / 125-MHz link. Verification only. External replay
// store is modeled by a stable, throttleable host vector, not real DDR3.
#include "Vtb_osh4_mix.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr int W=1280, H=720, N=W*H, PERIOD=1296000;
using DUT=Vtb_osh4_mix;
using Pixels=std::vector<uint64_t>;
static void check(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
#ifdef OSH4_HISTORY
#include "memory_model.hpp"
struct FaultExpected{};
#endif
static Pixels pixels(const std::string &file){
    std::ifstream src(file,std::ios::binary);
    Pixels words(N);
    src.read(reinterpret_cast<char*>(words.data()),8*N);
    check(src.gcount()==8*N && src.peek()==EOF,"bad synthetic image");
    for(auto &v:words)v&=0x00ffffffffffffffULL;
    return words;
}
struct Stream{
    DUT d;
    std::ofstream wire;
    Pixels snapshot;
    unsigned delayed=0,used=0,packets=0,min_gap=1000000,readout=0;
    uint64_t cc=0,tc=0,previous=0;
    bool writing=false;
    std::array<char,1402> packet;
#ifdef OSH4_HISTORY
    Memory memory;
    Stream(int inject):wire(inject ? "negative.gmii" : "burst.gmii",std::ios::binary),
                       snapshot(pixels("frame1.bin")){
        memory.inject=inject;
        d.clk=d.tx=d.live_valid=d.live_commit=d.arm=0;d.cal_done=1;
#else
    Stream():wire("mix.gmii",std::ios::binary),snapshot(pixels("frame1.bin")){
        d.clk=d.tx=d.live_valid=d.hist_valid=d.live_commit=d.hist_commit=0;
#endif
        d.rst=1;
        for(int i=0;i<10;i++)cycle();
        d.rst=0;
        for(int i=0;i<20;i++)cycle();
#ifdef OSH4_HISTORY
        d.arm=1;cycle();d.arm=0;
#endif
    }
    ~Stream(){d.final();}
    void mac(){
        d.tx=1;d.eval();
        if(d.tx_en){
            if(!used){
                auto gap=tc-previous;
                if(previous){
                    check(gap>=1414,"short interframe gap");
                    if(gap<min_gap)min_gap=gap;
                }
                previous=tc;
            }
            check(used<packet.size(),"oversized datagram");
            packet[used++]=char(d.octet);
        }else if(used){
            check(used==packet.size(),"cut datagram");
            wire.write(packet.data(),packet.size());used=0;packets++;
        }
        d.tx=0;d.eval();tc++;
    }
    void cycle(){
        while(tc*108<=cc*250+1)mac();
#ifdef OSH4_HISTORY
        memory.drive(d,cc);
        if(memory.inject==1 && cc>25000)d.cal_done=0;
        if(memory.inject==4 && d.live_valid && d.live_sof)d.live_eol=1;
        if(!d.hist_ready)delayed++;
#else
        if(writing){
            d.hist_valid=(readout<N);
            if(d.hist_valid){
                d.hist_pixel=snapshot[readout];d.hist_sof=(readout==0);d.hist_eol=(readout%W==W-1);
                if(d.hist_ready)readout++;
                else delayed++;
            }else if(d.hist_complete)d.hist_commit=1;
        }
#endif
        check(!d.bad,"unexpected queue or arbitration fault");
        check(!d.live_valid || d.live_ready,"live blockage");
        check(!d.live_commit || d.live_complete,"incomplete live raster");
        d.clk=1;d.eval();
#ifdef OSH4_HISTORY
        if(d.history_fault){
            check(memory.inject!=0 && d.history_fault==memory.inject && !d.hist_commits,
                  "incorrect memory abort");
            std::cout<<"REJECT "<<memory.inject<<" "<<cc<<" "<<memory.writes<<" "
                     <<memory.fences<<" "<<memory.reads<<"\n";
            throw FaultExpected{};
        }
#else
        if(d.hist_commit){d.hist_commit=0;writing=false;}
#endif
        d.clk=0;d.eval();cc++;
    }
    void simulate(unsigned frames,bool core){
        std::vector<Pixels> pix;
        std::vector<std::vector<int>> schedule(3,std::vector<int>(PERIOD,-1));
        std::ifstream runs("mix-runs.csv");
        std::string row;
        while(std::getline(runs,row)){
            std::istringstream parser(row);
            unsigned index,age,n,first;
            check(bool(parser>>index>>age>>n>>first) && index<3 && age+n<PERIOD && first+n<=N,
                  "bad mixed schedule");
            for(unsigned i=0;i<n;i++)schedule[index][age+i]=int(first+i);
        }
        for(int i=0;i<3;i++)
            pix.push_back(core ? pixels("core-frame"+std::to_string(i+1)+".bin") : snapshot);
        writing=true;
        for(unsigned f=0;f<frames;f++){
            d.live_id=10+f;d.live_tick=4297667296ULL+uint64_t(f)*648000;d.live_age=647136;
            auto &active=schedule[f%3];auto &data=pix[f%3];
            for(int t=0;t<PERIOD;t++){
                int index=active[t];
                d.live_valid=(index>=0);
                d.live_commit=(t==1294273);
                if(index>=0){
                    d.live_sof=(index==0);d.live_eol=(index%W==W-1);d.live_pixel=data[index];
                }
                cycle();
            }
            std::cout<<"FRAME "<<d.live_id<<" "<<d.live_commits<<" "<<d.live_packets<<" "
                     <<d.hist_packets<<" "<<unsigned(d.live_peak)<<" "<<unsigned(d.hist_peak)<<std::endl;
            check(d.live_packets==1800*(f+1) && d.live_commits==f+1,"LIVE missed the frame boundary");
#ifdef OSH4_HISTORY
            check(d.captured==std::min(f+1,8u),"capture not sealed at frame boundary");
            if(f<7)check(d.hist_packets==0,"read before eight frames sealed");
            if(f>=8)check(d.hist_packets>=std::min(40320u,192*(f-7)),"replay missed a quota");
#else
            check(d.hist_packets==std::min(5040u,192*(f+1)),"STILL missed packet slots");
#endif
        }
#ifdef OSH4_HISTORY
        check(!memory.inject,"missing memory fault");
        if(frames==218){
            check(memory.reads==Memory::count && memory.writes==Memory::count &&
                  d.hist_packets==40320 && d.hist_commits==8 && d.replayed==8 &&
                  packets==d.live_packets+d.hist_packets && !d.bad && !used && wire.good(),
                  "undrained replay batch");
        }
        std::cout<<"MEMORY "<<memory.writes<<" "<<memory.fences<<" "<<memory.reads<<" "
                 <<unsigned(d.peak_writes)<<"\n";
#else
        check(!used && !d.bad && packets==d.live_packets+d.hist_packets && wire.good(),"mixed TX drain");
        if(frames>=27)check(readout==N && d.hist_commits==1,"missing STILL terminal");
#endif
        std::cout<<"TOTAL "<<frames<<" "<<d.live_packets<<" "<<d.hist_packets<<" "
                 <<d.hist_commits<<" "<<packets<<" "<<unsigned(d.live_peak)<<" "
                 <<unsigned(d.hist_peak)<<" "<<min_gap<<" "<<delayed<<"\n";
    }
};

int main(int argc,char **argv){
    try{
#ifdef OSH4_HISTORY
        check(argc==4,"expected number of frames, input mode and fault code");
        Stream s(std::stoi(argv[3]));
#else
        check(argc==3,"expected number of frames and input mode");
        Stream s;
#endif
        s.simulate(unsigned(std::stoi(argv[1])),std::string(argv[2])=="core");
        return 0;
#ifdef OSH4_HISTORY
    }catch(const FaultExpected&){
        return 0;
#endif
    }catch(const std::exception &e){
        std::cerr<<e.what()<<"\n";return 1;
    }
}
