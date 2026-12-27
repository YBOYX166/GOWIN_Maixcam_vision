// Offline under Verilator. No sockets, serial devices or encrypted IP source.
// Model the Pango simplified AXI boundary, including gaps and ID/last.
#if defined(DEPTH)
#include "Vcombo_depth.h"
using Dut=Vcombo_depth;
#elif defined(MIX)
#include "Vosh4_transport_v20.h"
using Dut=Vosh4_transport_v20;
#else
#include "Vosh4_pipeline_v20.h"
using Dut=Vosh4_pipeline_v20;
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr unsigned N=1280*720, BEATS=N/4, BLOCKS=BEATS/16, PERIOD=1296000;
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
using Beat=std::array<uint32_t,8>;
struct Controller{
    std::vector<Beat> mem=std::vector<Beat>(1<<21);
    unsigned picks=0x11223344,slot=0,stall=0;
    unsigned writes=0,reads=0,w=0,r=0,left=0;
    bool writing=false,armed=false;
    unsigned phase=0;
    bool rising(){
        phase+=1247;
        if(phase<1250)return false;
        phase-=1250;return true;
    }
    void begin(Dut&d,bool damage){
        d.axi_awready=d.axi_arready=d.axi_wready=d.axi_rvalid=0;
        d.axi_rlast=d.axi_wusero_last=0;
        d.axi_rid=2;d.axi_wusero_id=1;
        if(d.drst){left=0;stall=0;return;}
        picks^=picks<<13;picks^=picks>>17;picks^=picks<<5;
        if(stall){stall--;return;}
        if(left){
            if(!(picks&7))return;
            if(writing){
                d.axi_wready=1;d.axi_wusero_last=left==1;
                check(d.axi_wstrb==UINT32_MAX,"masked beat");
                std::memcpy(mem[slot].data(),d.axi_wdata.data(),32);w++;
            }else{
                d.axi_rvalid=1;d.axi_rlast=left==1;
                std::memcpy(d.axi_rdata.data(),mem[slot].data(),32);
                if(damage && reads==25 && left==11)d.axi_rdata[1]^=1;
                r++;
            }
            slot++;left--;return;
        }
        if(!(d.axi_awvalid || d.axi_arvalid) || picks%5==0)return;
        writing=d.axi_awvalid;
        check(d.ddr_init_done && writing!=bool(d.axi_arvalid),"startup or overlap");
        check(d.axi_awuser_id==1 && d.axi_aruser_id==2 && d.axi_awlen==15 && d.axi_arlen==15,"AXI tag or length");
        unsigned addr=writing ? d.axi_awaddr : d.axi_araddr;
        unsigned n=writing ? writes++ : reads++;
        unsigned expected;
        if(n<16)expected=((n/2)<<18)+BEATS+16*(n%2);
        else if(!writing && n<24)expected=((n-16)<<18)+(BEATS-16); // final block fences
        else {
            unsigned pos=n-(writing ? 16 : 24);
            expected=((pos/BLOCKS)<<18)+16*(pos%BLOCKS);
        }
        check((addr>>24)==1 && !(addr&127),"bank or alignment");
        slot=(addr&0xffffff)>>3;
        check(slot==expected,"nonsequential slot");
        if(!writing && n>=16 && n<24)
            check(writes==16+(n-15)*BLOCKS,"early frame fence");
        if(!writing && n>=24)check(writes==16+8*BLOCKS,"early replay");
        d.axi_awready=writing;d.axi_arready=!writing;
        left=16;
        stall=writing ? (n%127==0 ? 400 : picks%11) : 4+picks%23;
    }
};

#ifndef DEPTH
struct Stream{
    Dut d;
    Controller dram;
    std::string test;
    std::ofstream wire,reply;
    uint64_t cycle=0,core=0,start=0,last=0,first=0,tail=0;
    unsigned used=0,packets=0,min_gap=UINT32_MAX;
    unsigned source=0,px=0,phase=137;
    unsigned rx=0,bit=0,rx_byte=0,serial=0;
    bool done=false;
    std::array<uint8_t,1402> pkt;
    std::vector<uint8_t> cmd;
#ifdef MIX
    std::vector<uint64_t> data=std::vector<uint64_t>(3*N);
    std::vector<int> schedule=std::vector<int>(PERIOD*3,-1);
    void load(){
        std::ifstream src("runs.csv");
        std::string row;std::getline(src,row);
        unsigned k=0;
        while(std::getline(src,row)){
            std::replace(row.begin(),row.end(),',',' ');
            std::istringstream line(row);unsigned f,t,n;
            check(bool(line>>f>>t>>n) && t+n<=PERIOD*3 && k+n<=3*N,"bad run");
            for(unsigned i=0;i<n;i++)schedule[t+i]=k++;
        }
        check(k==3*N,"missing schedule");
        for(int i=0;i<3;i++){
            std::ifstream file("frame"+std::to_string(i+1)+".bin",std::ios::binary);
            check(bool(file.read(reinterpret_cast<char*>(&data[i*N]),8*N)),"missing source frame");
        }
        d.m_session_id=0xda123456;d.m_cfg_epoch=1;d.m_calib_id=0x7f200020;
        d.m_dt_cyc=-104;d.m_line_l=d.m_line_r=864;d.m_swap=1;
        d.m_commit_ticks=647136;d.arm=0;
    }
    void drive(){
        d.m_valid=d.m_sof=d.m_eol=d.m_commit=d.m_abort=d.arm=0;
        if(core==6000){check(d.available,"recorder not ready");d.arm=1;}
        if(core<6100)return;
        const unsigned frame=source/PERIOD,t=source%PERIOD;
        int pos=schedule[source%(PERIOD*3)];
        d.m_frame_id=frame+1;d.m_timestamp=0xffff9000ULL+frame*648000ULL;
        d.m_commit=t==1294273;
        if(pos>=0){
            check(d.m_ready,"stalled LIVE");
            d.m_valid=1;d.m_sof=(pos%N)==0;d.m_eol=(pos%1280)==1279;
            d.m_pixel=data[pos]&0xffffffffffffffULL;
        }
        if(!t && frame){
            check(d.live_commits==frame && !d.live_rejects && d.live_packets==1800*frame,"missed LIVE deadline");
            if(test=="mix" && frame>8)
                check(d.hist_packets>=std::min((frame-8)*192,40320u),"missed replay quota");
            if(frame%20==0)std::cout<<"frame="<<frame<<" replay="<<d.hist_packets<<std::endl;
        }
        if(test=="isolate" && frame==10){
            std::cout<<"fault="<<unsigned(d.fault)<<" history="<<unsigned(d.history_fault)
                     <<" still="<<d.hist_packets<<"\n";
            check((d.fault&4) && !(d.fault&~36u) && d.history_fault==8 && !d.hist_packets,
                  "not isolated after CRC failure");
            done=true;
        }else if(test=="mix" && frame==218){
            check(d.done,"final wire not acknowledged");done=true;
        }
        source++;
    }
#else
    void load(){
        std::ifstream f("request.bin",std::ios::binary);
        cmd.assign(std::istreambuf_iterator<char>(f),std::istreambuf_iterator<char>());
        check(cmd.size()==(test=="warm" ? 80U : 32U),"request list");
        d.sensor_ok=1;d.uart_rx=1;
        d.lut_v=d.lut_sop=d.lut_eop=d.lut_byte=0;
        d.grid_sealed=d.grid_fault=d.grid_crc=d.grid_bytes=d.grid_acks=0;
    }
    void drive(){
        constexpr int wait=6000,div=469;
        if(core>=wait){
            unsigned tic=unsigned(core-wait)/div;
            unsigned k=tic/10,b=tic%10;
            if(k>=32)k=unsigned(cmd.size());
            if(test=="warm" && tail){
                tic=unsigned(core-tail)/div;
                if(tic/800<3 && tic%800<160){
                    k=32+(tic/800)*16+(tic%800)/10;
                    b=tic%10;
                }
            }
            d.uart_rx=(k>=cmd.size() || b==9 || (b && (cmd[k]>>(b-1)&1)));
            if(k<26)check(!d.busy && !d.session,"corrupt CRC armed camera");
        }
        if(d.rst){rx=bit=rx_byte=0;return;}
        if(!rx && !d.uart_tx){rx=div+div/2;bit=0;rx_byte=0;}
        else if(rx && !(--rx)){
            if(bit<8){rx_byte|=unsigned(d.uart_tx)<<bit++;rx=div;}
            else{check(d.uart_tx,"stop bit");reply.put(char(rx_byte));serial++;}
        }
    }
    void sensor(unsigned p,bool right){
        const bool y8=test=="y8";
        const unsigned stride=(test=="fast" ? 3024u : y8 ? 1892u : 3784u),period=stride*750;
        unsigned id=p/period+1,x=p%stride,y=(p%period)/stride;
        bool vs=y<3,href=y>=10 && y<730 && x>=20 && x<(y8 ? 1300u : 2580u);
        if(test=="short" && right && id==3 && y==95 && x>=2578)href=false;
        uint32_t val=0;
        if(href){
            val=(((y-10)*1280+((x-20)/(y8 ? 1 : 2)))*2654435761U) ^ (id*2246822519U) ^
                (right ? 0xb7218facU : 0x43be8c31U);
            val^=val>>16;
        }
        uint8_t sample=(y8 || (x&1)) ? val&255 : (val>>8)&255;
        if(right){d.vs_b=vs;d.href_b=href;d.b=sample;}
        else{d.vs_a=vs;d.href_a=href;d.a=sample;}
    }
#endif
    explicit Stream(const std::string&mode):test(mode),wire(mode+".gmii",std::ios::binary),
           reply(mode+".uart",std::ios::binary){
        d.rst=d.trst=d.drst=1;d.ddr_init_done=0;d.link=0;
        d.clk=d.tx=d.dclk=0;
#ifndef MIX
        d.pclk_a=d.pclk_b=0;d.vs_a=d.vs_b=d.href_a=d.href_b=0;
#endif
        load();
    }
    ~Stream(){d.final();}
    void observe(){
        if(d.tx_en){
            if(!used){
                if(last){
                    check(cycle-last>=1414,"interframe gap");min_gap=std::min(min_gap,unsigned(cycle-last));
                }else first=cycle;
                last=cycle;
            }
            check(used<pkt.size(),"giant frame");
            pkt[used++]=d.octet;
        }else if(used){
            check(used==pkt.size(),"short frame");
            wire.write(reinterpret_cast<char*>(pkt.data()),pkt.size());packets++;used=0;
        }
    }
    void run(){
        unsigned bus=0,other=501,pxb=0;
        unsigned shown=0;
        while(!done){
            check(cycle<700000000ULL,"deadline");
            d.rst=d.trst=d.drst=cycle<64;
            d.ddr_init_done=(cycle>=128);d.link=cycle>=150;
            bus+=540;
            bool step=bus>=1250;
            if(step){bus-=1250;drive();core++;}
            bool dram_step=dram.rising();
            if(dram_step)dram.begin(d,test=="isolate");
#ifndef MIX
            const bool fast=test=="fast";
            const unsigned lag=fast ? 2249 : test=="y8" ? 228 : 300;
            const unsigned pclk10=fast ? 944 : test=="y8" ? 592 : 864;
            phase+=pclk10;other+=pclk10;
            const unsigned camera_start=test=="warm" ? 2300 : 162000;
            if(phase>=1250){
                phase-=1250;
                if(core>camera_start && px<3784u*750u*11u)sensor(px++,false);
                d.pclk_a=1;
            }
            if(other>=1250){
                other-=1250;
                if(core>camera_start && pxb<3784u*750u*11u){
                    if(pxb>=lag)sensor(pxb-lag,true);
                    pxb++;
                }
                d.pclk_b=1;
            }
#endif
            d.clk=step;d.tx=1;d.dclk=dram_step;
            d.eval();
            observe();
            d.clk=d.tx=d.dclk=0;
#ifndef MIX
            d.pclk_a=d.pclk_b=0;
#endif
            d.eval();cycle++;
            if(cycle>128 && d.ddr_errors)throw std::runtime_error("bridge fault");
            if(step && d.captured!=shown){
                shown=d.captured;
                std::cout<<"cycle="<<cycle<<" captured="<<shown<<" replay="<<d.hist_packets<<std::endl;
            }
#ifndef MIX
            if(d.fault || d.history_fault){
                if(test!="short"){
                    std::cerr<<"failure t="<<cycle<<" armed="<<d.session<<" captured="<<int(d.captured)
                             <<" issues="<<d.issued<<" refused="<<d.refused<<" broken="<<d.broken
                             <<" history_fault="<<int(d.history_fault)<<" fault="<<int(d.fault)<<"\n";
                    throw std::runtime_error("unexpected capture fault");
                }
                check(!packets && !d.done && d.history_fault==6,"short frame leaked");
                done=true;
            }
            if(test=="warm"){
                if(d.done && !tail){
                    check(serial==44 && d.session==0xda123456 && !d.overflow &&
                          d.captured==8 && d.replayed==8 && d.hist_packets==40320 &&
                          d.write_blocks==16+8*BLOCKS && d.read_blocks==24+8*BLOCKS,"warm capture");
                    tail=core+1;
                }
                if(serial==176){
                    check(d.session==0xda123457 && d.busy && !d.done && !d.captured &&
                          !d.replayed && !d.hist_packets && packets==40320,"stale second arm");
                    done=true;
                }
            }else if(d.done){
                std::cout<<"reply="<<serial<<" session="<<d.session<<" overflow="<<unsigned(d.overflow)<<std::endl;
                check((test=="raw" || test=="fast" || test=="y8") && serial==44 && d.session==0xda123456 && !d.overflow,
                      "bad request or row capture");
                done=true;
            }
            check(cycle<130000000ULL,"RAW did not drain");
#endif
        }
        if(test=="raw" || test=="fast" || test=="mix" || test=="y8"){
            check(!d.fault && !d.history_fault && d.captured==8 && d.replayed==8 &&
                  d.hist_packets==40320 && packets==d.live_packets+40320 && !used && wire.good(),
                  "incomplete batch");
            check(d.write_blocks==16+8*BLOCKS && dram.writes==d.write_blocks &&
                  d.read_blocks==24+8*BLOCKS && dram.reads==d.read_blocks &&
                  dram.w==d.write_blocks*16 && dram.r==d.read_blocks*16,"wrong DDR workload");
        }
        std::cout<<"PASS "<<test<<" clocks="<<cycle<<" first="<<first<<" last="<<last
                 <<" gap="<<min_gap<<" packets="<<packets<<" live="<<d.live_packets
                 <<" still="<<d.hist_packets<<" writes="<<d.write_blocks<<" reads="<<d.read_blocks
                 <<" peak_hist="<<unsigned(d.hist_peak)<<" peak_live="<<unsigned(d.live_peak)
                 <<" peak_writes="<<unsigned(d.peak_writes)<<" peak_blocks="<<unsigned(d.peak_blocks)
                 <<" injected_fault="<<unsigned(d.history_fault)<<std::endl;
    }
};
int main(int argc,char**argv){
    try{
        check(argc==2,"test name");
        Stream s(argv[1]);s.run();
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}
}
#endif
