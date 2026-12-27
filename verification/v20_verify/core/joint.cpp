// Four digital clocks. Y8, YUYV or RGB565, no PDS macro replacements or frame RAM.
#include "Vhd_timing_v20.h"
#include "Vhd_timing_v20___024root.h"
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace {
using Model=Vhd_timing_v20;
using T=unsigned long long;
constexpr unsigned W=1280,H=720,N=W*H,VTS=750;
#if defined(Y8)
constexpr unsigned HTS=1892,OFFSET=228;
constexpr T CORE=37000,CAM=33750,MAC=15984,PERIOD=HTS*VTS*CAM;
static_assert(CORE*54000000ull==MAC*125000000ull && CAM*59200000ull==CORE*54000000ull);
constexpr bool warp=true;
#elif defined(TAIL)
// Within the independent sensor servo's tracking envelope. The last active
// row immediately precedes VSYNC and the two eyes differ by 0.744 lines.
constexpr unsigned HTS=3024,OFFSET=2250;
constexpr T CORE=98500,CAM=56250,MAC=42552,PERIOD=HTS*VTS*CAM;
static_assert(CORE*54000000ull==MAC*125000000ull && CAM*94560000ull==CORE*54000000ull);
constexpr bool warp=true;
#elif defined(CAL30)
constexpr unsigned HTS=3784,OFFSET=333;
constexpr T CORE=2000,CAM=1250,MAC=864,PERIOD=HTS*VTS*CAM;
static_assert(CORE*54000000ull==MAC*125000000ull && CAM*86400000ull==CORE*54000000ull);
constexpr bool warp=true;
#elif defined(WARP32)
constexpr unsigned HTS=3024,OFFSET=364;
constexpr T CORE=59000,CAM=33750,MAC=25488,PERIOD=HTS*VTS*CAM;
static_assert(CORE*54000000ull==MAC*125000000ull && CAM*94400000ull==CORE*54000000ull);
constexpr bool warp=true;
#else
constexpr unsigned HTS=3024,OFFSET=364;
constexpr T CORE=1750,CAM=1000,MAC=756,PERIOD=HTS*VTS*CAM;
static_assert(CORE*54000000ull==MAC*125000000ull && CAM*94500000ull==CORE*54000000ull);
constexpr bool warp=false;
#endif
#ifdef PROBE
constexpr unsigned FRAMES=2,BAD_FRAME=1;
#else
constexpr unsigned FRAMES=5,BAD_FRAME=4;
#endif
#if defined(TAIL)
constexpr unsigned TOP=30,SHORT=719;
#elif defined(Y8)
constexpr unsigned TOP=8,SHORT=719;
#else
constexpr unsigned TOP=8,SHORT=90;
#endif
T now=0;

void need(bool ok,const char *what) {
    if(!ok){
        std::fprintf(stderr,"FAIL core=%.3f %s\n",double(now)/CORE,what);std::exit(1);
    }
}
void boot(Model &d) {
    auto tick=[&](){
        d.clk=d.tx=d.pclk_a=d.pclk_b=0;d.eval();
        d.clk=d.tx=d.pclk_a=d.pclk_b=1;d.eval();
    };
    d.reset=1;d.enable=0;d.link=1;d.tx_pause=0;d.select=0;
    d.vs_a=d.vs_b=d.href_a=d.href_b=d.a=d.b=0;
    d.lut_v=d.lut_sop=d.lut_eop=d.lut_byte=0;
    for(int i=0;i<8;++i)tick();
    d.reset=0;
    for(int i=0;i<10;++i)tick();
    need(!d.installed && !d.grid_error,"preboot");
    std::vector<uint8_t> grid;
    for(unsigned y=0;y<=H/16;y++)for(unsigned x=0;x<=W/16;x++){
        unsigned sy=warp ? 176+248*y : y*256;
        grid.insert(grid.end(),{0,uint8_t(x),uint8_t(sy),uint8_t(sy>>8),
                                16,uint8_t(x),uint8_t(sy),uint8_t(sy>>8)});
    }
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
            d.lut_v=1;d.lut_sop=i==0;d.lut_eop=i+1==packet.size();d.lut_byte=packet[i];tick();
        }
        d.lut_v=d.lut_sop=d.lut_eop=d.lut_byte=0;
        for(unsigned i=0;!d.lut_ack && i<2200;++i)tick();
        need(d.lut_ack && !d.grid_error,"LUT ACK");
        ++chunks;tick();
    }
    for(int i=0;i<5000 && !d.installed;++i)tick();
    need(chunks==30 && d.installed && !d.grid_error,"grid install");
    d.clk=d.tx=d.pclk_a=d.pclk_b=0;d.enable=1;d.eval();
    std::puts(warp ? "GRID synthetic=1 id=7f200021 crc=3fdd0e2f right_x_plus_one=1 warp32=1" :
                     "GRID synthetic=1 id=7f200020 crc=16742aa7 right_x_plus_one=1");
}
#ifdef PLANE_TEST
// Four independent slanted depth planes. Evaluate each eye on a smooth
// world texture; never obtain a right pixel by shifting an integer bitmap.
// The nominal optics merely set test distances, not a real calibration.
uint8_t panels[3][2][H][W];
double noise(int x,int y,unsigned salt) {
    auto t=uint32_t(x)*2654435761u ^ uint32_t(y)*2246822519u ^ salt;
    t^=t>>16;t*=0x7feb352d;t^=t>>15;t*=0x846ca68b;t^=t>>16;
    return (int(t & 65535)-32767.5)/32767.5;
}
double world(double u,double v,double pitch,unsigned code) {
    u=u/pitch+.317;v=v/pitch+.611;
    int x=int(std::floor(u)),y=int(std::floor(v));
    auto hermite=[](double a){return a*a*(3-2*a);};
    double a=hermite(u-x),b=hermite(v-y);
    double top=(1-a)*noise(x,y,code)+a*noise(x+1,y,code);
    double bot=(1-a)*noise(x,y+1,code)+a*noise(x+1,y+1,code);
    return (1-b)*top+b*bot;
}
void prepare_panels() {
    constexpr double fb=1172.*30.4, slope=.00095;
    constexpr unsigned ranges[4]={500,1000,2000,3000};
    for(unsigned i=0;i<3;++i) for(unsigned eye=0;eye<2;++eye)
    for(unsigned y=0;y<H;++y) for(unsigned x=0;x<W;++x) {
        double d0=fb/ranges[y/180];
        double u=eye ? (x-1.+d0-slope*640)/(1.-slope) : double(x);
        double v=y+(eye && i==2 ? .20 : 0.);
        unsigned seed=0x289afa05u*(y/180+1);
        double t=53.*world(u,v,2.3,seed)+36.*world(u,v,4.8,seed+1)+
                 23.*world(u,v,10.7,seed+2);
        double value=128.+(u<960. ? t : .05*t);
        if(i) {
            if(eye)value=.87*value+7.;
            value+=2.5*noise(x,y,seed+15+i*2+eye);
        }
        panels[i][eye][y][x]=uint8_t(std::clamp(value+0.5,20.,235.));
    }
    std::puts("PANELS fb=35628.8 slope=0.00095 500/1000/2000/3000 synthetic=1");
}
#endif
uint8_t texture(unsigned frame,unsigned eye,unsigned x,unsigned y) {
#ifdef PLANE_TEST
    return panels[frame==1 || frame==5 ? 0 : frame==2 ? 1 : 2][eye][y][x];
#else
    if(eye) {
        const unsigned shift=((x>=351 && x<791 && y>=180 && y<550) ? 45 : 11)+frame;
        x=std::min(W-1,x+shift-1);
    }
    uint32_t t=(x+1)*2654435761u ^ (y+frame*41)*2246822519u;
    t^=t>>16;t*=0x7feb352d;t^=t>>15;
    return uint8_t((t%216)+20);
#endif
}
uint16_t rgb(unsigned frame,unsigned eye,unsigned x,unsigned y) {
    unsigned v=texture(frame,eye,x,y);
    return uint16_t(((v+15)>>3)<<11 | (v>>2)<<5 | ((v-19)>>3));
}
uint8_t light(unsigned frame,unsigned eye,unsigned x,unsigned y) {
#ifdef RGB565
    const unsigned p=rgb(frame,eye,x,y),r=p>>11,g=p>>5&63,b=p&31;
    return ((r*8+r/4)+2*(g*4+g/16)+(b*8+b/4))/4;
#else
    return texture(frame,eye,x,y);
#endif
}
uint8_t calibrated(unsigned frame,unsigned eye,unsigned x,unsigned y) {
    // Q4 round-to-nearest of y'=11+31*y/32. The raw pair is independent
    // of this delayed corrected pair even when source rows wrap in RAM.
    const unsigned sy=warp ? 176+16*y-y/2 : y*16;
    const unsigned top=sy/16,a=sy%16;
    x+=eye;
    if(x>=W-1||top>=H-1)return 0;
    return ((16-a)*light(frame,eye,x,top)+a*light(frame,eye,x,top+1)+8)>>4;
}
void camera(Model &d,bool right,unsigned position) {
    unsigned frame=position/(HTS*VTS)+1;
    unsigned row=position/HTS%VTS,byte=position%HTS;
    unsigned y=row-TOP,h=byte-128;
    // Shorten a noninitial right row. No subsequent marker or packet may
    // make the truncated frame eligible for display or metrology.
    unsigned end=W-(frame==BAD_FRAME && right && y==SHORT);
#ifndef Y8
    end*=2;
#endif
    bool active=frame<=FRAMES && y<H && h<end;
#if defined(Y8)
    uint8_t data=!active ? 0 : texture(frame,right,h,y);
#elif defined(RGB565)
    uint8_t data=!active ? 0 : rgb(frame,right,h/2,y)>>((h&1) ? 0 : 8);
#else
    uint8_t data=!active ? 0 : (h&1) ? uint8_t(29*(y+h)+frame) : light(frame,right,h/2,y);
#endif
    if(right){d.vs_b=row<2;d.href_b=active;d.b=data;}
    else {d.vs_a=row<2;d.href_a=active;d.a=data;}
}
#define DEPTH(name) d.rootp->hd_timing_v20__DOT__depth__DOT__##name
#define ZNCC(name) d.rootp->hd_timing_v20__DOT__depth__DOT__vision__DOT__gen_zncc_v6__DOT__u_zncc__DOT__##name
#define SOURCE(name) d.rootp->hd_timing_v20__DOT__ingress_pair__DOT__##name
struct Sim {
    unsigned terminal=0,aborted=0,rx=0,px=0,bytes=0,packets=0;
    unsigned age=0,first=0,final=0,out=0;
    T last_wire=0;
    FILE *image=std::fopen("pixels.bin","wb");
    FILE *wire=std::fopen("wire.bin","wb");
    FILE *clock=std::fopen("packets.csv","wb");
    std::array<uint8_t,1402> buffer={};
    void cycle(Model &d) {
        ++age;
        if(d.overflow)std::fprintf(stderr,"DVP FULL mask=%u accepted=%u emitted=%u\n",
                                   unsigned(d.overflow),rx,px);
        need(!d.grid_error && !d.overflow,"grid or DVP FIFO overflow");
        unsigned seq=terminal+aborted+1;
        if(d.ingress){
            if(!rx)std::printf("BEGIN frame=%u core=%u\n",seq,age);
            need(seq<=FRAMES && rx<N,"unexpected ingress");
            ++rx;
        }
        if(d.emitted) {
            need(DEPTH(m_frame_id)==seq && px<N,"pixel identity");
            if(!px)first=age;
            final=age;
            const unsigned x=px%W,y=px/W;
            uint16_t pair=DEPTH(raw);
            uint8_t raw_l=light(seq,0,x,y),raw_r=light(seq,1,x,y);
            uint8_t rect_l=calibrated(seq,0,x,y),rect_r=calibrated(seq,1,x,y);
            need(uint8_t(pair)==raw_l && uint8_t(pair>>8)==raw_r,"raw order/row wrap");
            if(ZNCC(out_luma)!=rect_l || ZNCC(out_right_luma)!=rect_r) {
                std::printf("row=%u x=%u expected=%u/%u actual=%u/%u\n",y,x,rect_l,rect_r,
                            unsigned(ZNCC(out_luma)),unsigned(ZNCC(out_right_luma)));
                need(false,"rectified pair");
            }
            uint16_t q=ZNCC(out_disp_q6);
            uint8_t conf=ZNCC(out_conf);
            uint8_t pixel[8]={uint8_t(seq),raw_l,raw_r,rect_l,rect_r,uint8_t(q),uint8_t(q>>8),conf};
            need(std::fwrite(pixel,8,1,image)==1,"pixel file");
            ++px;++out;
        }
        if(d.returned || d.rejected) {
            std::printf("END frame=%u core=%u ingress=%u emitted=%u first=%u last=%u commit=%u reject=%u "
                        "slot_peak=%u ingress_err=%u depth_err=%u dt=%d line=%u latency=%u "
                        "raw_peak=%u timestamp=%llu\n",
                        seq,age,rx,px,first,final,unsigned(d.returned),unsigned(d.rejected),
                        unsigned(d.rootp->hd_timing_v20__DOT__stream__DOT__peak_slots),
                        unsigned(SOURCE(faults)),unsigned(DEPTH(faults)),
                        int32_t(DEPTH(m_dt_cyc)),unsigned(DEPTH(m_line_l)),DEPTH(m_commit_ticks),
                        unsigned(DEPTH(raw_peak)),static_cast<T>(DEPTH(m_timestamp)));
            if(seq==BAD_FRAME) {
                need(d.rejected && !d.returned && rx>0 && rx<N && px>0 && px<N,"torn frame");
                ++aborted;
            } else {
                need(!d.rejected && d.returned && rx==N && px==N,"missing frame or premature commit");
                ++terminal;
            }
            px=rx=first=final=0;
        }
    }
    void tx(Model &d) {
        if(d.tx_en) {
            if(!bytes) {
                if(last_wire)need(now-last_wire>=13*MAC,"interpacket gap");
                std::fprintf(clock,"%u,%llu\n",packets,now);
            }
            need(bytes<buffer.size(),"oversize packet");
            buffer[bytes++]=d.octet;
            last_wire=now;
        } else if(bytes) {
            need(bytes==buffer.size() && std::fwrite(buffer.data(),bytes,1,wire)==1,"MAC size");
            ++packets;bytes=0;
        }
    }
    void finish(Model &d) {
        need(!bytes && std::fclose(image)==0 && std::fclose(wire)==0 && std::fclose(clock)==0,"close files");
        need(!rx && !px && terminal==FRAMES-1 && aborted==1 && packets>terminal*1800,
             "missing negative or recovery");
        need(SOURCE(issued)==terminal && SOURCE(broken)==aborted && !SOURCE(refused) &&
             SOURCE(faults)==8 && DEPTH(faults)==2,"unexpected source or core fault");
        std::printf("PASS frames=%u rejects=%u packets=%u pixels=%u\n",terminal,aborted,packets,out);
    }
};
} // namespace

double sc_time_stamp() { return 0; }
int main(int argc,char **argv) {
    VerilatedContext context;context.threads(1);context.commandArgs(argc,argv);
    Model d(&context);
    std::setvbuf(stdout,nullptr,_IONBF,0);
#ifdef PLANE_TEST
    prepare_panels();
#endif
    boot(d);
    Sim s;
    need(s.image && s.wire && s.clock,"opening outputs");
    std::fprintf(s.clock,"packet,master_tick\n");
    T core=0,left=13,right=OFFSET*CAM+71,gmii=103;
    unsigned a=0,b=0;
    // Camera data is already stable at each sampling edge. Each clock
    // advances independently, with an exact rational frequency ratio.
    while(now < FRAMES*PERIOD+CORE*(TOP==30 ? 52000 : 14000)) {
        now=std::min(std::min(left,right),std::min(core,gmii));
        if(now==core) {
            if(!d.clk)s.cycle(d);
            d.clk=!d.clk;core+=CORE/2;
        }
        if(now==gmii) {
            if(!d.tx)s.tx(d);
            d.tx=!d.tx;gmii+=MAC/2;
        }
        if(now==left) {
            if(!d.pclk_a)camera(d,false,a++);
            d.pclk_a=!d.pclk_a;left+=CAM/2;
        }
        if(now==right) {
            if(!d.pclk_b)camera(d,true,b++);
            d.pclk_b=!d.pclk_b;right+=CAM/2;
        }
        d.eval();
    }
    s.finish(d);d.final();return 0;
}
