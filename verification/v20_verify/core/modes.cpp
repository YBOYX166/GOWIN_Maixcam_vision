// Standalone ingress, actual three format parameters. No simulated optics.
#include "Vhd_ingress_v20.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace {
using Model=Vhd_ingress_v20;
using T=unsigned long long;
constexpr unsigned W=1280,H=720,N=W*H;
constexpr unsigned MHz=1000000, CORE=54*MHz;
constexpr unsigned F=FORMAT, BPP=F==0 ? 1 : 2;
constexpr unsigned FRAMES=5;
constexpr bool SWAPPED=SWAP!=0;
constexpr unsigned ID=0x27545214;
T cycle=0;
void require(bool cond,const char *why) {
    if(!cond) {
        std::fprintf(stderr,"FAIL cycle=%llu %s\n",cycle,why);
        std::exit(1);
    }
}
uint16_t word(unsigned eye,unsigned frame,unsigned y,unsigned x) {
    return uint16_t((eye*0x4293+frame*0x7151+y*0x1bc9+x*0x295d)^((x>>4)*137));
}
uint8_t luma(unsigned eye,unsigned frame,unsigned n) {
    uint16_t p=word(eye,frame,n/W,n%W);
    if(F==0)return uint8_t(p);
    if(F==2)return uint8_t(p>>8);
    unsigned r=p>>11,g=p>>5&63,b=p&31;
    return ((r*8+r/4)+2*(g*4+g/16)+(b*8+b/4))/4;
}
struct Profile {
    unsigned pclk,width,rows;
    T clk_step()const{return pclk/std::gcd(CORE,pclk)*100u;}
    T cam_step()const{return CORE/std::gcd(CORE,pclk)*100u;}
    unsigned size()const{return width*rows;}
    unsigned skew(unsigned frame)const{return frame==2 ? width+width/3 : width/6;}
    void camera(Model &d,unsigned eye,unsigned pos)const {
        unsigned frame=pos/size()+1,index=pos%size();
        unsigned skew_now=eye ? skew(frame) : 0;
        bool on=index>=skew_now;
        unsigned row=(index-skew_now)/width,h=(index-skew_now)%width-128,y=row-8;
        bool active=on && frame<=FRAMES && y<H && h<W*BPP;
        uint16_t val=word(eye,frame,y,h/BPP);
        uint8_t bus=active ? F && !(h&1) ? val>>8 : val : 0;
        if(eye){d.vs_b=on && row<2;d.href_b=active;d.b=bus;}
        else {d.vs_a=on && row<2;d.href_a=active;d.a=bus;}
    }
};

void run(const Profile &p,VerilatedContext &context) {
    Model d(&context);
    d.rst=1;d.enable=1;d.session_id=ID;d.core_abort=0;
    d.vs_a=d.vs_b=d.href_a=d.href_b=d.a=d.b=0;
    d.s_ready=1;
    for(int i=0;i<16;++i){
        d.clk=d.pclk_a=d.pclk_b=0;d.eval();
        d.clk=d.pclk_a=d.pclk_b=1;d.eval();
        if(i==7)d.rst=0;
    }
    d.clk=d.pclk_a=d.pclk_b=0;d.eval();
    unsigned pa=0,pb=0,px=0,good=0,aborts=0,held=0,window=0,waiting=0,latched=0;
    unsigned last_table=0;
    bool slipped=false;
    T ta=13,tb=29,tc=0,now=0;cycle=0;
    const T stop=(T(FRAMES)*p.size()+5*p.width)*p.cam_step();
    while(now<stop) {
        now=std::min(tc,std::min(ta,tb));
        if(now==tc) {
            if(!d.clk) {
                ++cycle;
                if(d.s_valid) {
                    unsigned seq=d.s_frame_id;
                    require((seq==1||seq==3||seq==4||seq==5)&&px<N,"excluded exposure leaked");
                    require(d.s_line_l && d.s_line_r && d.s_session_id==ID && d.s_timestamp,
                            "descriptor lost");
                    const double line=p.width*double(CORE/2)/p.pclk;
                    require(std::abs(d.s_line_l-line)<=1 && std::abs(d.s_line_r-line)<=1,
                            "line period");
                    const double dt=(SWAPPED ? 1. : -1.)*p.skew(seq)*double(CORE/2)/p.pclk;
                    require(std::abs(int32_t(d.s_dt_cyc)-dt)<=1 && unsigned(d.s_swap)==SWAPPED,
                            "skew, order");
                    require(d.s_sof==!px && d.s_eol==(px%W==W-1),"SOF/EOL order");
                    require(d.s_raw_l==luma(SWAPPED,seq,px) && d.s_raw_r==luma(!SWAPPED,seq,px),
                            "wrong pixel, byte or row ownership");
                    if(!px)latched=seq;
                    require(latched==seq,"mixed exposures");
                    if(d.s_ready)++px;else ++waiting;
                }
                if(d.s_end) {
                    require(!d.s_cancel && px==N && latched==(good==0?1u:good==1?3u:5u),"commit count");
                    ++good;px=0;last_table=d.s_line_l;
                }
                if(d.s_cancel) {
                    require(latched==4 && 0<px && px<N,"overflow committed or stray cancel");
                    ++aborts;px=0;
                }
            } else {
                // One 2k-cycle DDR read slip must be absorbed. A second,
                // 16-line stall exceeds capacity and must cancel the frame.
                if(!slipped && d.s_frame_id==1 && px>W*32){held=2100;slipped=true;}
                if(!window && d.s_frame_id==4 && px>W*32) {
                    held=unsigned(p.width*double(CORE)/p.pclk*16);
                    window=1;
                }
                d.s_ready=held==0 && cycle%7!=0;
                if(held)--held;
            }
            d.clk=!d.clk;tc+=p.clk_step()/2;
        }
        if(now==ta) {
            if(!d.pclk_a)p.camera(d,0,pa++);
            d.pclk_a=!d.pclk_a;ta+=p.cam_step()/2;
        }
        if(now==tb) {
            if(!d.pclk_b)p.camera(d,1,pb++);
            d.pclk_b=!d.pclk_b;tb+=p.cam_step()/2;
        }
        d.eval();
    }
    std::printf("FMT=%u swap=%d PCLK=%u clocks=%u rows=%u FPS=%.6f period27=%u "
                "good=%u abort=%u refused=%u issued=%u broken=%u faults=%u overflow=%u "
                "stall=%u\n",F,int(SWAPPED),p.pclk,p.width,p.rows,double(p.pclk)/p.size(),last_table,
                good,aborts,d.refused,d.issued,d.broken,unsigned(d.faults),unsigned(d.overflow),waiting);
    require(good==3 && aborts==1 && !px && d.issued==3 && d.refused==1 &&
            d.broken==1 && d.overflow==3 && d.faults==8 && !d.unpaired && waiting>2100,
            "normal / overskew / recovery / overflow / recovery");
    d.final();
}
}
double sc_time_stamp(){return 0;}
int main(int argc,char** argv) {
    VerilatedContext context;context.threads(1);context.commandArgs(argc,argv);
    if(F==0)run({59200000,1892,740},context);
    else if(F==1) {
        run({84000000,3784,740},context);
        run({94400000,3784,740},context);
    } else run({94400000,3024,750},context);
    std::puts("PASS ingress");
}
