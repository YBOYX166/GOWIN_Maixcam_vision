// Full-counter digital pin model. Two independent SCCB slaves, no force.
// A VTS launch changes the following VSYNC interval by one HREF per step.
#include "Vtb_hd_sensor_pins_v20.h"
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <numeric>

namespace {
using T=unsigned long long;
using Model=Vtb_hd_sensor_pins_v20;
constexpr unsigned CORE=27000000, PCLK=MODE==3 ? 59200000 : MODE==0 ? 86400000 : 94400000;
constexpr unsigned BYTES=MODE==3 ? 1 : 2;
constexpr unsigned TOTAL=(MODE==2 ? 1512 : 1892)*BYTES;
// A displacement greater than half the exposure period must select the
// adjacent pair instead of waiting forever on the wrong pair.
constexpr unsigned DISPLACEMENT=MODE==0 ? 420 : 110;
constexpr T SYS=200ull*PCLK/std::gcd(CORE,PCLK);
constexpr T DVP=T(200)*CORE/std::gcd(CORE,PCLK);
constexpr T PERIOD=TOTAL*750*DVP;
static_assert(SYS*CORE==DVP*PCLK);
T stamp=0;
unsigned age=0,status=0;
void need(bool ok,const char* why) {
    if(!ok) {
        std::fprintf(stderr,"FAIL tick=%u status=%08x %s\n",age,status,why);
        std::exit(1);
    }
}
struct Camera {
    std::array<uint8_t,65536> mem={},buf={};
    bool awake=false,hold=false,pending=false,closed=false;
    unsigned writes=0,reads=0,updates=0,restores=0;
    unsigned launches=0;
    bool cprev=true,dprev=true,pull=false,rd=false;
    unsigned bit=0,pos=0,rx=0,tx=0,reg=0;
    unsigned frame=0,offset=0,fsize=0,bad_frame=0;
    T edge=0;
    Camera() {reset();}
    void reset() {
        mem[0x300a]=0x56;mem[0x300b]=0x40;
        mem[0x3036]=0x69;mem[0x3037]=0x03;mem[0x3103]=0;
        mem[0x3500]=1;mem[0x3501]=0xaa;mem[0x3502]=0x00;
        mem[0x350a]=1;mem[0x350b]=0xfc;
    }
    unsigned pair(unsigned index)const{return mem[index]*256+mem[index+1];}
    void write(unsigned sub,unsigned value) {
        ++writes;
        if(sub==0x3212) {
            if(value==0) {
                need(!hold && !pending && !closed,"SCCB overlapping groups");
                hold=true;buf=mem;
            } else if(value==0x10) {
                need(hold,"close before hold");hold=false;closed=true;
            } else {
                need(value==0xa0 && closed && !pending,"invalid launch");
                pending=true;closed=false;++launches;
            }
            return;
        }
        if(sub==0x3008) {
            if(value==0x82)reset();
            if(value==0x02) {
                need(mem[0x3103]==3 && pair(0x3808)==1280 && pair(0x380a)==720 &&
                     pair(0x380c)*BYTES==TOTAL && pair(0x380e)==750 && mem[0x4300]==(MODE==3 ? 0x10 : 0x60),
                     "waking before HD format complete");
                if(MODE==3)need(mem[0x501f]==0 && mem[0x460c]==0x22 && mem[0x3824]==2,
                                "Y8 format mux or manual PCLK");
                awake=true;
            }
        }
        if(sub==0x3103 && value==3) {
            need(mem[0x3037]==3 && mem[0x3036]==(MODE==3 ? 74 : MODE==0 ? 54 : 59) &&
                 mem[0x3008]==0x42 && !awake,"unguarded PLL");
        }
        (hold ? buf : mem)[sub]=value;
    }
    void pins(bool c,bool d) {
        if(cprev && c && dprev!=d) {
            if(!d) {bit=0;pos=0;}
            pull=false;
        } else if(!cprev && c) {
            if(bit<8 && !(rd && pos==1))rx=((rx<<1)|d)&255;
            ++bit;
        } else if(cprev && !c) {
            if(bit==8) {
                if(pos==0) {
                    need((rx&0xfe)==0x78,"other bus client");
                    rd=rx&1;pull=true;
                } else if(rd && pos==1)pull=false;
                else {
                    if(pos==1)reg=rx<<8;
                    else if(pos==2)reg|=rx;
                    else if(pos==3)write(reg,rx);
                    pull=true;
                }
            } else if(bit==9) {
                bit=0;++pos;
                if(rd && pos==1){tx=mem[reg];pull=!(tx>>7);++reads;}
                else pull=false;
            } else if(rd && pos==1 && bit<8)pull=!(tx&(1u<<(7-bit)));
        }
        cprev=c;dprev=d;
    }
    void sample(Model &d,bool right) {
        if(offset==0) {
            if(pending) {
                unsigned previous=pair(0x380e);
                mem=buf;pending=false;
                unsigned v=pair(0x380e);
                if(v>750) {
                    need(v<=782 && previous==750,"excessive VTS command");++updates;
                }
                if(v==750 && previous>750)++restores;
            }
            ++frame;edge=stamp;
            fsize=TOTAL*pair(0x380e);
        }
        unsigned row=offset/TOTAL,byte=offset%TOTAL;
        bool short_line=frame==bad_frame && row==20;
        bool h=row>=8 && row<728 && byte>=128 && byte<128+BYTES*(1280-short_line);
        if(!right){d.href_a=h;d.vs_a=row<2;}
        else {d.href_b=h;d.vs_b=row<2;}
        if(++offset==fsize)offset=0;
    }
};
}
double sc_time_stamp(){return 0;}
int main(int argc,char** argv){
    VerilatedContext context;context.threads(1);context.commandArgs(argc,argv);
    Model d(&context);
    Camera left,right;
    std::setvbuf(stdout,nullptr,_IONBF,0);
    d.clk=d.pclk_a=d.pclk_b=d.vs_a=d.vs_b=d.href_a=d.href_b=d.pull_down=0;
    d.rst=1;d.eval();
    for(int i=0;i<8;++i) {d.clk=1;d.eval();d.clk=0;d.eval();}
    d.rst=0;d.eval();
    constexpr T NEVER=~T(0);
    T tc=0,ta=NEVER,tb=NEVER;
    unsigned wake=0,init=0,first_lock=0,revoke=0,recovered=0,stopped=0;
    bool expired=false;
    while(age<CORE*4) {
        stamp=std::min(tc,std::min(ta,tb));
        bool ctrl=stamp==tc;
        if(ctrl) {
            if(!d.clk)++age;
            d.clk=!d.clk;tc+=SYS/2;
        }
        if(ta==stamp) {
            if(!d.pclk_a)left.sample(d,false);
            d.pclk_a=!d.pclk_a;ta+=DVP/2;
        }
        if(tb==stamp) {
            if(!d.pclk_b)right.sample(d,true);
            d.pclk_b=!d.pclk_b;tb+=DVP/2;
        }
        d.eval();
        if(!ctrl || !d.clk)continue;
        status=d.status;
        left.pins(d.scl&1,d.sda&1);right.pins(d.scl&2,d.sda&2);
        d.pull_down=left.pull | (unsigned(right.pull)<<1);
        need(!(status&0xcf),"SCCB startup or servo fault");
        need(d.cam1_reset==d.cam2_reset,"different reset releases");
        if(age<524288)need(!d.cam1_reset && !d.phase_ok,"premature power release");
        if(!wake && left.awake && right.awake) {
            wake=age;
            std::printf("WAKE tick=%u writes=%u/%u\n",age,left.writes,right.writes);
            // Keep the 27 MHz control running for the entire real AE wait.
            // Present DVP starting 50 ms before the controller needs VSYNC.
            ta=stamp+T(CORE*95/100)*SYS+13;
            tb=ta+DVP*(DISPLACEMENT*TOTAL+TOTAL/3)+17;
        }
        if(!init && d.init_ok) {
            init=age;
            need(wake && age>wake+CORE && left.launches && right.launches,"early init");
            need(left.pair(0x3501)==11936 && left.pair(0x350a)==248 &&
                 right.pair(0x3501)==11936 && right.pair(0x350a)==248,"wrong exposure");
            std::printf("INIT tick=%u AE read verified startup_reads=%u/%u\n",age,left.reads,right.reads);
        }
        if(!first_lock && d.phase_ok) {
            first_lock=age;
            T skew=left.edge>right.edge ? left.edge-right.edge : right.edge-left.edge;
            need(init && skew<TOTAL*DVP && left.updates==left.restores &&
                 right.updates==right.restores && left.updates==(MODE==0 ? 0 : 4) &&
                 right.updates==(MODE==0 ? 11 : 0),"unverified phase lock");
            std::printf("LOCK tick=%u corrections=%u skew_rows=%.6f\n",
                        age,left.updates+right.updates,double(skew)/TOTAL/DVP);
            right.bad_frame=right.frame+2;
        }
        if(first_lock && !revoke && !d.phase_ok) {
            need(right.frame>right.bad_frame,"premature loss");
            revoke=age;
            std::printf("REJECT tick=%u short_line\n",age);
        }
        if(revoke && !recovered && d.phase_ok) {
            need(right.frame>=right.bad_frame+5,"relocked before four valid pairs");
            recovered=age;
            std::printf("RELOCK tick=%u\n",age);
        }
        if(recovered && !stopped && age-recovered>1000) {
            stopped=age;ta=tb=NEVER;
        }
        if(stopped && !d.phase_ok) {
            need(age-stopped<=CORE/5+1,"stale lock persisted");
            expired=true;break;
        }
    }
    std::printf("END tick=%u status=%08x VTS=%u/%u start=%u/%u\n",age,status,
                left.pair(0x380e),right.pair(0x380e),left.frame,right.frame);
    need(expired && stopped && recovered && revoke && first_lock && init && wake,"incomplete control test");
    d.final();
    std::printf("PASS HD %s mode=%d modeled_fps=%.6f stable_pair_rate_only=1\n",
                MODE==3 ? "Y8" : "RGB565",MODE,double(PCLK)/(TOTAL*750));
}
