// Deterministic digital edge simulation. Unit ticks are 1/(50.976 GHz).
// 540 per 94.4 MHz PCLK, 944 per 54 MHz core. Data change on falling edges.
#include "Vpad_pair.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using tick=uint64_t;
constexpr tick PC=540,C=944,LINE=3024,F=LINE*750,PRE=200,RESET=16;
constexpr unsigned PIX=1280*720;
static void demand(bool ok,const char *reason){
    if(!ok){ std::fprintf(stderr,"FAIL %s\n",reason);std::exit(1); }
}
static uint16_t pattern(unsigned eye,unsigned f,unsigned x,unsigned y){
    return uint16_t((4051*x+23891*y+5531*f+4277*eye) ^ (x<<4));
}
static uint8_t light(uint16_t w){
    unsigned r=w>>11,g=w>>5&63,b=w&31;
    r=(r<<3)|(r>>2);g=(g<<2)|(g>>4);b=(b<<3)|(b>>2);
    return uint8_t((r+2*g+b)>>2);
}

struct camera {
    tick phase,delay,high,eye;
    tick next,index=0,changes=0;
    explicit camera(int e,int d):phase(e?7:3),delay(PRE+d),high(e?251:275),
        eye(e),next(phase){}
    tick time(unsigned f) const {
        tick vs=phase+(delay+(f-1)*F+2)*PC;  // first consumer sees VS
        demand(vs%C!=0,"fixture clock collision");
        return ((vs+C-1)/C + 2 - RESET)>>1;  // three-stage toggle, then 27 MHz
    }
    unsigned pins() const {
        if(index<delay)return 0;
        tick n=index-delay, f=n/F+1, row=n%F/LINE, pos=n%LINE;
        if(row<3)return 0x200;
        if(row<12 || row>=732 || f>3)return 0;
        unsigned len=(f==2 && eye==1 && row==731)?2558:2560;
        if(pos<160 || pos>=len+160)return 0;
        unsigned x=(pos-160)/2;
        auto rgb=pattern(eye,f,x,row-12);
        return 0x100|((pos&1)?rgb&255:rgb>>8);
    }
    void step(CData &p,SData &data){
        p^=1;
        next+=p?high:PC-high;
        if(!p){ ++index;data=pins(); }
    }
    void inspect(const Vpad_pair &v) {
        if((v.sync_event>>eye&1)==(changes&1))return;
        demand(index==delay+changes*F+2,"logger or pad alignment");
        bool expected=changes>0 && !(eye==1 && changes==2);
        demand((v.format_good>>eye&1)==expected,"bad frame accepted by format check");
        ++changes;
    }
};

static void run(int b_offset) {
    Vpad_pair v;
    camera a(0,std::max(0,-b_offset)),b(1,std::max(0,b_offset));
    v.clk=v.pa=v.pb=0;
    v.rst=1;v.a=v.b=0;v.eval();
    tick core=0;
    unsigned count=0,frame=1;
    while(frame<=3 || v.issued<2){
        tick when=std::min(core,std::min(a.next,b.next));
        demand(when<PC*F*4,"timeout");
        if(when==core){
            if(!v.clk && !v.rst){
                if(v.valid){
                    demand(v.frame==frame && count<PIX,"wrong frame");
                    unsigned x=count%1280,y=count/1280;
                    demand((count==0)==v.sof && (x==1279)==v.eol,"SOF or EOL");
                    demand(v.left==light(pattern(0,frame,x,y)) &&
                           v.right==light(pattern(1,frame,x,y)),"pixel or eye mismatch");
                    demand(v.stamp==a.time(frame) && int32_t(v.dt)==int32_t(a.time(frame)-b.time(frame)),
                           "wrong capture timestamp or skew");
                    demand(v.period_a>=864 && v.period_a<=866 &&
                           v.period_b>=864 && v.period_b<=866,"physical line clock ratio");
                    ++count;
                }
                if(v.commit || v.cancel){
                    demand(v.frame==frame && !v.valid && !v.overflow && !v.unpaired,"bad termination");
                    demand(v.cancel==(frame==2) && v.commit==(frame!=2),"bad frame status");
                    demand(count==(frame==2?PIX-1280:PIX),"partial row leak");
                    std::printf("separation=%d f=%d count=%d dt=%d commit=%d\n",
                                b_offset,frame,count,int32_t(v.dt),v.commit);
                    ++frame;
                    count=0;
                }
            }
            v.clk^=1;
            core+=C/2;
            if(core==RESET*C)v.rst=0;
        }
        if(when==a.next)a.step(v.pa,v.a);
        if(when==b.next)b.step(v.pb,v.b);
        v.eval();
        if(!v.rst){a.inspect(v);b.inspect(v);}
    }
    demand(a.changes==4 && b.changes==4 && v.broken==1 && !v.refused &&
           !v.overflow && !v.unpaired && v.faults==8,"unexpected counters");
    v.final();
}

int main(int argc,char **argv) {
    Verilated::commandArgs(argc,argv);
    Verilated::threadContextp()->threads(1);
    run(2250);
    run(-2250);
    std::puts("PASS RGB565 full=4 truncated=2 exact_pixels=5527040 offsets=+2250,-2250");
    return 0;
}
