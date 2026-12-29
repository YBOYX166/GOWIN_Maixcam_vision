#include "Vphase_continuous.h"
#include "verilated.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

// One time unit = 1 / 50.976 GHz. All clock edges are integral. A and B
// sample half a pixel clock apart, the control and core clocks are related.
static uint64_t now=0;
double sc_time_stamp() { return double(now); }
constexpr unsigned W=1280,H=720,HT=3024,VT=750,N=18,BAD=11;
constexpr uint64_t PCLK=540,CORE=944,CTRL=1888,FRAME=PCLK*HT*VT;
constexpr unsigned VALID=1,SOF=2,EOL=4,END=8,CANCEL=16,READY=32,PAIR=64,SENSOR_ERROR=128;
static_assert(PCLK*944ULL==CORE*540ULL && CORE*2==CTRL);

static void require(bool condition,const char* why,unsigned fid=0) {
    if(!condition) throw std::runtime_error(std::string(why)+" id="+std::to_string(fid)+
                                           " at="+std::to_string(now));
}

static uint16_t rgb(unsigned id,unsigned y,unsigned x,bool right) {
    uint32_t n=id*0x9e3779b9u ^ y*0xa511e9b3u ^ x*0x6c8e9cf5u ^ (right ? 0x25d1a771u : 0u);
    n^=n>>16; n*=0x85ebca6bu;
    return uint16_t(n^(n>>13));
}

static uint8_t luma(uint16_t p) {
    const unsigned r=p>>11,g=(p>>5)&63,b=p&31;
    return uint8_t((((r<<3)|(r>>2))+2*((g<<2)|(g>>4))+((b<<3)|(b>>2)))>>2);
}

struct Record {
    uint64_t timestamp=0,end_cycle=0;
    unsigned pixels=0,rows=0;
    bool opened=false,cancelled=false;
};

struct Lane {
    std::array<Record,N+1> records{};
    unsigned active=0,pairs=0,opening=0;
    uint64_t previous_pair=0;
    void sample(unsigned flags,unsigned pixel,unsigned fid,uint64_t tick,
                unsigned lines,int32_t dt,uint64_t cycles) {
        require(!(flags&SENSOR_ERROR),"overflow, unpaired VSYNC, unexpected adjustment or fault",fid);
        if(flags&PAIR) {
            ++pairs;
            // The first event waits for a measured HREF period.
            if(pairs>=3)require(std::abs(double(cycles-previous_pair)-double(FRAME)/CORE)<=1.01,
                                 "pair cadence",pairs);
            previous_pair=cycles;
        }
        if(!(flags&(SOF|VALID|EOL|END|CANCEL)))return;
        require(fid>=1 && fid<=N,"unexpected exposure",fid);
        auto& r=records[fid];
        if(flags&SOF) {
            require((flags&VALID) && (flags&READY) && !active && !r.opened && fid>opening,
                    "bad SOF or overlap",fid);
            require(lines==(865u*65537u) && dt>=-1 && dt<=0,"line or skew metadata",fid);
            if(opening) {
                const double delta=double(FRAME)*(fid-opening)/CTRL;
                require(std::abs(double(tick-records[opening].timestamp)-delta)<=1.01,
                        "wrong exposure time",fid);
            }
            r.timestamp=tick;r.opened=true;active=opening=fid;
        }
        require(active==fid && tick==r.timestamp && !r.end_cycle && !r.cancelled,
                "unowned or changed exposure",fid);
        if(flags&VALID) {
            const unsigned x=r.pixels%W,y=r.pixels/W;
            require(!(flags&(END|CANCEL)) && (flags&READY) && y<H &&
                    bool(flags&EOL)==(x==W-1),"raster boundary",fid);
            const unsigned value=luma(rgb(fid,y,x,false)) | unsigned(luma(rgb(fid,y,x,true)))<<8;
            require(pixel==value,"mixed or shifted stereo pixel",fid);
            ++r.pixels;
            if(flags&EOL)++r.rows;
        } else require(!(flags&EOL),"EOL outside row",fid);
        if(flags&CANCEL) {
            require(!(flags&END) && fid==BAD && r.rows==H-1 && r.pixels==W*(H-1),
                    "wrong cancellation or incomplete row leaked",fid);
            r.cancelled=true;active=0;
        }
        if(flags&END) {
            require(fid!=BAD && r.rows==H && r.pixels==W*H,"uncertified terminal",fid);
            r.end_cycle=cycles;active=0;
        }
    }

    void finish(bool fast,unsigned issued,unsigned broken,unsigned refused) const {
        const unsigned resume=fast ? BAD+1 : BAD+6;
        unsigned good=0,total_rows=0,window=0;
        for(unsigned i=1;i<=N;i++) {
            const auto& r=records[i];
            const bool expected=i>=6 && (i<BAD || i>=resume);
            require(r.opened==(expected || i==BAD) && bool(r.end_cycle)==expected &&
                    r.cancelled==(i==BAD),"unexpected admission, recovery or loss",i);
            good+=expected;total_rows+=r.rows;
            if(i>=BAD && i<=BAD+6)window+=expected;
        }
        require(pairs==N+1 && !active && issued==good && broken==1 &&
                refused==(fast ? 5u : 10u),"unreconciled counts");
        const uint64_t gap=records[resume].end_cycle-records[BAD-1].end_cycle;
        require(std::abs(double(gap)-double(FRAME)*(resume-BAD+1)/CORE)<=2.01,
                "wrong end-to-end gap");
        std::printf("%s pairs=%u first=6 bad=11 cancel_rows=%u resume=%u "
                    "accepted_6_18=%u/13 accepted_11_17=%u/7 checked_rows=%u "
                    "checked_stereo_pixels=%u refused=%u gap_54=%llu gap_ms=%.6f\n",
                    fast ? "REPAIR" : "STRICT",pairs,records[BAD].rows,resume,good,window,
                    total_rows,total_rows*W,refused,(unsigned long long)gap,double(gap)/54000.);
    }
};

struct Driver {
    Vphase_continuous d;
    Lane before,after;
    uint64_t next_camera=PCLK/2,next_core=CORE/2+1,core_cycles=0;
    bool half=false;
    void advance() {
        while(next_core<next_camera) {
            now=next_core;next_core+=CORE/2;
            if(!d.core) {
                ++core_cycles;
                if(!d.rst) {
                    before.sample(d.flags0,d.pixels0,d.fid0,d.tick0,d.lines0,
                                  int32_t(d.dt0),core_cycles);
                    after.sample(d.flags1,d.pixels1,d.fid1,d.tick1,d.lines1,
                                 int32_t(d.dt1),core_cycles);
                    if((d.flags0&VALID) && (d.flags1&VALID))
                        require(d.fid0==d.fid1 && d.pixels0==d.pixels1,
                                "overlapping streams disagree",d.fid0);
                }
            }
            d.core=!d.core;
            if(!half)d.clk=!d.clk;
            half=!half;
            d.eval();
        }
        now=next_camera;next_camera+=PCLK/2;
    }
    void cycle(bool vs=false,bool left=false,bool right=false,uint8_t a=0,uint8_t b=0) {
        // Change each eye's data at its falling edge, before its next sample.
        d.va=vs;d.ha=left;d.a=a;
        advance();d.pa=1;d.pb=0;d.vb=vs;d.hb=right;d.b=b;d.eval();
        advance();d.pa=0;d.pb=1;d.eval();
    }
    void run() {
        d.rst=1;d.pa=0;d.pb=1;d.clk=0;d.core=0;
        d.va=d.vb=d.ha=d.hb=d.a=d.b=0;d.eval();
        for(unsigned k=0;k<128;k++)cycle();
        d.rst=0;
        unsigned warm=0;
        while(!d.initialized && warm<2000000) { cycle();++warm; }
        require(d.initialized && warm>1800000,"power sequence failed or bypassed");
        for(unsigned k=0;k<128;k++)cycle();
        const uint64_t start=now;
        uint64_t offered=0;
        for(unsigned id=1;id<=N;id++) {
            for(unsigned line=0;line<VT;line++) {
                if(line<VT-H) {
                    for(unsigned k=0;k<HT;k++)cycle(line<2);
                    continue;
                }
                const unsigned y=line-(VT-H);
                for(unsigned k=0;k<128;k++)cycle();
                for(unsigned x=0;x<W;x++) {
                    const bool ok=!(id==BAD && y==H-1 && x==W-1);
                    const uint16_t a=rgb(id,y,x,false),b=rgb(id,y,x,true);
                    cycle(false,true,ok,a>>8,b>>8);cycle(false,true,ok,a&255,b&255);
                    offered+=ok;
                }
                for(unsigned k=128+2*W;k<HT;k++)cycle();
            }
            require(now-start==FRAME*id,"incorrect raster time",id);
        }
        // One additional VSYNC and two blank lines retire row 719. Do not
        // offer a single active byte of frame 19.
        for(unsigned k=0;k<2*HT;k++)cycle(true);
        require(offered==uint64_t(N)*W*H-1,"fault injection count");
        before.finish(false,d.issued0,d.broken0,d.refused0);
        after.finish(true,d.issued1,d.broken1,d.refused1);
        for(unsigned i=1;i<=N;i++) {
            const auto& a=before.records[i];
            const auto& b=after.records[i];
            if(a.opened)require(a.timestamp==b.timestamp && a.end_cycle==b.end_cycle &&
                                 a.pixels==b.pixels,"common exposure changed",i);
        }
        d.final();
        std::printf("PASS full_frames=%u pclk_per_frame=%u left_bytes=%u right_bytes=%u "
                    "extra_blank_lines=2 nominal_hz=%.6f\n",
                    N,HT*VT,2*N*W*H,2*N*W*H-2,94400000./(HT*VT));
    }
};

int main() {
    Verilated::threadContextp()->threads(1);
    try { Driver test; test.run(); return 0; }
    catch(const std::exception& e) { std::fprintf(stderr,"FAIL %s\n",e.what());return 1; }
}
