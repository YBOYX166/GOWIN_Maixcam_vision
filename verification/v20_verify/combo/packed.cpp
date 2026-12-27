// Native history owner A/B. Verify every byte independently of the encoder.
// No actual camera, packet source, image file, disk recorder or socket.
#include "Vosh4_history_v20.h"
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Beat=std::array<uint32_t,8>;
constexpr unsigned PIX=1280*720, WORDS=PIX/4;
constexpr uint32_t TEST_SESSION=0x98437642U, BASE=1U<<26;
static std::array<uint32_t,256> table{};
double sc_time_stamp(){return 0;}  // Each model has its own context.
void ensure(bool b,const char*msg){if(!b)throw std::runtime_error(msg);}
uint32_t byte_crc(uint32_t c,uint8_t v){return table[uint8_t(v^c)]^(c>>8);}
uint32_t frame_id(unsigned slot){return 0xfffffffcU+slot;} // exercise wrap
uint64_t stamp(unsigned slot){return 0xffcca376e57a7000ULL+slot*648687ULL;}
uint32_t dt(unsigned slot){return uint32_t(int(slot)*131-612);}
uint32_t age(unsigned slot){return 660000+slot*37;}
uint64_t pixel(unsigned f,unsigned n){
    uint32_t seed=(n+13)*2654435761u ^ (f+7)*2246822519u;
    uint16_t q=n%379==8?0xffffu:uint16_t((n+53*f)%6144);
    return uint64_t(seed)|(uint64_t(q)<<32)|(uint64_t(uint8_t(seed>>11))<<48);
}
uint64_t stream(unsigned f,unsigned n,bool raw){
    auto x=pixel(f,n);
    return raw? (x&65535ULL)|(65535ULL<<32):x;
}

struct Owner{
    VerilatedContext context;
    Vosh4_history_v20 d{&context};
    uint32_t c=0,total_crc=~0u,cycle=0,output=0,posts=0,writes=0,reads=0,fences=0;
    unsigned response=0;
    bool w=false,waiting=false;
    std::vector<Beat> mem;
    bool raw;
    explicit Owner(bool only=false,bool large=true):mem(large?WORDS*8:500),raw(only){
        d.arm=0;d.clk=0;d.rst=1;d.cal_done=1;
        d.m_failed=0;d.m_complete=0;d.m_ready=0;
        d.s_valid=d.s_sof=d.s_eol=d.s_commit=d.s_abort=0;
        d.axi_awready=d.axi_wready=d.axi_arready=d.axi_rvalid=0;
        for(int i=0;i<4;i++)edge();
        d.rst=0;d.arm=1;edge();d.arm=0;edge();
        ensure(d.busy,"missed start");
    }
    void edge(){
        d.clk=1;d.eval();d.clk=0;d.eval();context.timeInc(18519);cycle++;
    }
    void feed(unsigned f,unsigned n){
        d.s_valid=n<PIX;
        d.s_sof=n==0;
        d.s_eol=d.s_valid && n%1280==1279;
        d.s_commit=n==PIX+1;
        d.s_pixel=pixel(f,n);
        d.s_frame_id=frame_id(f);d.s_timestamp=stamp(f);d.s_swap=1;
        d.s_session_id=TEST_SESSION;d.s_calib_id=raw?0:0x7f200021;d.s_cfg_epoch=255;
        d.s_line_l=861+f;d.s_line_r=864+f;d.s_dt_cyc=dt(f);
        d.s_commit_ticks=age(f);
    }
    static uint32_t addr(unsigned index){
        return BASE+(index/WORDS)*(1U<<23)+(index%WORDS)*32;
    }
    void inspect(unsigned word){
        const unsigned f=word/WORDS,idx=word%WORDS;
        if(idx==0)c=~(frame_id(f)^TEST_SESSION);
        for(unsigned j=0;j<4;j++){
            auto value=stream(f,4*idx+j,raw);
            for(unsigned b=0;b<7;b++){
                unsigned at=j*7+b;
                uint8_t src=uint8_t(value>>(8*b));
                ensure(src==uint8_t(d.axi_wdata[at/4]>>(8*(at%4))),"stored byte mismatch");
                c=byte_crc(c,src);
                total_crc=byte_crc(total_crc,src);
            }
        }
        ensure(d.axi_wdata[7]==~c,"rolling CRC");
        for(unsigned j=0;j<8;j++)mem.at(word)[j]=d.axi_wdata[j];
    }
    void step(bool grant,bool stall,bool corrupt=false){
        d.axi_awready=grant && !w && !waiting && (!stall || cycle%19!=3);
        d.axi_wready=w && (!stall || cycle%17!=13);
        d.axi_arready=!w && !waiting && (!stall || cycle%11!=5);
        d.axi_rvalid=waiting && (!stall || cycle%7!=2);
        if(waiting)for(unsigned j=0;j<8;j++)d.axi_rdata[j]=mem.at(response)[j];
        if(waiting && corrupt && response==0)d.axi_rdata[1]^=0x20u;
        d.m_ready=!stall || cycle%13>=3;
        d.m_complete=output==(posts+1)*PIX;
        d.eval();
        ensure(!(d.axi_awvalid && d.axi_arvalid),"dual access");
        if(d.axi_awvalid && d.axi_awready){
            ensure(!w && !waiting && d.axi_awaddr==addr(writes),"out of order write address");
            w=true;
        }
        if(d.axi_wready){
            ensure(w && d.axi_wstrb==~0u,"word accepted before address");
            inspect(writes++);w=false;
        }
        if(d.axi_rvalid){
            ensure(waiting,"orphan return");
            waiting=false;
        }
        if(d.axi_arvalid && d.axi_arready){
            ensure(!w && !waiting,"read started too soon");
            if(d.playing){
                ensure(writes==WORDS*8 && fences==8,"read before complete batch");
                response=reads++;
            }else{
                response=(++fences)*WORDS-1;
                ensure(response+1==writes,"wrong fence order");
            }
            ensure(d.axi_araddr==addr(response),"read address mismatch");
            waiting=true;
        }
        if(d.m_valid){
            const unsigned f=output/PIX,n=output%PIX;
            ensure(d.m_frame_id==frame_id(f) && d.m_timestamp==stamp(f) && d.m_swap &&
                   d.m_cfg_epoch==255 && d.m_calib_id==(raw?0:0x7f200021) &&
                   d.m_session_id==TEST_SESSION && d.m_dt_cyc==dt(f) && d.m_commit_ticks==age(f) &&
                   d.m_line_l==861+f && d.m_line_r==864+f,"replayed descriptor mismatch");
            ensure(d.m_sof==(n==0) && d.m_eol==(n%1280==1279),"SOF/EOL mismatch");
            if(!corrupt)ensure(d.m_pixel==stream(f,n,raw),"replayed pixel mismatch");
            if(d.m_ready)output++;
        }
        if(d.m_commit){
            ensure(d.m_complete && !corrupt,"premature commit");
            posts++;
        }
        edge();
    }
    void campaign(unsigned stop,bool corrupt){
        unsigned f=0,n=0;
        while(cycle<38000000 && !d.done && !d.fault){
            if(f<8){
                feed(f,n);step(n>=stop,true);
                if(f<d.captured){f++;n=0;}else n++;
            }else{
                d.s_valid=d.s_sof=d.s_eol=d.s_commit=0;
                step(true,true,corrupt);
            }
        }
        if(corrupt){
            ensure(d.fault==8 && posts==0 && !d.done && d.m_abort,"damaged DDR not rejected");
        }else{
            ensure(d.done && !d.fault && posts==8 && d.replayed==8 && writes==reads &&
                   output==PIX*8 && reads==WORDS*8,"history failed to drain");
        }
        std::cout<<"campaign hold="<<stop<<" raw="<<raw<<" crc32="<<std::hex<<~total_crc<<std::dec
                 <<" reads="<<reads<<" writes="<<writes<<" pixels="<<output<<" age="<<cycle
                 <<" peak="<<unsigned(d.peak_writes)<<" fault="<<unsigned(d.fault)<<std::endl;
    }
    void boundary(unsigned first_grant,bool expect_failure){
        // With no downstream delays, the next pop is two clocks after the
        // first address grant. A full and simultaneous push/pop must reject.
        for(unsigned n=0;n<1728 && !d.fault;n++){
            feed(0,n);step(n>=first_grant,false);
        }
        ensure(d.fault==(expect_failure?5:0),"wrong FIFO overflow boundary");
        if(expect_failure)ensure(!d.done && !posts && !d.replayed,"replayed poisoned queue");
    }
};

int main(int argc,char**argv){
    for(unsigned i=0;i<256;i++){
        unsigned c=i;
        for(unsigned j=0;j<8;j++)c=(c>>1)^((c&1)?0xedb88320u:0);
        table[i]=c;
    }
    try{
        ensure(argc==2,"expected depth");
        unsigned depth=std::stoul(argv[1]);
        ensure(depth==32 || depth==256,"unsupported test");
        const unsigned boundary=4*depth+4;
        for(int offset=-2;offset<=3;offset++){
            Owner o(false,false);
            o.boundary(boundary+offset,offset>0);
        }
        std::cout<<"PASS depth="<<depth<<" latest grant="<<boundary
                 <<" first overflow="<<boundary+1<<std::endl;
        Owner().campaign(0,false);
        Owner(true).campaign(0,false);
        Owner().campaign(0,true);
        if(depth==256)Owner().campaign(900,false);
        return 0;
    }catch(const std::exception&e){
        std::cerr<<e.what()<<std::endl;return 1;
    }
}
