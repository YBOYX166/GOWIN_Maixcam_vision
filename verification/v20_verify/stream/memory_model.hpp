// In-order native bus model. No PHY or physical DDR performance implied.
#pragma once
#include <array>
#include <vector>
#include <cstdint>

struct Memory{
    static constexpr unsigned frame=230400, count=8*frame;
    using Beat=std::array<uint32_t,8>;
    std::vector<Beat> cells;
    unsigned writes=0,reads=0,fences=0,delay=0,wa=0,ra=0;
    bool pending=false;
    int inject=0;
    Memory():cells(count){}
    unsigned index(uint32_t address){
        unsigned slot=(address>>23)&7,offset=(address>>5)&0x3ffff;
        check((address>>26)==1 && (address&31)==0 && offset<frame,"native address range");
        return frame*slot+offset;
    }
    void drive(DUT &d,uint64_t cc){
        // Once per 1024 cycles deny service for 28 cycles. Additional
        // independent waits perturb both channels and readback latency.
        bool available=(cc&1023)>=28;
        d.axi_awready=available && (cc%13!=0) && inject!=5;
        d.axi_wready=pending && available && (cc%19!=0);
        d.axi_arready=available && (cc%11!=0);
        d.axi_rvalid=delay==1;
        if(delay==1){
            for(unsigned i=0;i<8;i++)d.axi_rdata[i]=cells[ra][i];
            if((inject==7 && fences==1) || (inject==8 && reads==100))d.axi_rdata[2]^=4;
        }
        if(delay)delay--;
        if(d.axi_awvalid && d.axi_awready){
            check(!pending && !delay && !d.axi_arvalid,"address collision");
            wa=index(d.axi_awaddr);check(wa==writes,"native write order");pending=true;
        }else if(d.axi_wready){
            check(wa==writes && d.axi_wstrb==0xffffffffu,"bad byte enables");
            for(unsigned i=0;i<8;i++)cells[wa][i]=d.axi_wdata[i];
            writes++;pending=false;
        }else if(d.axi_arvalid && d.axi_arready){
            check(!pending && !delay,"unexpected outstanding command");
            ra=index(d.axi_araddr);
            if(fences<8){
                fences++;
                check(ra+1==writes && writes==frame*fences,"incorrect fence address");
            }else{
                check(writes==count && ra==reads,"native read order");
                reads++;
            }
            delay=2+unsigned(cc%5);
        }
    }
};
