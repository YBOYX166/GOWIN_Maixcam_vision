// Exercise the metric branch with both clocks, not a replay into the MAC.
// Camera pattern matches the 94.56 MHz / 3024-byte fast32 tail test so the
// independently checked digital stream is available for a payload comparison.
#define DEPTH
#include "combo.cpp"

static uint64_t now_ns=0;
double sc_time_stamp(){return double(now_ns);}

struct Test {
    Controller memory;
    Dut d;
    std::array<uint8_t,32> cmds{};
    std::ofstream packets{"wire.bin",std::ios::binary};
    std::ofstream serial{"receipts.bin",std::ios::binary};
    unsigned n=0,core=0,tick=0,rx=0,bit=0,octet=0,replies=0,wire=0,last=0,minimum=999999;
    static constexpr unsigned stride=3024,period=stride*750,delay=2250,begin=700000;
    void camera(unsigned t,bool right){
        const unsigned frame=t/period+1,row=(t/stride)%750,k=t%stride;
        unsigned x=(k-128)/2,y=row-30;
        bool shortened=right && frame==4 && y==719;
        bool href=frame<=5 && y<720 && k>=128 && x<(shortened ? 1279U : 1280U);
        uint8_t sample=0;
        if(href){
            if(right)x=std::min(1279U,x+((x>=351 && x<791 && y>=180 && y<550) ? 44 : 10)+frame);
            uint32_t noise=(x+1)*2654435761u ^ (y+frame*41)*2246822519u;
            noise^=noise>>16;noise*=0x7feb352d;noise^=noise>>15;
            const unsigned v=20+noise%216;
            uint16_t pixel=uint16_t(((v+15)>>3)<<11 | (v>>2)<<5 | ((v-19)>>3));
            sample=uint8_t(pixel>>((k&1) ? 0 : 8));
        }
        if(right){d.vs_b=row<2;d.href_b=href;d.b=sample;}
        else{d.vs_a=row<2;d.href_a=href;d.a=sample;}
    }
    void control(){
        constexpr unsigned div=469;
        if(core>=90000){
            unsigned cmd=(core-90000)/300000,t=(core-90000)%300000/div;
            unsigned k=t/10,b=t%10;
            d.uart_rx=cmd>=2 || k>=16 || b==9 || (b && (cmds[16*cmd+k]>>(b-1)&1));
        }
        if(!rx && !d.uart_tx){rx=div+div/2;bit=0;octet=0;}
        else if(rx && !(--rx)){
            if(bit<8){octet|=unsigned(d.uart_tx)<<bit++;rx=div;}
            else{check(d.uart_tx,"UART stop");serial.put(char(octet));replies++;}
        }
        if(core==begin){
            check(replies==88 && d.session==0xda123456 && d.streaming && d.busy,"stream request");
            check(d.grid_sealed && d.installed && !d.grid_error && d.grid_crc==0x3fdd0e2f &&
                  d.grid_bytes==29808 && d.grid_acks==30,"ROM or CRC");
            std::cout<<"boot_ok session_ok, start acquisition"<<std::endl;
        }
    }
    void run(){
        std::ifstream input("commands.bin",std::ios::binary);
        check(bool(input.read(reinterpret_cast<char*>(cmds.data()),cmds.size())),"commands");
        d.uart_rx=1;d.vs_a=d.vs_b=d.href_a=d.href_b=d.a=d.b=0;
        d.clk=d.tx=d.dclk=d.pclk_a=d.pclk_b=0;
        unsigned bus=0,x=351,y=793,a=0,b=0,end=0,shown=0;
        while(n<20000000){
            d.rst=d.trst=d.drst=n<64;
            d.ddr_init_done=n>=128;d.link=n>=150;
            bus+=5400;
            d.clk=bus>=12500;
            if(d.clk){
                bus-=12500;
                if(!d.rst)control();
                core++;
            }
            d.tx=1;
            d.dclk=memory.rising();
            if(d.dclk)memory.begin(d,false);
            x+=9456;y+=9456;
            if(x>=12500){d.pclk_a=1;x-=12500;if(core>begin)camera(a++,false);}
            if(y>=12500){
                d.pclk_b=1;y-=12500;
                if(core>begin){if(b>=delay)camera(b-delay,true);b++;}
            }
            now_ns=uint64_t(n)*8;
            d.eval();
            if(d.tx_en){
                if(!tick){
                    check(!last || n-last>=1414,"short IPG");
                    if(last)minimum=std::min(minimum,n-last);
                    last=n;
                }
                packets.put(char(d.octet));tick++;
            }else if(tick){
                check(tick==1402,"wrong frame length");
                tick=0;wire++;
            }
            if(core>begin){
                check(!d.ddr_errors && !d.overflow && !d.hist_packets,"DDR/ingress or replay leakage");
                check(!d.history_fault || d.history_fault==6,"history abort reason");
                if(shown!=d.live_commits){
                    shown=d.live_commits;
                    std::cout<<"LIVE="<<shown<<" wire="<<wire<<" captured="<<int(d.captured)
                             <<" rejected="<<d.live_rejects<<" history_error="<<int(d.history_fault)<<std::endl;
                }
                if(b>=5*period+delay && d.live_commits==4 && !end)end=n+90000;
            }
            d.clk=d.tx=d.dclk=d.pclk_a=d.pclk_b=0;
            now_ns+=4;d.eval();n++;
            if(end && n>=end)break;
        }
        check(end && packets.good() && !tick && d.live_commits==4 && d.live_packets==wire &&
              d.live_rejects==1 && d.history_fault==6 && (d.fault&4) &&
              d.captured==3 && !d.replayed && !d.done && d.streaming,"aborted tail or recovery");
        std::cout<<"PASS clocks="<<n<<" wire="<<wire<<" min_gap="<<minimum
                 <<" peak_live="<<int(d.live_peak)<<" peak_blocks="<<int(d.peak_blocks)
                 <<" writes="<<memory.writes<<" reads="<<memory.reads
                 <<" sticky="<<int(d.fault)<<std::endl;
        d.final();
    }
};

int main(){
    try{
        Test test;
        test.run();
        return 0;
    }catch(const std::exception&e){std::cerr<<e.what()<<std::endl;return 1;}
}
