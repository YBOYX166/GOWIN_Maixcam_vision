// Offline two-clock simulation. All stimulus is synthetic. Never opens a socket.
#include "Vosh4_stream_v20.h"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using DUT=Vosh4_stream_v20;
using Pixel=std::array<uint8_t,8>;
static constexpr int W=1280, H=720, N=W*H;
static void require(bool ok,const std::string &why){ if(!ok) throw std::runtime_error(why); }
static std::vector<Pixel> image(const char *name="frame1.bin"){
    std::ifstream src(name,std::ios::binary);
    std::vector<Pixel> pixels(N);
    src.read(reinterpret_cast<char*>(pixels.data()),8*N);
    require(src.gcount()==8*N && src.peek()==EOF,"bad synthetic frame");
    return pixels;
}

struct Sim{
    DUT d;
    std::vector<Pixel> pix;
    std::ofstream wire;
    std::array<char,1402> packet;
    uint64_t cc=0,tc=0,base=0,stalls=0,first=0,previous=0;
    unsigned used=0,packets=0,partials=0,min_spacing=1000000;
    bool allow_cut=false;
    Sim(const char *name):pix(image()),wire(std::string(name)+".gmii",std::ios::binary){
        require(wire.good(),"cannot write synthetic wire");
        d.clk=d.tx=d.m_valid=d.m_commit=d.m_abort=d.tx_pause=d.m_still=0;
        d.link=d.rst=d.trst=1;
        idle(8);d.rst=d.trst=0;idle(20);base=cc;
    }
    ~Sim(){d.final();}
    void tx_edge(){
        d.tx=1;d.eval();
        if(d.tx_en){
            if(used==0){
                first=tc;
                if(previous){
                    require(first-previous>=1414,"GMII IFG < 12 bytes");
                    if(first-previous<min_spacing)min_spacing=unsigned(first-previous);
                }
            }
            require(used<packet.size(),"packet too long");
            packet[used++]=char(d.octet);
        }else if(used){
            if(used!=packet.size()){
                require(allow_cut,"short GMII packet");
                partials++;
            }else{
                wire.write(packet.data(),packet.size());
                previous=first;packets++;
            }
            used=0;
        }
        d.tx=0;d.eval();tc++;
    }
    // Periods in units of 1/13.5 GHz. Offset the clocks so rising edges
    // never coincide. Input signals are applied with both clocks low.
    bool cycle(){
        while(tc*108<=cc*250+1)tx_edge();
        bool ready=d.m_ready;
        d.clk=1;d.eval();d.clk=0;d.eval();cc++;
        return ready;
    }
    void idle(uint64_t n){
        d.m_valid=d.m_commit=d.m_abort=0;
        for(uint64_t i=0;i<n;i++)cycle();
    }
    void until(uint64_t when){
        require(when>=cc,"input schedule overlap");idle(when-cc);
    }
    void prepare(unsigned id,bool still=false,bool swap=false){
        d.m_frame_id=id;d.m_timestamp=0x100000000ULL+2700000+(cc-base)/2;
        d.m_calib_id=0x10203040;d.m_cfg_epoch=20;d.m_session_id=0x11223344;
        d.m_dt_cyc=uint32_t(-104);d.m_line_l=864;d.m_line_r=865;d.m_swap=swap;
        d.m_still=still;d.m_abort=d.m_commit=d.m_valid=0;
    }
    void set(int i){
        const Pixel &q=pix.at(i);
        d.m_valid=1;d.m_sof=i==0;d.m_eol=i%W==W-1;
        d.m_raw_l=q[0];d.m_raw_r=q[1];d.m_rect_l=q[2];d.m_rect_r=q[3];
        d.m_q6=q[4]+(q[5]<<8);d.m_conf=q[6];d.m_refined=q[7];
    }
    void feed(int start,int length){
        for(int i=0;i<length;i++){
            set(start+i);
            require(cycle() && !d.failed,"unplanned drop at "+std::to_string(start+i));
        }
    }
    void release(bool should_commit,bool abort=false){
        unsigned before=d.commits,rejected=d.rejects;
        d.m_valid=0;d.m_abort=abort;d.m_commit=!abort;
        cycle();d.m_commit=d.m_abort=0;
        require(d.commits==before+should_commit && d.rejects==rejected+!should_commit &&
                !d.active && !d.failed && !d.complete,"wrong transaction result");
    }
    void end(uint64_t start){
        require(d.complete && !d.failed,"terminal not ready");
        d.m_commit_ticks=unsigned((cc-start)/2+1);
        std::cout<<"FRAME "<<d.m_frame_id<<" "<<d.m_timestamp<<" "
                 <<d.m_commit_ticks<<" "<<unsigned(d.m_still)<<" "<<unsigned(d.m_swap)
                 <<" "<<start-base<<" "<<cc-start<<"\n";
        release(true);
    }
    void live(unsigned id,int rows=H,int burst_rows=0,bool swap=false,bool abort=false){
        prepare(id,false,swap);uint64_t start=cc;
        for(int y=0;y<rows;y++){
            if(y<=H-burst_rows)until(start+y*1728);
            feed(y*W,W);
        }
        if(rows==H && !abort)end(start);
        else{
            require(bool(d.complete)==(rows==H) && !d.failed,"unexpected partial state");
            d.m_commit_ticks=1;release(false,abort);
        }
    }
    void snapshot(bool calibration=false){
        prepare(calibration ? 30 : 20,true);uint64_t start=cc;
        if(calibration)d.m_calib_id=0;
        d.tx_pause=1;
        for(int i=0;i<N;i++){
            set(i);
            if(calibration){
                // Poison all five derived bytes. Only the two raw inputs
                // may reach a calibration-only packet.
                d.m_rect_l=0x55;d.m_rect_r=0xaa;d.m_conf=255;
                d.m_q6=0xbbbb;d.m_refined=0;
            }
            bool ready=false;
            do{
                if(cc-start>=12288)d.tx_pause=0;
                ready=cycle();
                require(!d.failed && cc-start<4500000,"still failed or stuck");
                if(!ready)stalls++;
            }while(!ready);
        }
        d.m_valid=0;
        while(!d.complete && cc-start<4500000)cycle();
        end(start);
        require(d.peak_slots==16 && stalls>1000000,"did not drive backpressure");
    }
    void stress(){
        for(int i=0;i<10;i++){
            prepare(100+i);set(0);
            switch(i){
                case 0:d.m_sof=0;break;
                case 1:d.m_q6=6144;break;
                case 2:d.m_refined=!d.m_refined;break;
                case 3:d.m_calib_id=0;break;
                case 4:d.m_cfg_epoch=0;break;
                case 5:d.m_session_id=0;break;
                case 6:d.m_line_r=869;break;
                case 7:d.m_dt_cyc=uint32_t(-865);break;
                case 8:d.m_dt_cyc=0x80000000u;break;
                case 9:d.m_line_r=d.m_line_l=15;break;
            }
            cycle();require(d.failed,"accepted bad first tuple");release(false,true);
        }
        prepare(110);feed(0,1);uint64_t t=d.m_timestamp;release(false,true);
        prepare(110);set(0);cycle();require(d.failed,"reused accepted ID");release(false,true);
        prepare(111);set(0);d.m_timestamp=t;cycle();
        require(d.failed,"reused timestamp");release(false,true);
        prepare(112);set(0);d.m_session_id++;cycle();
        require(d.failed,"changed session");release(false,true);
        prepare(113);feed(0,7);set(7);d.m_sof=1;cycle();
        require(d.failed,"duplicate SOF");release(false,true);
        for(int i=0;i<2;i++){
            prepare(114+i);feed(0,W-2+i);set(W-2+i);d.m_eol=!d.m_eol;cycle();
            require(d.failed,"malformed line");release(false,true);idle(2300);
        }
        prepare(116,true);feed(0,3);set(3);
        require(!cycle(),"missing packing bubble");
        set(4);cycle();require(d.failed,"accepted changed still tuple");release(false,true);
        prepare(117);d.tx_pause=1;feed(0,8192);set(8192);cycle();
        require(d.failed && d.overruns==1,"undetected FIFO overrun");
        release(false,true);d.tx_pause=0;idle(12000);
        // Physical cable falls in a packet. Already published continuations
        // must be suppressed, even if the connection recovers mid-frame.
        prepare(118);allow_cut=true;feed(0,700);d.link=0;feed(700,2200);
        d.link=1;idle(200);feed(2900,1600);release(false,true);idle(3000);
        require(partials==1 && d.tx_discards>=4,"link loss did not drain");
        allow_cut=false;
        live(119,H-1);idle(6000);     // Missing one complete row.
        live(120,H,0,false,true);idle(6000); // Correct raster, owner denied commit.
        live(121);idle(12000);        // New frame recovers immediately.
        require(d.rejects==22 && d.commits==1 && d.overruns==1,"fault counters");
    }
    void replay(){
        std::ifstream in("runs.csv"),metadata("core-times.txt");std::string line;
        require(bool(std::getline(in,line)),"empty core trace");
        unsigned id=0,index=0;uint64_t start=0,stamp=0,commit=0,age=0;
        while(std::getline(in,line)){
            if(line.empty())continue;
            for(char &c:line)if(c==',')c=' ';
            std::istringstream row(line);
            unsigned frame,n;uint64_t when;
            require(bool(row>>frame>>when>>n) && n>0 && frame>0,"bad row in synthetic trace");
            until(base+when);
            if(frame!=id){
                require(index==0 && frame==id+1,"out-of-order synthetic trace");
                unsigned info=0;
                require(bool(metadata>>info>>start>>stamp>>commit>>age) && info==frame,
                        "missing commit timing");
                id=frame;
                pix=image(("core-frame"+std::to_string(id)+".bin").c_str());
                prepare(id,false,true);
                d.m_session_id=0xda123456;d.m_line_r=864;d.m_timestamp=stamp;
                d.m_cfg_epoch=1;
                // This is a protocol-only bench. The synthetic input came
                // from a non-metric identity grid. Never install its ID as
                // actual calibration. A separate fault test rejects ID 0.
                d.m_calib_id=0x10203040;
            }
            require(index+n<=N,"long frame");
            feed(index,n);index+=n;
            if(index==N){
                require(d.complete && !d.failed,"missing core terminal");
                until(base+start+commit);
                d.m_commit_ticks=age;
                std::cout<<"FRAME "<<id<<" "<<stamp<<" "<<age<<" 0 1 "
                         <<start<<" "<<commit<<"\n";
                release(true);index=0;
            }
        }
        require(id>0 && !index && d.commits==id,"short synthetic trace");
        idle(15000);require(packets==1800*id,"missing synthetic packets");
    }
    void summary(){
        require(!used && d.tx_packets==packets && wire.good(),"undrained TX");
        std::cout<<"TOTAL "<<d.commits<<" "<<d.rejects<<" "<<d.overruns<<" "
                 <<packets<<" "<<d.tx_discards<<" "<<partials<<" "<<unsigned(d.peak_slots)
                 <<" "<<min_spacing<<" "<<stalls<<"\n";
    }
};

int main(int argc,char **argv){
    try{
        require(argc==2,"scenario required");
        std::string mode(argv[1]);
        Sim s(argv[1]);
        if(mode=="live"){
            s.live(10);s.until(s.base+1728*750);
            s.live(11,720,0,true);s.until(s.base+1728*(750+744));
            s.live(12,720,16);s.until(s.base+1728*(750+744*2));s.idle(12000);
            require(s.packets==5400 && !s.d.rejects,"LIVE packet count");
        }else if(mode=="still" || mode=="raw"){
            s.snapshot(mode=="raw");s.idle(12000);require(s.packets==5040,"STILL packet count");
        }else if(mode=="fault")s.stress();
        else if(mode=="core")s.replay();
        else require(false,"bad mode");
        s.summary();return 0;
    }catch(const std::exception &e){
        std::cerr<<e.what()<<"\n";return 1;
    }
}
