// Appended in memory to the pinned Win64 queue and test_terminal_wake.cpp helpers.
// No production test hook, static socket target, image or recorded datagram.
#include <memory>
#include <vector>

namespace {
constexpr Protocol osr3{"OSR3",1424,1067,9,5};
static_assert(sizeof(Stats)==64 && sizeof(Packet)==1456 && offsetof(Packet,data)==16, "IOCP ABI");

void verify_header(bool updated){
    classify(); // Include the three original protocols and their rejection cases.
    for(unsigned flags:{14u,30u}){
        Packet p=make(osr3,true,flags);
        require(terminal_hint(p)==updated,"OSR3 terminal");
        require(!terminal_hint(make(osr3,false,flags)),"ordinary OSR3");
        for(int pos:{0,1,2,3,8,9,10,11,28,29,30,31}){
            Packet wrong=p;
            wrong.data[pos]^=1;
            require(!terminal_hint(wrong),"bad OSR3 header");
        }
        for(unsigned bit:{2u,4u,8u,32u,64u,128u}){
            Packet wrong=p;
            wrong.data[28]^=static_cast<char>(bit);
            require(!terminal_hint(wrong),"wrong OSR3 flags");
        }
        Packet wrong=p;
        --wrong.data[9]; --wrong.data[11];
        require(!terminal_hint(wrong),"consistent but wrong block count");
        wrong=p;wrong.peer=0;
        require(!terminal_hint(wrong),"foreign sender");
        for(unsigned len:{0u,31u,32u,1312u,1423u,1425u,1440u}){
            wrong=p;wrong.size=len;
            require(!terminal_hint(wrong),"wrong OSR3 length");
        }
        p.data[24]^=7; p.data[100]^=4; p.data[1200]^=1;
        require(terminal_hint(p)==updated,"wake must not validate body or CRC");
    }
}

// Reproduce the consumer state immediately after a coalesced event was consumed.
// There is exactly one consumer, no producer and no hardware in this fixture.
void clipped(bool updated){
    std::unique_ptr<Queue,decltype(&release)> q(new Queue(),release);
    q->cap=1024;
    q->q=new Packet[q->cap]();
    q->event=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    require(q->event,"private event");
    std::vector<Packet> out(256);
    require(queue_take(nullptr,out.data(),1)==-WSAEINVAL &&
            queue_take(q.get(),nullptr,1)==-WSAEINVAL &&
            queue_take(q.get(),out.data(),0)==-WSAEINVAL &&
            queue_take(q.get(),out.data(),1025)==-WSAEINVAL,"bad arguments");
    q->error.store(WSAENOBUFS);
    q->wr.store(32);
    require(queue_take(q.get(),out.data(),256)==-WSAENOBUFS && q->rd.load()==0,"error handling");
    q->error.store(0);
    unsigned residuals=0;
    for(unsigned rd:{0u,~0u-10u})for(unsigned batches:{1u,2u})for(unsigned extra=0;extra<=32;++extra){
        unsigned total=batches*256+extra;
        q->rd.store(rd);
        q->wr.store(rd+total);
        Packet plain=make(osr3,false,14),terminal=make(osr3,true,14);
        for(unsigned i=0;i<total;++i){
            // Cover both a terminal and an ordinary clipped last record.
            Packet& p=q->q[(rd+i)&(q->cap-1)];
            p=(i+1==total && batches==1)?terminal:plain;
            p.seconds=i;
            std::memcpy(p.data+4,&i,sizeof(i));
        }
        require(SetEvent(q->event) && SetEvent(q->event) &&
                WaitForSingleObject(q->event,0)==WAIT_OBJECT_0 &&
                WaitForSingleObject(q->event,0)==WAIT_TIMEOUT,"coalesced signal");
        unsigned taken=0;
        while(taken<total){
            int n=queue_take(q.get(),out.data(),256);
            unsigned want=total-taken>256 ? 256 : total-taken;
            require(n==int(want),"wrong take length");
            for(unsigned i=0;i<want;++i){
                Packet& p=q->q[(rd+taken+i)&(q->cap-1)];
                require(!std::memcmp(&p,&out[i],sizeof(p)),"clipped record order or bytes");
            }
            taken+=want;
            unsigned left=total-taken;
            bool short_tail=left && left<32;
            DWORD event=WaitForSingleObject(q->event,0);
            require(event==(short_tail && updated?WAIT_OBJECT_0:WAIT_TIMEOUT),"residual event");
            if(short_tail){
                ++residuals;
                // Restore the probed event. For the baseline this supplies the
                // missing wake explicitly so no wall-clock timing is inferred.
                require(SetEvent(q->event),"restore probe");
            }
        }
        require(q->rd.load()==q->wr.load(),"unread records");
    }
    require(residuals==124,"missing residual case");
    std::printf("memory %s terminal=%d residual_events=%u/124 controls=8\n",
                updated?"ready3":"baseline",int(updated),updated?residuals:0);
}

void local_three(){
    Net net;
    Local rx,tx,other;
    Queue* q=static_cast<Queue*>(queue_open(rx.fd,INADDR_LOOPBACK,ntohs(tx.addr.sin_port),16384,256));
    require(q,"open queue");
    unsigned sent=0,events=0;
    try {
        auto push=[&](Packet p,bool wake,bool foreign=false){
            auto fd=foreign?other.fd:tx.fd;
            require(sendto(fd,p.data,int(p.size),0,reinterpret_cast<sockaddr*>(&rx.addr),
                    sizeof(rx.addr))==int(p.size),"loopback send");
            ++sent;
            auto stop=GetTickCount64()+2000;
            while(q->wr.load(std::memory_order_acquire)<sent && !q->error.load() &&
                  GetTickCount64()<stop)Sleep(1);
            require(q->wr.load()==sent && !q->error.load(),"queue stalled");
            auto signal=WaitForSingleObject(q->event,wake?1000:10);
            require(signal==(wake?WAIT_OBJECT_0:WAIT_TIMEOUT),"unexpected IOCP signal");
            if(wake){
                ++events;
                require(SetEvent(q->event),"restore wake probe");
            }
            Packet out{};
            require(queue_take(q,&out,1)==1 && out.peer==unsigned(!foreign) && out.size==p.size &&
                    !std::memcmp(out.data,p.data,p.size),"wrong peer or datagram");
            for(unsigned j=out.size;j<PAYLOAD;++j)require(!out.data[j],"stale padding");
        };
        for(unsigned i=1;i<=31;++i){
            auto p=make(osr3,true,i%2?14:30);
            p.data[7]=static_cast<char>(i);
            push(p,true);
        }
        push(make(osr3,false,14),true);  // ordinary packet at batch boundary
        push(make(osr3,true,14),false,true);
        auto bad=make(osr3,true,14);
        bad.data[31]^=1;
        push(bad,false);
        push(make(osr3,true,14),true);
        push(make(osr3,false,14),false); // late nonterminal retains batching
        for(auto mode:modes)push(make(mode,true,14),true);
    } catch(...) {
        queue_close(q,nullptr);
        throw;
    }
    Stats stats{};
    int peak=queue_close(q,&stats);
    require(peak==1 && stats.packets==sent && !stats.unexpected && !stats.partial &&
            sent==39 && events==36,"incorrect close receipt");
    std::puts("loopback IOCP packets=39 events=36 legacy=3 foreign=1 late_ordinary=1");
}
}

int main(int argc,char** argv){
    try {
        require(argc==2,"expected one mode");
        bool baseline=!std::strcmp(argv[1],"--baseline");
        bool local=!std::strcmp(argv[1],"--loopback");
        require(baseline || local || !std::strcmp(argv[1],"--memory"),"invalid mode");
        verify_header(!baseline);
        clipped(!baseline);
        if(local)local_three();
        return 0;
    } catch(const std::exception& e){
        std::fprintf(stderr,"ready3 failure: %s\n",e.what());
        return 1;
    }
}
