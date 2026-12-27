// Offline loopback only. The wire file is already hash-reviewed and supplies
// the same CRC function as the decoder. Do not send images outside localhost.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#include <winsock2.h>
#include <windows.h>
#include <algorithm>
#include <array>
#include <vector>
#include "wire_native.cpp"

namespace {
using u64=std::uint64_t;
// One per carrier, fully resident before measurement.
struct Job { const byte* live; const byte* replay; u32 count; u32 seq; };
struct Span {
    double expected,first,last,done,lag,prepare,wait,send,gap;
};
struct Summary {
    double frequency,start,stop,period,cpu;
    u64 count,sleeps,blocks;
};
constexpr double PERIOD=3024.*750./94400000.;
constexpr double ONWIRE=1418./125000000.;
static_assert(sizeof(Job)==24 && sizeof(Span)==72 && sizeof(Summary)==64,"Win64");
inline u64 now(){
    LARGE_INTEGER t;QueryPerformanceCounter(&t);
    return u64(t.QuadPart);
}
inline double cpu(){
    FILETIME a,b,k,u;
    if(!GetThreadTimes(GetCurrentThread(),&a,&b,&k,&u))return -1.;
    ULARGE_INTEGER x,y;
    x.LowPart=k.dwLowDateTime; x.HighPart=k.dwHighDateTime;
    y.LowPart=u.dwLowDateTime; y.HighPart=u.dwHighDateTime;
    return double(x.QuadPart+y.QuadPart)/1.e7;
}
inline void stamp(byte* q,u32 seq){
    const u64 scale=27000000ull*3024*750;
    const u64 tick=(u64(seq)*scale+47200000)/94400000;
    for(unsigned i=0;i<4;i++)q[7-i]=byte(seq>>(8*i));
    for(unsigned i=0;i<8;i++)q[31-i]=byte(tick>>(8*i));
    // Per-eye 27 MHz rounded line period and a real signed skew.
    q[40]=q[42]=3; q[41]=q[43]=97;
    const auto c=checksum(q);
    for(unsigned i=0;i<4;i++)q[LEN-1-i]=byte(c>>(8*i));
}
struct Slot {
    std::vector<byte> data;
    u64 work=0;
    Slot():data(1992*LEN){}
    void load(const Job& j){
        auto t=now();
        u32 n=0, extra=0;
        for(u32 k=0;k<LIVE;++k){
            byte* q=data.data()+(n++)*LEN;
            std::memcpy(q,j.live+k*LEN,LEN);
            stamp(q,j.seq);
            if(extra<j.count && k%9==8){
                q=data.data()+(n++)*LEN;
                std::memcpy(q,j.replay+(extra++)*LEN,LEN);
                stamp(q,be32(q+4));
            }
        }
        work=now()-t;
    }
};
struct Pipeline {
    HANDLE start=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    HANDLE done=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    HANDLE thread=nullptr;
    const Job* job=nullptr;
    Slot slots[2];
    Slot* target=nullptr;
    static DWORD WINAPI run(LPVOID ctx){
        auto* p=static_cast<Pipeline*>(ctx);
        while(WaitForSingleObject(p->start,INFINITE)==WAIT_OBJECT_0 && p->job){
            p->target->load(*p->job);
            SetEvent(p->done);
        }
        return 0;
    }
    Pipeline(){
        if(start && done)thread=CreateThread(nullptr,0,run,this,0,nullptr);
    }
    bool pending=false;
    void post(const Job* j,u32 slot){
        job=j; target=&slots[slot]; pending=true;
        SetEvent(start);
    }
    void join(){
        WaitForSingleObject(done,INFINITE);
        pending=false;
    }
    ~Pipeline(){
        if(thread){
            if(pending)join();
            job=nullptr;
            SetEvent(start);
            WaitForSingleObject(thread,INFINITE);
            CloseHandle(thread);
        }
        if(start)CloseHandle(start);
        if(done)CloseHandle(done);
    }
};
bool loopback(SOCKET s){
    sockaddr_in a{},b{};int n=sizeof(a),m=sizeof(b);
    return !getpeername(s,reinterpret_cast<sockaddr*>(&a),&n) &&
        !getsockname(s,reinterpret_cast<sockaddr*>(&b),&m) &&
        a.sin_family==AF_INET && b.sin_family==AF_INET &&
        ntohl(a.sin_addr.s_addr)==INADDR_LOOPBACK && ntohl(b.sin_addr.s_addr)==INADDR_LOOPBACK;
}
struct Clock {
    HANDLE handle=nullptr;
    double hz,margin=.000125;
    u64 sleeps=0;
    explicit Clock(double h,bool gentle):hz(h){
        // Per-handle only. Never change global timer resolution or priority.
        if(gentle) handle=CreateWaitableTimerExW(nullptr,nullptr,2,TIMER_ALL_ACCESS);
    }
    ~Clock(){if(handle)CloseHandle(handle);}
    u64 wait(double deadline){
        const auto end=u64(deadline+.5);
        u64 cur=now();
        if(handle && deadline-cur>hz*(margin+.000080)){
            LARGE_INTEGER rel;
            rel.QuadPart=-LONGLONG(((deadline-cur)/hz-margin)*1.e7);
            if(SetWaitableTimer(handle,&rel,0,nullptr,nullptr,FALSE)){
                WaitForSingleObject(handle,1000);
                ++sleeps;
                cur=now();
                if(cur>end)margin=std::min(.0006,margin+(cur-end)/hz+.000015);
            }
        }
        while(cur<end){
            YieldProcessor();
            cur=now();
        }
        return cur;
    }
};
}

extern "C" __declspec(dllexport) int pace(u64 sock,const Job* jobs,u32 n,
                                         Span* stats,Summary* summary,u32 gentle){
    SOCKET s=SOCKET(sock);
    if(!jobs || !stats || !summary || n<1 || n>2500 || !loopback(s))return -1;
    LARGE_INTEGER f;
    if(!QueryPerformanceFrequency(&f))return -2;
    const double hz=double(f.QuadPart);
    Clock timer(hz,gentle!=0);
    Pipeline queue;
    if(!queue.thread)return -6;
    for(u32 i=0;i<n;i++){
        const auto& j=jobs[i];
        if(!j.live || j.seq!=i+1 || (j.count && (!j.replay || j.count!=192)))return -3;
    }
    queue.post(jobs,0);
    const auto base=now()+u64(.050*hz);
    *summary=Summary{hz,base/hz,0.,PERIOD,cpu(),0,0,0};
    double first_deadline=double(base);
    u64 previous=0;
    for(u32 i=0;i<n;i++){
        const auto& j=jobs[i];
        Span a{};
        a.expected=base/hz+PERIOD*i;
        queue.join();
        auto& batch=queue.slots[i%2];
        a.prepare=batch.work/hz;
        if(i+1<n)queue.post(&jobs[i+1],(i+1)%2);
        u32 total=LIVE+j.count, off=0;
        double start=first_deadline;
        while(off<total){
            const u32 used=std::min(total-off,40u);
            // A grant may only be handed to the kernel once its first
            // datagram is due. The tiny FIFO can drain delayed writes
            // in order. No frame can start before the previous period ends.
            const double due=start+off*ONWIRE*hz;
            const u64 t1=now();
            const u64 t2=timer.wait(due);
            int ret=send(s,reinterpret_cast<const char*>(batch.data.data()+off*LEN),int(used*LEN),0);
            off+=used;
            const u64 t3=now();
            if(ret==SOCKET_ERROR)return WSAGetLastError();
            if(ret!=int(used*LEN))return -4;
            if(!a.first){
                start=double(t2);
                a.first=start/hz;
            }
            a.last=t3/hz;
            a.lag=std::max(a.lag,(t2-due)/hz);
            a.wait=std::max(a.wait,double(t2-t1)/hz);
            a.send=std::max(a.send,double(t3-t2)/hz);
            if(previous)a.gap=std::max(a.gap,double(t2-previous)/hz);
            previous=t2;
            // Never accelerate to recover a lost period. No gaps removed.
            summary->count+=used;
            ++summary->blocks;
        }
        first_deadline=start+PERIOD*hz;
        a.done=first_deadline/hz;
        stats[i]=a;
    }
    summary->stop=timer.wait(first_deadline)/hz;
    summary->sleeps=timer.sleeps;
    summary->cpu=cpu()-summary->cpu;
    return 0;
}
