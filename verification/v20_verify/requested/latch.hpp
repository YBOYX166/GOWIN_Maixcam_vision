// Included into the sealed synthetic loopback generator (not a device command).
// A precomputed payload for one of three possible requests is inert until
// the consumer earns a release. Do not send control/history for a missed arm.
struct RequestLatch {
    volatile LONG request[3];
    LONG grants;
    double seen[3];
};
static_assert(sizeof(RequestLatch)==40,"Win64 request ABI");

extern "C" __declspec(dllexport) int authorize(RequestLatch* p,u32 generation,u32 first){
    if (!p || generation<1 || generation>3 || first<2 || first>2500) return 0;
    return InterlockedCompareExchange(p->request+generation-1,LONG(first),0)==0;
}
extern "C" __declspec(dllexport) int armed(RequestLatch* p,u32 first,double at){
    if (!p || p->grants<0 || p->grants>=3 || first<2 || first>2500) return 0;
    const LONG slot=p->grants;
    p->seen[slot]=at;
    if (InterlockedCompareExchange(p->request+slot,0,0)!=LONG(first)){
        p->grants=-1-slot; // terminal; late attempts cannot revive a retired request
        return 0;
    }
    ++p->grants;
    return 1;
}
