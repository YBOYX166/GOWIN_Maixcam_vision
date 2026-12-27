// Compiled after the existing, version-checked single socket OSH4 IOCP body.
// Dispatch only by the same hint as link.Duplex. Never rewrite a datagram.
// Return the LIVE length. The output buffer is used only for mixed batches.
API int hd_partition(const Packet* src,unsigned n,Packet* dst) {
    if(!src || !dst || src==dst || n>256)return -1;
    unsigned normal=0;
    for(unsigned i=0;i<n;++i)normal+=(src[i].data[44]&2)==0;
    if(!normal || normal==n)return int(normal);
    unsigned a=0,b=normal;
    for(unsigned i=0;i<n;++i){
        const auto& p=src[i];
        dst[(p.data[44]&2)?b++:a++]=p;
    }
    return int(normal);
}
