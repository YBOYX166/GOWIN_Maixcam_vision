// Independent OSR3/V5 gather. Produces the original 5-byte taps required by
// collect.cpp. First, final, discontinuous or duplicate packets stay in Python.
// This translation unit neither receives UDP nor publishes frame data.
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstddef>

namespace {
using byte = uint8_t;
constexpr unsigned Blocks=1067, Tail=Blocks-1, Payload=1424, Side=96;
constexpr unsigned Pairs=144, LastPairs=96, Start=32+Side;
constexpr unsigned Samples=640*480, Points=12792*8;
struct Datagram { double t; uint32_t size, peer; byte data[1440]; };
static_assert(sizeof(Datagram)==1456 && offsetof(Datagram,data)==16, "queue ABI");
static_assert(2*(Pairs*Tail+LastPairs)==Samples && Tail*Side==Points, "VGA");
static_assert(Payload==Start+Pairs*9, "payload");

inline bool symbol(unsigned v, byte* d) noexcept {
    unsigned q, c;
    if (v<=0xc007fu) {
        q=v>>7;
        if (q==6144) q=65535;
        c=(v&127u)<<1;
    } else if (v>=0xe0010u && v<=0xf7fffu) {
        q=(v>>4)&8191u;
        c=0x43u|((v&8u)<<4)|((v&4u)<<3)|((v&3u)<<2);
    } else return false;
    d[2]=byte(q); d[3]=byte(q>>8); d[4]=byte(c);
    return true;
}

inline bool restore(const byte* p, unsigned count, byte* d) noexcept {
    for (unsigned j=0;j<count;++j,p+=9,d+=10) {
        // No unaligned over-read, even on the very last 9-byte pair.
        const unsigned lo=p[2]|(unsigned(p[3])<<8)|((p[4]&15u)<<16);
        const unsigned hi=(p[6]>>4)|(unsigned(p[7])<<4)|(unsigned(p[8])<<12);
        if (!symbol(lo,d) || !symbol(hi,d+5)) return false;
        d[0]=p[0]; d[1]=p[1];
        d[5]=byte((p[4]>>4)|(p[5]<<4));
        d[6]=byte((p[5]>>4)|(p[6]<<4));
    }
    return true;
}
}

// The single-packet caller uses a private scratch buffer. A failure may leave
// an uncommitted prefix and must never be treated as a received packet.
extern "C" __declspec(dllexport) int pg_osr3_unpack(
    const byte* p, unsigned bytes, byte* d, unsigned capacity) noexcept {
    if (!p || !d || (bytes!=9*Pairs && bytes!=9*LastPairs) || capacity<bytes/9*10)
        return -1;
    return restore(p,bytes/9,d)?0:1;
}

extern "C" __declspec(dllexport) unsigned pg_osr3_span(
    const Datagram* input, unsigned n, const byte* header, unsigned start,
    double t0, double limit, byte* body, unsigned len, byte* points,
    unsigned side_len, byte* seen, unsigned blocks) noexcept {
    if (!input || !header || !body || !points || !seen || !n || n>256 ||
        blocks!=Blocks || len!=Samples*5 || side_len!=Points ||
        !start || start>=Tail || n>Tail-start || !std::isfinite(t0) ||
        !(limit>=.02 && limit<=.65) || std::memcmp(header,"OSR3",4) ||
        header[30]!=9 || header[31]!=5) return 0;
    unsigned k=0;
    for (;k<n;++k) {
        const Datagram& packet=input[k];
        const byte* p=packet.data;
        const unsigned i=start+k;
        if (packet.peer!=1 || packet.size!=Payload || seen[i] ||
            !(packet.t>=t0 && packet.t-t0<=limit) ||
            ((unsigned(p[8])<<8)|p[9])!=i || std::memcmp(p,header,8) ||
            std::memcmp(p+10,header+10,22)) break;
        if (!restore(p+Start,Pairs,body+i*(Pairs*10))) break;
        std::memcpy(points+i*Side,p+32,Side);
        seen[i]=1;
    }
    // On any interrupted span, Python examines that same datagram, including
    // a reserved symbol halfway through an otherwise legal wide packet.
    return k;
}
