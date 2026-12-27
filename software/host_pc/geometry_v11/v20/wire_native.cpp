// OSH4 gather acceleration. Bounded contiguous interior runs only.
// Start, reordered packets, conflicts, timeouts and terminal certificates
// always go through the reference state machine. C ABI for Win64 IOCP.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using byte = std::uint8_t;
using u32 = std::uint32_t;
struct Datagram { double t; u32 size, peer; byte data[1440]; };
static_assert(sizeof(Datagram) == 1456 && offsetof(Datagram, data) == 16, "IOCP ABI");
constexpr u32 N = 1280 * 720;
constexpr u32 PAY = 1280;
constexpr u32 BODY = 64 + PAY;
constexpr u32 LEN = BODY + 4;
constexpr u32 LIVE = 1800;
constexpr u32 STILL = 5040;

struct Table {
    u32 row[8][256];
    Table() {
        for (u32 i=0; i<256; ++i) {
            u32 c=i;
            for (int j=0; j<8; ++j) c = (c>>1) ^ ((0u-(c&1u)) & 0xedb88320u);
            row[0][i]=c;
        }
        for (int j=1; j<8; ++j)
            for (u32 i=0; i<256; ++i) {
                const auto c=row[j-1][i];
                row[j][i]=row[0][c&255]^(c>>8);
            }
    }
};
const Table table{};

inline u32 checksum(const byte* p) {
    const auto& r=table.row;
    u32 v=0xffffffffu;
    for (u32 j=0; j<BODY; j+=8) {
        u32 x;
        std::memcpy(&x, p+j, 4);
        x ^= v;
        v = r[7][x&255] ^ r[6][(x>>8)&255] ^ r[5][(x>>16)&255] ^ r[4][x>>24] ^
            r[3][p[j+4]] ^ r[2][p[j+5]] ^ r[1][p[j+6]] ^ r[0][p[j+7]];
    }
    return ~v;
}
inline u32 be32(const byte* p) {
    return (u32(p[0])<<24)|(u32(p[1])<<16)|(u32(p[2])<<8)|p[3];
}
inline u32 le16(const byte* p) { return u32(p[0]) | (u32(p[1])<<8); }
}

extern "C" __declspec(dllexport) u32 osh4_span(
    const Datagram* src, u32 n, const byte* header, u32 first,
    double last, double until, byte* dest, u32 bytes, byte* seen, u32 blocks) {
    if (!src || !header || !dest || !seen || (blocks != LIVE && blocks != STILL) ||
        bytes != blocks*PAY || first >= blocks || n >= blocks-first || n > 256 ||
        (header[44] & 1)) return 0;
    u32 j=0;
    for (; j<n; ++j) {
        const auto& s=src[j];
        const byte* p=s.data;
        const u32 k=first+j;
        if (!(s.t>=last && s.t<=until) || s.size!=LEN || s.peer!=1 || seen[k] ||
            p[8]!=(k>>8) || p[9]!=(k&255) ||
            std::memcmp(p,header,8) || std::memcmp(p+10,header+10,54) ||
            checksum(p)!=be32(p+BODY)) break;
        std::memcpy(dest+k*PAY,p+64,PAY);
        seen[k]=1;
        last=s.t;
    }
    return j;
}

extern "C" __declspec(dllexport) int osh4_restore(
    const byte* src, u32 bytes, std::uint16_t* q, byte* c, byte* keep, byte* preview,
    u32 n, u32 invalid, u32 excluded) {
    if (!src || !keep || n!=N) return -1;
    u32 bad=0, out=0, illegal=0;
    if (bytes==PAY*LIVE) {
        if (!q || !c || !preview) return -1;
        for (u32 i=0; i<N; i+=2, src+=5) {
            const u32 y=src[4];
            preview[i]=(y&15)*17;
            preview[i+1]=(y>>4)*17;
            for (int j=0;j<2;++j) {
                const auto w=le16(src+2*j);
                const auto code=w&8191;
                illegal |= (code>6144);
                q[i+j]=code==6144 ? 65535 : code;
                c[i+j]=((w>>12)&2)|((w>>10)&16)|((w>>8)&128);
                const bool ok=code>0 && code<6144;
                const bool valid=ok && (w&0x6000)==0x2000;
                keep[i+j]=valid;
                bad+=!ok;
                out+=!valid;
            }
        }
    } else if (bytes==PAY*STILL) {
        for (u32 i=0; i<N; ++i, src+=7) {
            const u32 code=le16(src+4);
            illegal |= (code>=6144 && code!=65535);
            const bool ok=code>0 && code<6144;
            const bool valid=ok && (src[6]&18)==2;
            keep[i]=valid;
            bad+=!ok;
            out+=!valid;
        }
    } else return -1;
    return illegal ? 1 : (bad!=invalid || out!=excluded ? 2 : 0);
}

// Re-create the compact LIVE body from an earlier STILL exposure.
extern "C" __declspec(dllexport) int osh4_reduce(
    const byte* src, u32 bytes, byte* dst, u32 n) {
    if (!src || !dst || bytes!=STILL*PAY || n!=LIVE*PAY) return -1;
    for (u32 i=0;i<N;i+=2,src+=14,dst+=5) {
        for (int j=0;j<2;++j) {
            const u32 q=le16(src+4+7*j), c=src[6+7*j];
            if (q>=6144 && q!=65535) return 1;
            const u32 w=(q==65535 ? 6144 : q) |
                ((c&2)<<12) | ((c&16)<<10) | ((c&128)<<8);
            dst[2*j]=w&255;
            dst[2*j+1]=w>>8;
        }
        dst[4]=(src[2]>>4)|(src[9]&240);
    }
    return 0;
}

// Trusted Q6 -> display BGRX. The code map is built once, with black for
// invalid or excluded pixels. Keep the Q6 input immutable for metrology.
extern "C" __declspec(dllexport) int osh4_raster(
    const std::uint16_t* q, const byte* valid, const u32* palette, u32* pixels, u32 n) {
    if (!q || !valid || !palette || !pixels || n!=N) return -1;
    for (u32 i=0;i<N;++i) pixels[i]=valid[i] ? palette[q[i]] : 0;
    return 0;
}
