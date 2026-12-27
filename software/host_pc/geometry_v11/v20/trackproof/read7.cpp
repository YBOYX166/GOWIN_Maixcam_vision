// Expand two sensor photos and the exact OSH4 representation from a
// seven-byte OHX1 record. CPU only. No parsing, CRC or acceptance decisions.
#include <cstdint>

using byte = std::uint8_t;
using u32 = std::uint32_t;

namespace {
inline unsigned sample(const byte *p, byte trusted, int index, byte *packet,
                       u32& illegal, u32& gap, u32& excluded, u32& disagree) {
    const unsigned q = p[4] | unsigned(p[5]) << 8;
    const unsigned c = p[6];
    const bool valid = q != 0 && q < 6144;
    const bool good = valid && (c & 0x12u) == 2;
    illegal |= q >= 6144 && q != 65535;
    gap += !valid;
    excluded += !good;
    disagree |= (trusted != 0) != good;
    const unsigned v = (q == 65535 ? 6144 : q) |
        ((c & 2u)<<12) | ((c & 16u)<<10) | ((c & 128u)<<8);
    packet[index] = byte(v);
    packet[index+1] = byte(v>>8);
    return p[2];
}
}

extern "C" __declspec(dllexport)
int check_pairs(const byte* source, u32 bytes, const byte* trust, u32 count,
                byte* packets, u32 live_size, byte* eyes, u32 eye_size,
                u32* status, u32 capacity) {
    if (!source || !trust || !packets || !eyes || !status ||
        count != 1280*720 || bytes != count*7 || live_size != count/2*5 ||
        eye_size != 2*count || capacity != 4) return -1;
    u32 bad=0, missing=0, excluded=0, mismatch=0;
    for (u32 k=0;k<count;k+=2,source+=14,packets+=5) {
        unsigned a=sample(source, trust[k], 0, packets, bad, missing, excluded, mismatch);
        unsigned b=sample(source+7, trust[k+1], 2, packets, bad, missing, excluded, mismatch);
        packets[4]=byte((a>>4)|(b&0xf0u));
        eyes[k]=source[0];
        eyes[k+1]=source[7];
        eyes[k+count]=source[1];
        eyes[k+count+1]=source[8];
    }
    status[0]=bad;
    status[1]=missing;
    status[2]=excluded;
    status[3]=mismatch;
    return 0;
}
