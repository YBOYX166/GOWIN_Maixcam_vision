// Seven-byte STILL input. Load four pairs of pixels per iteration without
// reading beyond the last input byte. No datagram parsing or claims here.
#include <cstdint>
#include <tmmintrin.h>

namespace {
using u8=std::uint8_t;
using u32=std::uint32_t;
inline int total(__m128i x){
    x=_mm_add_epi32(x,_mm_srli_si128(x,8));
    return _mm_cvtsi128_si32(_mm_add_epi32(x,_mm_srli_si128(x,4)));
}
}

extern "C" __declspec(dllexport) __attribute__((target("ssse3")))
int hd_rows(const u8* p,u32 bytes,u8* keep,u32 count,u32* stats){
    if(!p || !keep || !stats || count==0 || count>1280*720 ||
       (count%1280)!=0 || bytes!=count*7)return -1;
    const auto lo=_mm_setr_epi8(4,5,11,12,6,-1,13,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const auto hi=_mm_setr_epi8(6,7,13,14,8,-1,15,-1,-1,-1,-1,-1,-1,-1,-1,-1);
    const auto zero=_mm_setzero_si128(),one=_mm_set1_epi16(1);
    const auto neg=_mm_set1_epi16(-1),limit=_mm_set1_epi16(6144);
    auto valid=zero,accepted=zero,bad=zero;
    for(u32 i=0;i<count;i+=8,p+=56){
        const auto a=_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)),lo);
        const auto b=_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+14)),lo);
        const auto c=_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+28)),lo);
        const auto d=_mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+40)),hi);
        const auto p03=_mm_unpacklo_epi32(a,b),p47=_mm_unpacklo_epi32(c,d);
        const auto q=_mm_unpacklo_epi64(p03,p47),conf=_mm_unpackhi_epi64(p03,p47);
        const auto good=_mm_and_si128(_mm_cmpgt_epi16(q,zero),_mm_cmpgt_epi16(limit,q));
        const auto gap=_mm_or_si128(_mm_cmpeq_epi16(q,zero),_mm_cmpeq_epi16(q,neg));
        bad=_mm_or_si128(bad,_mm_andnot_si128(_mm_or_si128(good,gap),neg));
        const auto bits=_mm_and_si128(conf,_mm_set1_epi16(0x12));
        const auto trusted=_mm_and_si128(good,_mm_cmpeq_epi16(bits,_mm_set1_epi16(2)));
        valid=_mm_sub_epi32(valid,_mm_madd_epi16(one,good));
        accepted=_mm_sub_epi32(accepted,_mm_madd_epi16(one,trusted));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(keep+i),
                         _mm_packus_epi16(_mm_and_si128(trusted,one),zero));
    }
    stats[0]=_mm_movemask_epi8(bad)!=0;
    stats[1]=count-total(valid);
    stats[2]=count-total(accepted);
    return 0;
}
