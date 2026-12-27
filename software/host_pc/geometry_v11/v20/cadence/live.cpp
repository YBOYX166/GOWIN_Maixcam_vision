// Opaque packed LIVE -> trusted masks and BGRX for the existing Raster.
// No packet-state shortcuts. The caller checks all payload CRCs first.
#include <cstdint>
#include <tmmintrin.h>

namespace {
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
constexpr u32 N = 1280*720;
constexpr u32 BYTES = N*5/2;

inline int sum4(__m128i v) {
    v = _mm_add_epi32(v, _mm_srli_si128(v,8));
    return _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_srli_si128(v,4)));
}
}

extern "C" __declspec(dllexport) int hd_capable() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("ssse3") ? 1 : 0;
}

extern "C" __declspec(dllexport) __attribute__((target("ssse3")))
int hd_live(const u8* src,u32 bytes,u16* q,u8* c,u8* keep,u8* preview,
            u32 n,u32 invalid,u32 excluded) {
    if (!src || !q || !c || !keep || !preview || n != N || bytes != BYTES) return -1;
    const auto zero=_mm_setzero_si128(), one=_mm_set1_epi16(1);
    const auto limit=_mm_set1_epi16(6144);
    const auto lo=_mm_setr_epi8(0,1,2,3,5,6,7,8,-1,-1,-1,-1,-1,-1,-1,-1);
    const auto hi=_mm_setr_epi8(-1,-1,-1,-1,-1,-1,-1,-1,6,7,8,9,11,12,13,14);
    const auto gray=_mm_setr_epi8(0,0,5,5,10,10,15,15,-1,-1,-1,-1,-1,-1,-1,-1);
    auto bad=zero, accepted=zero, legal=zero;
    for (u32 i=0;i<N;i+=8,src+=20) {
        // Both 16-byte loads stay inside these 20 input bytes, even at EOF.
        const auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
        const auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+4));
        const auto data=_mm_or_si128(_mm_shuffle_epi8(a,lo),_mm_shuffle_epi8(b,hi));
        const auto y=_mm_shuffle_epi8(b,gray);
        const auto yl=_mm_and_si128(y,_mm_set1_epi16(15));
        const auto yh=_mm_and_si128(y,_mm_set1_epi16(-4096));
        const auto display=_mm_or_si128(_mm_or_si128(yl,_mm_slli_epi16(yl,4)),
                                         _mm_or_si128(yh,_mm_srli_epi16(yh,4)));
        const auto code=_mm_and_si128(data,_mm_set1_epi16(8191));
        const auto disp=_mm_or_si128(code,_mm_cmpeq_epi16(code,limit));
        const auto conf=_mm_or_si128(
            _mm_and_si128(_mm_srli_epi16(data,12),_mm_set1_epi16(2)),
            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(data,10),_mm_set1_epi16(16)),
                         _mm_and_si128(_mm_srli_epi16(data,8),_mm_set1_epi16(128))));
        bad=_mm_or_si128(bad,_mm_cmpgt_epi16(code,limit));
        const auto ok=_mm_and_si128(_mm_cmpgt_epi16(code,zero),_mm_cmpgt_epi16(limit,code));
        const auto allowed=_mm_cmpeq_epi16(_mm_and_si128(data,_mm_set1_epi16(0x6000)),
                                            _mm_set1_epi16(0x2000));
        const auto valid=_mm_and_si128(ok,allowed);
        legal=_mm_sub_epi32(legal,_mm_madd_epi16(one,ok));
        accepted=_mm_sub_epi32(accepted,_mm_madd_epi16(one,valid));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q+i),disp);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(c+i),_mm_packus_epi16(conf,zero));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(preview+i),display);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(keep+i),
                         _mm_packus_epi16(_mm_and_si128(valid,one),zero));
    }
    if (_mm_movemask_epi8(bad)) return 1;
    return invalid==N-sum4(legal) && excluded==N-sum4(accepted) ? 0 : 2;
}

extern "C" __declspec(dllexport)
int hd_draw(const u16* q,const u8* valid,const u32* palette,u32* pixels,u32 n) {
    if (!q || !valid || !palette || !pixels || n!=N) return -1;
    // A full 65536-entry table makes every u16 safe to address.
    for (u32 i=0;i<N;++i)
        pixels[i]=palette[q[i]] & (0u-u32(valid[i]!=0));
    return 0;
}
