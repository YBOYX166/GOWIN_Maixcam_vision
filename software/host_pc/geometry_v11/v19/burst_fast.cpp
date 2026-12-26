// Read-only OSC9 VGA inputs. One AVX2 lane per pixel, all eight exposures.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace {
using Byte = std::uint8_t;
using Word = std::uint16_t;
using Vec = __m256i;
constexpr int W = 640, H = 480, N = W*H;
// The only valid codes are [1,6143]. This sentinel is separated by more
// than 24 codes from every valid code and all differences fit signed i16.
constexpr int bad = 16384;

inline Vec fill(int x) { return _mm256_set1_epi16(short(x)); }
inline Vec gt(Vec a, Vec b) { return _mm256_cmpgt_epi16(a, b); }
inline Vec eq(Vec a, Vec b) { return _mm256_cmpeq_epi16(a, b); }
inline Vec both(Vec a, Vec b) { return _mm256_and_si256(a, b); }
inline Vec diff(Vec a, Vec b) { return _mm256_abs_epi16(_mm256_sub_epi16(a, b)); }
inline Vec choose(Vec a, Vec b, Vec mask) { return _mm256_blendv_epi8(a, b, mask); }
inline void swap_order(Vec& a, Vec& b) {
    const Vec lo = _mm256_min_epi16(a, b);
    b = _mm256_max_epi16(a, b);
    a = lo;
}
inline void sort4(Vec* a) {
    swap_order(a[0], a[1]); swap_order(a[2], a[3]);
    swap_order(a[0], a[2]); swap_order(a[1], a[3]);
    swap_order(a[1], a[2]);
}
inline void merge(Vec* a) {
    std::swap(a[4], a[7]); std::swap(a[5], a[6]);
    for (int i = 0; i < 4; ++i) swap_order(a[i], a[4+i]);
    for (int k = 0; k < 8; k += 4) {
        swap_order(a[k], a[k+2]); swap_order(a[k+1], a[k+3]);
        swap_order(a[k], a[k+1]); swap_order(a[k+2], a[k+3]);
    }
}
inline void store(Byte* dst, Vec v) {
    const auto bytes = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), bytes);
}
inline Vec mean(Vec s) {
    const Vec odd = both(_mm256_srli_epi16(s, 3), fill(1));
    return _mm256_srli_epi16(_mm256_add_epi16(s, _mm256_add_epi16(fill(3), odd)), 3);
}

// packus_epi32 packs each 128-bit half independently. The first gather
// contains pixels 0..3 and 8..11. The second fills the complementary lanes.
template<int shift>
inline Vec field(Vec a, Vec b) {
    const Vec mask = _mm256_set1_epi32(shift == 16 ? 65535 : 255);
    return _mm256_packus_epi32(both(_mm256_srli_epi32(a, shift), mask),
                               both(_mm256_srli_epi32(b, shift), mask));
}
inline Vec gather(const Byte* p) {
    const Vec steps = _mm256_setr_epi32(0, 7, 14, 21, 56, 63, 70, 77);
    return _mm256_i32gather_epi32(reinterpret_cast<const int*>(p), steps, 1);
}

template<int slot, int first, int length>
inline Vec vote(const Vec* sorted, const Vec* raw, const Vec* strong, Word* med, Byte* masks) {
    constexpr int last = first+length-1;
    Vec n = fill(0), hits = fill(0), pairs = fill(0);
    for (int i = first; i <= last; ++i) {
        n = _mm256_sub_epi16(n, gt(fill(bad), strong[i]));
        hits = _mm256_sub_epi16(hits, gt(fill(16), diff(raw[last], raw[i])));
    }
    Vec pick = sorted[first];
    for (int j = 1; j <= length/2; ++j)
        pick = choose(pick, sorted[first+j], gt(n, fill(2*j-1)));
    for (int i = first; i <= last; ++i)
        pairs = _mm256_sub_epi16(pairs, gt(fill(17), diff(strong[i], pick)));
    const Vec valid = gt(n, fill(0));
    _mm256_storeu_si256(reinterpret_cast<Vec*>(med+slot*N), choose(fill(-1), pick, valid));
    store(masks+slot*N, both(fill(1), both(valid, gt(pairs, fill(length/2-1)))));
    store(masks+(slot+3)*N, both(hits, both(gt(fill(bad), strong[last]), gt(hits, fill(2)))));
    return pick;
}

inline bool frames_ok(const Byte* const* frames, std::size_t count, std::size_t bytes) {
    if (!frames || count != 8 || bytes != 7*N) return false;
    for (int t = 0; t < 8; ++t) if (!frames[t]) return false;
    return true;
}
} // namespace

extern "C" __declspec(dllexport)
int burst_votes(const Byte* const* frames, std::size_t count, std::size_t bytes,
                Word* med, std::size_t words, Byte* masks, std::size_t total) {
    if (!frames_ok(frames, count, bytes) || !med || !masks || words != 3*N || total != 9*N)
        return -1;
    static_assert(N%16 == 0, "complete VGA blocks");
    for (int p = 0; p < N; p += 16) {
        Vec raw[8], strong[8], sorted[8], left = fill(0), right = fill(0);
        for (int t = 0; t < 8; ++t) {
            const Byte* a = frames[t]+7*p;
            // Read bytes 2..5 and 3..6. No over-read on the last pixel.
            const Vec x = gather(a+2), y = gather(a+30);
            left = _mm256_add_epi16(left, field<0>(x, y));
            right = _mm256_add_epi16(right, field<8>(x, y));
            const Vec q = field<16>(x, y);
            const Vec c = field<24>(gather(a+3), gather(a+31));
            const Vec reliable = both(both(gt(q, fill(0)), gt(fill(6144), q)),
                                      eq(both(c, fill(0x12)), fill(2)));
            raw[t] = choose(fill(bad), q, reliable);
            strong[t] = choose(fill(bad), raw[t], eq(both(c, fill(192)), fill(192)));
            sorted[t] = strong[t];
        }
        store(masks+p+7*N, mean(left));
        store(masks+p+8*N, mean(right));
        sort4(sorted); sort4(sorted+4);
        vote<1,0,4>(sorted, raw, strong, med+p, masks+p);
        vote<2,4,4>(sorted, raw, strong, med+p, masks+p);
        merge(sorted);
        const Vec pick = vote<0,0,8>(sorted, raw, strong, med+p, masks+p);
        Vec u = fill(0), v = fill(0);
        for (int t = 0; t < 4; ++t) {
            u = _mm256_sub_epi16(u, gt(fill(25), diff(strong[t], pick)));
            v = _mm256_sub_epi16(v, gt(fill(25), diff(strong[t+4], pick)));
        }
        const Vec shared = both(gt(u, fill(0)), gt(v, fill(0)));
        const Vec repeat = both(gt(fill(bad), pick), gt(_mm256_add_epi16(u, v), fill(2)));
        store(masks+p+6*N, both(fill(1), both(shared, repeat)));
    }
    return 0;
}

// Read original disparity words at exactly the projected face addresses.
// Neither half-window may use another half's samples or any reduced depth.
extern "C" __declspec(dllexport)
int burst_face(const Byte* const* frames, std::size_t count, std::size_t bytes,
               const std::ptrdiff_t* ids, std::size_t n, const double* predicted,
               std::size_t length, double* work, std::size_t capacity,
               double* output, std::size_t entries) {
    if (!frames_ok(frames, count, bytes) || !ids || !predicted || !work || !output
        || n < 1 || n > N || n != length || capacity != 4*n || entries != 8) return -1;
    for (std::size_t i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= N || !std::isfinite(predicted[i])) return -2;
    constexpr int across = (W+10)/11;
    for (int half = 0; half < 2; ++half) {
        Byte grid[across*((H+10)/11)] = {};
        int eligible = 0, hit = 0, cells = 0, used = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const int p = int(ids[i]);
            int matches = 0, valid = 0;
            for (int t = 4*half; t < 4*half+4; ++t) {
                const auto raw = frames[t]+7*p;
                const int q = raw[4]+(raw[5]<<8);
                if (q > 0 && q < 6144 && (raw[6] & 0xd2) == 0xc2) {
                    const double error = std::abs(double(q)/64.-predicted[i]);
                    work[used+valid++] = error;
                    matches += error < .75;
                }
            }
            if (valid >= 2) {
                ++eligible;
                used += valid;
            }
            if (matches >= 2) {
                ++hit;
                auto& seen = grid[(p/W/11)*across + p%W/11];
                cells += !seen;
                seen = 1;
            }
        }
        double median = 0.;
        if (used) {
            auto mid = work + used/2;
            std::nth_element(work, mid, work+used);
            median = *mid;
            if (!(used & 1)) median = (median+*std::max_element(work, mid))*.5;
        }
        output[half*4] = eligible;
        output[half*4+1] = hit;
        output[half*4+2] = cells;
        output[half*4+3] = median;
    }
    return 0;
}
