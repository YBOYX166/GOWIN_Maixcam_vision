// Exact 6x6 optical / closer-ray evidence for LocalChange. No pose decision.
#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace {
constexpr int stride = 640, height = 480;
using u8 = std::uint8_t;
using u16 = std::uint16_t;

// delta is signed. int(np.median([-2, -1])) truncates toward zero, not -inf.
int median(const u8* image, const u8* anchor, const u8* inside, int w, int h) {
    int hist[511] = {}, n = 0;
    for (int i = 0; i < h; i += 4)
        for (int j = 0; j < w; j += 4)
            if (inside[i*w + j]) {
                const int d = int(image[i*stride + j]) - int(anchor[i*w + j]);
                ++hist[255 + d];
                ++n;
            }
    if (!n) return 0;
    int index = 0, sum = hist[0];
    while (sum <= (n-1)/2) sum += hist[++index];
    const int lower = index - 255;
    while (sum <= n/2) sum += hist[++index];
    return (lower + (index - 255))/2;
}

// With zero border and nonnegative pixels, a maximum is attained at a full
// 6x6 window (or a window covering the entire short axis if fewer than six).
// Trailing windows therefore have the same maximum as OpenCV's (3,3) anchor.
template<bool depth>
int peak(const u8* image, const u8* anchor, const u8* inside, int w, int h,
         int offset, const u16* q, const u8* conf, const u8* stable, int floor_q6) {
    alignas(16) u8 ring[6][stride] = {}, columns[stride + 5] = {};
    u8 best = 0;
    for (int i = 0; i < h; ++i) {
        u8* old = ring[i%6];
        for (int j = 0; j < w; ++j) {
            const int k = i*w + j, p = i*stride + j;
            const int d = int(image[p]) - int(anchor[k]);
            const int error = std::abs(d - offset);
            u8 keep;
            if constexpr (depth) {
                // reliable(q,c) and both high confidence bits set.
                keep = (inside[k] != 0) & (q[p] > floor_q6) & (q[p] < 6144)
                       & ((conf[p] & 0xd2) == 0xc2) & ((stable[k] != 0) | (error > 9));
            } else {
                keep = (inside[k] != 0) & (error > 28);
            }
            columns[j+5] += keep - old[j];
            old[j] = keep;
        }
        for (int j = 0; j < w; ++j) {
            const u8 total = columns[j] + columns[j+1] + columns[j+2]
                           + columns[j+3] + columns[j+4] + columns[j+5];
            best = std::max(best, total);
        }
    }
    return best;
}
} // namespace

// Only VGA planes and dense, unshifted reference crops enter this ABI.
// For luma, encode the signed offset and peak together. For depth, reuse the
// same eye's exact offset. floor_q6 >= 0 already includes the q > 0 test.
extern "C" __declspec(dllexport)
int change_peak(int x, int y, int w, int h, int offset, int floor_q6,
                const u8* image, const u8* anchor, const u8* inside,
                const u16* q, const u8* conf, const u8* stable) {
    if (w <= 0 || w > stride || h <= 0 || h > height || x < 0 || x > stride-w
        || y < 0 || y > height-h || !image || !anchor || !inside) return -1;
    const int base = y*stride + x;
    if (!q && !conf && !stable) {
        const int m = median(image+base, anchor, inside, w, h);
        return (m + 255)*64 + peak<false>(image+base, anchor, inside, w, h,
                                         m, nullptr, nullptr, nullptr, 0);
    }
    if (!q || !conf || !stable || offset < -255 || offset > 255 ||
        floor_q6 < 0 || floor_q6 > 6143) return -2;
    return peak<true>(image+base, anchor, inside, w, h, offset, q+base, conf+base,
                      stable, floor_q6);
}
