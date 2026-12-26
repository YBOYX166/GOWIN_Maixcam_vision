// Exact cold-burst motion reductions. Each input plane is pg200_anchor output
// for a separate immutable exposure. Never reuse a scan across bursts.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using Byte = std::uint8_t;
using Word = std::uint32_t;
constexpr int W = 640, H = 480, S = 36*255;
constexpr int cols = W/2-2, rows = H/2-2, n = rows*cols;
constexpr int sampled = ((rows+2)/3)*((cols+2)/3);
static_assert(sampled == 8480, "even sample count");

// Both sparse medians in burst.change and scoped_motion.footprint are f32.
float median(float* a) {
    float* middle = a + sampled/2;
    std::nth_element(a, middle, a + sampled);
    return (*std::max_element(a, middle) + *middle)*.5f;
}

template<int shift>
void compare(const Word* earlier, const Word* final, const float* norm, Byte* hits,
             double& score, double& kept) {
    float values[n], sparse[sampled];
    for (int i = 0; i < n; ++i) {
        const int a = (earlier[i] >> shift) & 0xffff;
        const int b = (final[i] >> shift) & 0xffff;
        values[i] = norm[S+a-b];  // Earlier minus endpoint, exactly as burst.check.
    }
    int k = 0;
    for (int y = 0; y < rows; y += 3)
        for (int x = 0; x < cols; x += 3)
            sparse[k++] = values[y*cols + x];
    const float center = median(sparse);
    for (auto& v : sparse) v = std::abs(v-center);
    const double divisor = 9.*std::max(1., 1.4826*median(sparse));
    const double common = std::abs(double(center))/4.;
    double maximum = common, valid = common;
    for (int i = 0; i < n; ++i) {
        const double error = std::abs(double(values[i])-double(center))/divisor;
        maximum = std::max(maximum, error);
        if (error > 1.) hits[i] = 1;
        else valid = std::max(valid, error);
    }
    score = std::max(score, maximum);
    kept = std::max(kept, valid);
}
} // namespace

extern "C" __declspec(dllexport)
int cold_motion(const Word* scans, std::size_t entries, const float* norm, std::size_t length,
                Byte* hits, std::size_t size, double* scores, std::size_t count) {
    if (!scans || !norm || !hits || !scores || entries != 8*n || length != 2*S+1 ||
        size != 2*n || count != 2) return -1;
    for (int i = 0; i < 8*n; ++i)
        if ((scans[i] & 0xffff) > S || (scans[i] >> 16) > S) return -2;
    std::memset(hits, 0, size);
    scores[0] = scores[1] = 0.;
    for (int t = 0; t < 7; ++t) {
        compare<0>(scans+t*n, scans+7*n, norm, hits, scores[0], scores[1]);
        compare<16>(scans+t*n, scans+7*n, norm, hits+n, scores[0], scores[1]);
    }
    return 0;
}

extern "C" __declspec(dllexport)
int cold_project(const Byte* hot, std::size_t size, const std::int32_t* index, std::size_t count,
                 const Byte* usable, std::size_t entries, Byte* projected, std::size_t length) {
    if (!hot || !index || !usable || !projected || size != 2*H*W ||
        count != size || entries != size || length != size) return -1;
    for (int i = 0; i < H*W; ++i) {
        for (int eye = 0; eye < 2; ++eye) {
            const int k = 2*i + eye, p = index[k];
            if (p < 0 || p >= (H-1)*W-1) return -2;
            // Match the reference's flat addresses, including accidental row
            // wrap. All four taps contribute even if one has zero weight.
            const Byte* a = hot + eye*H*W + p;
            const bool any = (a[0] | a[1] | a[W] | a[W+1]) != 0;
            projected[eye*H*W+i] = Byte(any && usable[k] != 0);
        }
    }
    return 0;
}
