// Scalar CPU reference for opposite.restore(...)[1]. Contiguous row-major
// maps, contiguous query arrays, disjoint output. No camera or window gates.
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

namespace {
constexpr int limit = 96 * 64, family = 24, gap = 2 * family;
constexpr int direction[8][2] = {
    {2, 0}, {2, 1}, {2, 2}, {1, 2}, {0, 2}, {-1, 2}, {-2, 2}, {-2, 1}
};

struct Map {
    const uint16_t* q;
    const uint8_t* valid;
    int width, height;

    size_t at(int x, int y) const noexcept {
        return static_cast<size_t>(y) * width + x;
    }

    bool pair(int x, int y, int axis, int half_radius, int& a, int& b) const noexcept {
        const int dx = direction[axis][0] * half_radius;
        const int dy = direction[axis][1] * half_radius;
        // Check both signs before constructing either address. In particular
        // x+dx must not overflow even for a map nearly INT_MAX pixels wide.
        if (x < abs(dx) || x >= width - abs(dx) || y < dy || y >= height - dy)
            return false;
        const size_t i = at(x + dx, y + dy), j = at(x - dx, y - dy);
        a = q[i];
        b = q[j];
        return valid[i] && valid[j] && a > 0 && a < limit && b > 0 && b < limit;
    }

    int wide(int x, int y) const noexcept {
        const size_t index = at(x, y);
        const int center = q[index];
        if (!valid[index] || center == 0 || center >= limit)
            return center;

        // A single coherent direction at BOTH inner radii protects the centre.
        for (int axis = 0; axis < 8; ++axis) {
            int a, b;
            if (pair(x, y, axis, 1, a, b) && abs(a-center) <= family && abs(b-center) <= family &&
                pair(x, y, axis, 2, a, b) && abs(a-center) <= family && abs(b-center) <= family)
                return center;
        }

        struct Vote { int a, b; unsigned axis, ring; };
        Vote pairs[16];
        int sorted[16], count = 0;
        for (int ring = 0; ring < 2; ++ring) {
            for (int axis = 0; axis < 8; ++axis) {
                int a, b;
                if (!pair(x, y, axis, ring ? 6 : 4, a, b) || abs(a-b) > gap)
                    continue;
                pairs[count] = {a, b, 1u << axis, 1u << ring};
                // Insertion sort the at-most-16 doubled midpoints, not codes.
                int pos = count++;
                while (pos > 0 && sorted[pos-1] > a+b) {
                    sorted[pos] = sorted[pos-1];
                    --pos;
                }
                sorted[pos] = a+b;
            }
        }
        if (count < 4)
            return center;
        const int middle = sorted[count/2];  // upper median, no rounding
        if (abs(2*center-middle) <= 2*gap)
            return center;

        int agree = 0, best = center, error = 2*limit, drift = limit;
        unsigned axes = 0, rings = 0;
        for (int i = 0; i < count; ++i) {
            const Vote& v = pairs[i];
            if (abs(v.a+v.b-middle) > 2*family)
                continue;
            ++agree;
            axes |= v.axis;
            rings |= v.ring;
            for (int side = 0; side < 2; ++side) {
                const int code = side ? v.b : v.a;
                const int e = abs(2*code-middle), d = abs(code-center);
                if (e < error || (e == error && (d < drift || (d == drift && code < best)))) {
                    best = code;
                    error = e;
                    drift = d;
                }
            }
        }
        axes &= axes-1u;
        axes &= axes-1u;  // at least three distinct directions iff one remains
        return agree >= 4 && 3*agree >= 2*count && axes && rings == 3u && error <= 2*family
               ? best : center;
    }
};

template<class T>
bool separate(const T* src, size_t count, const uint16_t* out, size_t n) noexcept {
    const uintptr_t a = reinterpret_cast<uintptr_t>(src);
    const uintptr_t b = reinterpret_cast<uintptr_t>(out);
    if (!src || a % alignof(T) || count > (UINTPTR_MAX-a)/sizeof(T))
        return false;
    return a+count*sizeof(T) <= b || b+n*sizeof(*out) <= a;
}
}  // namespace

extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
int pg200_wide(const uint16_t* q, const uint8_t* valid, int width, int height,
               const int32_t* x, const int32_t* y, int n, uint16_t* out) noexcept {
    if (!q || !valid || width <= 0 || height <= 0 || n < 0 ||
        static_cast<size_t>(width) > SIZE_MAX / static_cast<size_t>(height))
        return 1;
    if (!n)
        return 0;
    const size_t pixels = static_cast<size_t>(width)*height;
    const uintptr_t dst = reinterpret_cast<uintptr_t>(out);
    if (!out || dst % alignof(uint16_t) || static_cast<size_t>(n) > (UINTPTR_MAX-dst)/sizeof(*out)
        || !separate(q, pixels, out, n) || !separate(valid, pixels, out, n)
        || !separate(x, n, out, n) || !separate(y, n, out, n))
        return 1;
    // Reject a bad request atomically: no output has been written yet.
    for (int i = 0; i < n; ++i)
        if (x[i] < 0 || x[i] >= width || y[i] < 0 || y[i] >= height)
            return 2;
    const Map map{q, valid, width, height};
    for (int i = 0; i < n; ++i)
        out[i] = static_cast<uint16_t>(map.wide(x[i], y[i]));
    return 0;
}
