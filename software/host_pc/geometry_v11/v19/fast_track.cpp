// Single-threaded, read-only observation checks for the packed VGA stream.
// The host retains certificate, exposure identity and all release decisions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using size = std::size_t;
constexpr int W = 640, H = 480, N = W * H, LIMIT = 2048;

namespace {
// Same IEEE CRC-32 convention as zlib.crc32, independently for each sensor.
struct Tables {
    u32 t[4][256]{};
    constexpr Tables() {
        for (unsigned i = 0; i != 256; ++i) {
            u32 c = i;
            for (int bit = 0; bit != 8; ++bit)
                c = (c >> 1) ^ ((c & 1) ? 0xedb88320u : 0u);
            t[0][i] = c;
        }
        for (int s = 1; s != 4; ++s)
            for (int i = 0; i != 256; ++i) {
                const u32 c = t[s-1][i];
                t[s][i] = (c >> 8) ^ t[0][c & 255];
            }
    }
};
constexpr Tables tables;

inline u32 next(u32 current, const u8* src) {
    const u32 c = current ^ u32(src[0]) ^ (u32(src[7]) << 8) ^
                  (u32(src[14]) << 16) ^ (u32(src[21]) << 24);
    return tables.t[3][c & 255] ^ tables.t[2][(c >> 8) & 255] ^
           tables.t[1][(c >> 16) & 255] ^ tables.t[0][c >> 24];
}

inline double median(double* first, const int n) {
    double* mid = first + n/2;
    std::nth_element(first, mid, first+n);
    if (n & 1) return *mid;
    return .5 * (*mid + *std::max_element(first, mid));
}
}

extern "C" __declspec(dllexport)
int pg_scan(const u8* raw, size nb, const u8* left, size nl, const u8* right, size nr,
            const u16* q, size nq, const u8* conf, size nc, u32* out, size no) {
    if (!raw || !left || !right || !q || !conf || !out ||
        nb != 7*N || nl != N || nr != N || nq != 2*N || nc != N || no != 9*sizeof(u32))
        return -1;
    std::fill(out, out+9, 0u);
    u32 l = ~0u, r = ~0u, mismatch = 0;
    for (int i = 0; i < N; i += 4) {
        const u8* p = raw+7*i;
        l = next(l, p);
        r = next(r, p+1);
        for (int j = 0; j != 4; ++j) {
            u32 v;
            std::memcpy(&v, p+7*j+2, sizeof(v));
            const u32 expected = left[i+j] | (u32(right[i+j])<<8) | (u32(q[i+j])<<16);
            mismatch |= (v ^ expected) | (p[7*j+6] ^ conf[i+j]);
        }
    }
    out[0] = ~l;
    out[1] = ~r;
    out[2] = mismatch;
    for (int y = 48; y < 432; y += 4)
        for (int x = 64; x < 576; x += 4)
            for (int eye = 0; eye != 2; ++eye) {
                const u8 v = raw[7*(y*W+x)+eye];
                out[3+eye] += v;
                out[5+eye] += v < 16;
                out[7+eye] += v >= 248;
            }
    return 0;
}

// Split canonical packed Q6 samples in a single traversal. No output is
// used as evidence until the independent pg_scan comparison has passed.
// The caller owns four distinct aligned buffers for this exposure.
extern "C" __declspec(dllexport)
int pg_unpack(const u8* raw, size nb, u8* left, size nl, u8* right, size nr,
              u16* q, size nq, u8* conf, size nc) {
    if (!raw || !left || !right || !q || !conf ||
        nb != 7*N || nl != N || nr != N || nq != 2*N || nc != N)
        return -1;
    for (int i = 0; i < N; ++i) {
        const u8* p = raw+7*i;
        left[i] = p[2];
        right[i] = p[3];
        q[i] = u16(p[4]) | (u16(p[5]) << 8);
        conf[i] = p[6];
    }
    return 0;
}

// Each metadata slice is a count followed by indices: one surface and eight
// support bands per face. Only the caller's actual non-duplicated addresses
// are used; all other weights remain exactly zero.
extern "C" __declspec(dllexport)
int pg_surface(const u16* code, size nq, const u8* conf, size nc,
               const double* seed, size ns, const double* ref, size nr,
               const i32* groups, size ng, double* residual, size ne,
               double* weight, size nw, i32* count, size nk) {
    const size n = nc, nf = nk/sizeof(i32);
    if (!code || !conf || !seed || !ref || !groups || !residual || !weight || !count ||
        n == 0 || n > LIMIT || nq != 2*n || ns != 8*n || nr != ns || ne != ns ||
        nw != ns || ng % sizeof(i32) || nk % sizeof(i32) || nf < 2 || nf > 3)
        return -1;
    const i32* end = groups + ng/sizeof(i32);
    u8 strong[LIMIT], good[LIMIT];
    std::fill(weight, weight+n, 0.);
    for (size i = 0; i < n; ++i) {
        strong[i] = code[i] > 0 && code[i] < 6144 && (conf[i] & 0xd2u) == 0xc2u;
        residual[i] = seed[i] - code[i]/64.;
        good[i] = strong[i] && std::abs(residual[i]) < .78;
    }
    int ids[LIMIT];
    double v[LIMIT];
    for (size face = 0; face != nf; ++face) {
        count[face] = 0;
        int valid = 0, support = 0;
        bool covered = true;
        for (int band = 0; band != 9; ++band) {
            if (groups == end) return -2;
            const int k = *groups++;
            if (k < 0 || size(k) > n || k > end-groups) return -2;
            int hits = 0;
            for (int j = 0; j < k; ++j) {
                const int i = *groups++;
                if (i < 0 || size(i) >= n) return -3;
                hits += good[i];
                if (!band) {
                    support += strong[i];
                    if (good[i]) ids[valid++] = i;
                }
            }
            if (!band)
                covered = valid >= std::max({8., .19*k, .52*support});
            else if (hits < std::max(1., .15*k))
                covered = false;
        }
        if (!covered) continue;
        for (int i = 0; i < valid; ++i) v[i] = residual[ids[i]];
        const double level = median(v, valid);
        for (int i = 0; i < valid; ++i) v[i] = std::abs(residual[ids[i]]-level);
        const double sigma = std::max(.10, median(v, valid)*1.4826);
        for (int i = 0; i < valid; ++i) v[i] = std::abs(code[ids[i]]/64.-ref[ids[i]]);
        if (std::abs(level) >= .5 || sigma >= .50 || median(v, valid) > .24) continue;
        const double factor = std::min(.25, 30./valid)/(sigma*sigma+level*level);
        for (int i = 0; i < valid; ++i) weight[ids[i]] = factor;
        count[face] = valid;
    }
    return groups == end ? 0 : -4;
}
