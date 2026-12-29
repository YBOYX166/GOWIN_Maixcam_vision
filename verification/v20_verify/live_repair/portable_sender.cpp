// Synthetic sender only. No sockets, clocks, receiver, threads or device I/O.
// The caller owns all rows. Leave ABI fields and unused bytes untouched.
#include <array>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#define SOURCE_API extern "C" __declspec(dllexport)
#else
#define SOURCE_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using byte = std::uint8_t;
using u32 = std::uint32_t;
constexpr u32 live = 1800, columns = 30, payload = 1280, header = 64;
constexpr u32 body = header + payload, length = body + 4;
constexpr u32 stride = 1456, offset = 16, storage_bytes = (live + columns) * stride;
static_assert(body % 8 == 0 && offset + length <= stride && live == 60 * columns);

// Reflected IEEE CRC32, slicing by eight, explicit wire byte ordering.
constexpr auto make_tables() {
    std::array<std::array<u32, 256>, 8> table{};
    for (u32 i = 0; i != 256; ++i) {
        u32 v = i;
        for (auto& t : table) {
            for (int bit = 0; bit != 8; ++bit)
                v = (v >> 1) ^ ((v & 1u) ? 0xedb88320u : 0u);
            t[i] = v;
        }
    }
    return table;
}
constexpr auto crc = make_tables();

u32 checksum(const byte* data) {
    u32 v = 0xffffffffu;
    for (u32 j = 0; j < body; j += 8) {
        const byte* p = data + j;
        v = crc[7][(v ^ p[0]) & 255] ^ crc[6][((v >> 8) ^ p[1]) & 255] ^
            crc[5][((v >> 16) ^ p[2]) & 255] ^ crc[4][(v >> 24) ^ p[3]] ^
            crc[3][p[4]] ^ crc[2][p[5]] ^ crc[1][p[6]] ^ crc[0][p[7]];
    }
    return ~v;
}

u32 get16(const byte* p) { return (u32(p[0]) << 8) | p[1]; }
u32 get32(const byte* p) { return (get16(p) << 16) | get16(p + 2); }
void put16(byte* p, u32 v) {
    p[0] = byte(v >> 8);
    p[1] = byte(v);
}
void seal(byte* p) {
    const u32 check = checksum(p);
    put16(p + body, check >> 16);
    put16(p + body + 2, check);
}
byte* packet(byte* dst, u32 index) { return dst + index * stride + offset; }

bool separate(const byte* dst, const byte* src, u32 size) {
    const auto a = reinterpret_cast<std::uintptr_t>(dst);
    const auto b = reinterpret_cast<std::uintptr_t>(src);
    return b >= a ? b - a >= storage_bytes : a - b >= size;
}
bool layout(byte* dst, u32 capacity, const byte* src, u32 bytes) {
    return dst && src && capacity == storage_bytes && bytes == live * payload &&
           separate(dst, src, bytes);
}
bool live_header(const byte* p) {
    const u32 left = get16(p + 40), right = get16(p + 42), dt = get32(p + 36);
    const u32 lag = (dt >> 31) ? 0u - dt : dt;
    return !std::memcmp(p, "OSH4", 4) && get16(p + 8) == live - 1 &&
           get16(p + 10) == live && get16(p + 12) == 1280 && get16(p + 14) == 720 &&
           get32(p + 16) && get32(p + 20) && get32(p + 32) &&
           left >= 16 && right >= 16 && left <= right + 4 && right <= left + 4 &&
           lag <= left && lag <= right && (p[44] == 1 || p[44] == 5) &&
           p[45] == 6 && p[46] == 20 && p[47] == 1;
}
} // namespace

// The one 64-byte template comes from the existing Python wire.HEAD packer.
SOURCE_API int analytic_originals(byte* dst, u32 capacity, const byte* packed, u32 bytes,
                                  const byte* terminal_head, u32 head_size) {
    if (!layout(dst, capacity, packed, bytes) || !terminal_head || head_size != header ||
        !separate(dst, terminal_head, header)) return 1;
    if (!live_header(terminal_head)) return 3;
    byte normal[header];
    std::memcpy(normal, terminal_head, header);
    normal[44] &= 4;
    std::memset(normal + 48, 0, 16);
    for (u32 i = 0; i < live; ++i) {
        byte* p = packet(dst, i);
        std::memcpy(p, i == live - 1 ? terminal_head : normal, header);
        put16(p + 8, i);
        std::memcpy(p + header, packed + i * payload, payload);
        seal(p);
    }
    return 0;
}

// The wrapper recomputes packed_crc with the reference zlib over the whole
// packed input, independently of the four proof words in the terminal.
SOURCE_API int analytic_trailer(byte* dst, u32 capacity, const byte* packed, u32 bytes,
                                const byte* terminal, u32 terminal_size, u32 packed_crc) {
    if (!layout(dst, capacity, packed, bytes)) return 1;
    if (!terminal || terminal_size != length || !separate(dst, terminal, terminal_size) ||
        checksum(terminal) != get32(terminal + body)) return 2;
    if (!live_header(terminal) || get32(terminal + 48) != packed_crc ||
        get32(terminal + 52) > get32(terminal + 56) || get32(terminal + 56) > 1280 * 720 ||
        !get32(terminal + 60) || std::memcmp(terminal, packet(dst, live - 1), length) ||
        std::memcmp(terminal + header, packed + bytes - payload, payload)) return 3;

    // Accumulate directly in the 30 output datagrams. No scratch frame.
    for (u32 c = 0; c < columns; ++c) {
        byte* p = packet(dst, live + c);
        std::memcpy(p, terminal, header);
        std::memcpy(p, "OLX1", 4);
        put16(p + 8, c);
        put16(p + 10, columns);
        p[44] = byte((terminal[44] & 4) | 8);
        std::memcpy(p + header, packed + c * payload, payload);
    }
    for (u32 i = columns; i < live; ++i) {
        byte* out = packet(dst, live + i % columns) + header;
        const byte* in = packed + i * payload;
        for (u32 j = 0; j < payload; ++j) out[j] ^= in[j];
    }
    for (u32 c = 0; c < columns; ++c) seal(packet(dst, live + c));
    return 0;
}
