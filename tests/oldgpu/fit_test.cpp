// tests/oldgpu/fit_test.cpp - the prompt chunk and the experts' upload ring that a start takes beside a K/V, for every size of a
// card's room: a room in which a chunk fits beside the longest ring keeps both, and less room shortens the ring before it is
// refused.
#include "oldgpu/fit.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>

using namespace basalt::oldgpu;
namespace {

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// MiB, as a main card with a helper counts them: a part of the ring holds 16 experts of 4.9 MiB
constexpr int kPiece = 512, kChunk = 4096, kOwnParts = 3, kPart = 78;
constexpr int64_t kKv = 4368, kFixed = 1400;

int64_t rows_need(int rows) { return rows / 8; }
int64_t needs(int64_t kv, int rows, int parts) {
    const bool lends = rows > kPiece;
    return kv + kFixed + rows_need(std::min(rows, kPiece)) + (lends ? kOwnParts : parts) * kPart + (lends ? rows_need(rows) + (parts - kOwnParts) * kPart : 0);
}
ChunkFit plan(int64_t room, int rows = kChunk) {
    return chunk_to_fit(rows, kPiece, {16, 8, 4}, [&](int n, int parts) { return needs(kKv, n, parts) <= room; });
}

}  // namespace

int main() {
    // what a start took before the ring could give way
    const auto before = [](int64_t room) {
        int n = kChunk;
        while (n > kPiece && needs(kKv, n, 16) > room) n = (n - 1) / kPiece * kPiece;
        return needs(kKv, n, 16) <= room ? n : 0;
    };
    bool same = true, fits = true, monotone = true;
    int last = 0;
    for (int64_t room = kKv; room < kKv + 5000; ++room) {
        const ChunkFit f = plan(room);
        if (const int n = before(room); n > 0) same &= f.rows == n && f.parts == 16;
        fits &= f.rows == 0 ? needs(kKv, kPiece, 4) > room : needs(kKv, f.rows, f.parts) <= room;
        const int now = f.rows > 0 ? f.parts : 0;
        monotone &= now >= last, last = now;
    }
    expect(same, "every room that was enough keeps its chunk and its ring");
    expect(fits, "a plan fits its room, and none is refused that the shortest chunk and ring fit");
    expect(monotone, "more room never shortens the ring");
    // the RTX 3070 with a helper at 131,072 tokens in FP16: the shortest chunk with the longest ring lacked 135 MiB
    const int64_t pair = needs(kKv, kPiece, 16) - 135;
    const ChunkFit f = plan(pair);
    expect(before(pair) == 0 && f.parts == 8 && f.rows > kPiece, "135 MiB too few for 512 rows and 16 parts: " + std::to_string(f.rows) + " rows and " + std::to_string(f.parts) + " parts");
    expect(plan(needs(kKv, kPiece, 4) - 1).rows == 0, "less than the shortest chunk and ring need is refused");
    expect(plan(needs(kKv, kChunk, 16), 300).rows == 300 && plan(0, 300).rows == 0, "a chunk below a piece is taken whole or not at all");
    return std::printf(failures ? "%d FAILED\n" : "all passed\n", failures), failures > 0;
}
