// src/oldgpu/int_block.cuh - products of packed weight rows with a few rows of 16-bit activations, in integers, for the types
// whose weights are entries of a table (row_grid.cuh).
//
// A code is 256 high + low, both signed bytes. The products of 256 values (a span) are summed exactly, whoever adds them, and
// each span's sum is one float step in the order of the row, so a row's result is the same in any call and on any card.
// Reading the weights is row_block.cuh's.
#pragma once

#include "oldgpu/int_rows.hpp"
#include "oldgpu/row_grid.cuh"

namespace basalt::oldgpu::row {

/// Four magnitudes of at least 1, a byte each, negative where the sign has its bit 2 in the selector `signs`.
ROW_FN uint32_t under_sign(uint32_t levels, uint32_t signs) {
    const uint32_t mask = permuted(0u, 0x80808080u, signs | 0x8888u);
    return (levels ^ mask) + (mask & 0x01010101u);
}
/// d * (2 f + 1) for the float forms, 2 f + 1 here.
ROW_FN int odd(uint32_t f) { return static_cast<int>(2 * (f & 15u) + 1); }

/// at(b, grid, g, l, v, f): the values 32 g + 8 l to 32 g + 8 l + 7 of the span at b are v's signed bytes times f, in steps of unit(b).
template <QuantFormat F>
struct IntSpan;

template <QuantFormat F>
struct IntGrid2 {   // GridIq2's entries: levels 8, 25, 43
    ROW_FN static void values(uint32_t e, uint32_t signs, uint32_t (&v)[2]) {
        const uint32_t sel = (e | (e << 14)) & 0x33333333u, s = spread<2>(signs);
        v[0] = under_sign(__byte_perm(0x002B1908u, 0u, sel), s), v[1] = under_sign(__byte_perm(0x002B1908u, 0u, sel >> 16), s >> 16);
    }
    ROW_FN static float unit(const uint8_t* b) { return Packed<F>::unit_of(b); }
};
template <QuantFormat F>
struct IntGrid3 {
    ROW_FN static void values(uint32_t e0, uint32_t e1, uint32_t signs, uint32_t p0, uint32_t p1, uint32_t (&v)[2]) {
        const uint32_t s = spread<2>(signs);
        v[0] = under_sign(__byte_perm(p0, p1, e0), s), v[1] = under_sign(__byte_perm(p0, p1, e1), s >> 16);
    }
    ROW_FN static float unit(const uint8_t* b) { return Packed<F>::unit_of(b); }
};
template <QuantFormat F>
struct IntGrid1 {   // eight times -1, 0 or 1, and one more or less
    ROW_FN static void values(uint32_t e, bool lower, uint32_t (&v)[2]) {
        const uint32_t sel = (e | (e << 14)) & 0x33333333u, levels = lower ? 0x0007FFF7u : 0x000901F9u;
        v[0] = __byte_perm(levels, 0u, sel), v[1] = __byte_perm(levels, 0u, sel >> 16);
    }
    ROW_FN static float unit(const uint8_t* b) { return Packed<F>::unit_of(b) * 0.125f; }
};

template <>
struct IntSpan<QuantFormat::IQ1_S> : IntGrid1<QuantFormat::IQ1_S> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int s, int l, uint32_t (&v)[2], int& f) {
        const uint32_t h = u16(b + 34 + 2 * s);
        values(grid[b[2 + 4 * s + l] | (turned(h, 8 - 3 * l) & 0x700u)], (h & 0x8000u) != 0, v);
        f = static_cast<int>(2 * ((h >> 12) & 7u) + 1);
    }
};
template <>
struct IntSpan<QuantFormat::IQ1_M> : IntGrid1<QuantFormat::IQ1_M> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t h = static_cast<uint32_t>(b[32 + 2 * g + (l >> 1)]) >> (4 * (l & 1));
        const uint32_t s = u16(b + 48 + 2 * (g >> 1)) >> (6 * (g & 1) + 3 * (l >> 1));
        values(grid[b[4 * g + l] | ((h & 7u) << 8)], (h & 8u) != 0, v);
        f = static_cast<int>(2 * (s & 7u) + 1);
    }
};
template <>
struct IntSpan<QuantFormat::IQ2_XXS> : IntGrid2<QuantFormat::IQ2_XXS> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t aux = u32(b + 6 + 8 * g), s = (aux >> (7 * l)) & 127u;
        values(grid[b[2 + 8 * g + l]], s | (__popc(s) << 7), v);
        f = odd(aux >> 28);
    }
};
template <>
struct IntSpan<QuantFormat::IQ2_XS> : IntGrid2<QuantFormat::IQ2_XS> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t q = u16(b + 2 + 8 * g + 2 * l), s = q >> 9;
        values(grid[q & 511u], s | (__popc(s) << 7), v);
        f = odd(static_cast<uint32_t>(b[66 + g]) >> (4 * (l >> 1)));
    }
};
template <>
struct IntSpan<QuantFormat::IQ2_S> : IntGrid2<QuantFormat::IQ2_S> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t i = b[2 + 4 * g + l] | ((static_cast<uint32_t>(b[66 + g]) << (8 - 2 * l)) & 0x300u);
        values(grid[i], b[34 + 4 * g + l], v);
        f = odd(static_cast<uint32_t>(b[74 + g]) >> (4 * (l >> 1)));
    }
};
template <>
struct IntSpan<QuantFormat::IQ3_XXS> : IntGrid3<QuantFormat::IQ3_XXS> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t aux = u32(b + 66 + 4 * g), s = (aux >> (7 * l)) & 127u, q = u16(b + 2 + 8 * g + 2 * l);
        values(grid[q & 255u], grid[q >> 8], s | (__popc(s) << 7), 0x1C140C04u, 0x3E342C24u, v);
        f = odd(aux >> 28);
    }
};
template <>
struct IntSpan<QuantFormat::IQ3_S> : IntGrid3<QuantFormat::IQ3_S> {
    ROW_FN static void at(const uint8_t* b, const uint16_t* grid, int g, int l, uint32_t (&v)[2], int& f) {
        const uint32_t q = u16(b + 2 + 8 * g + 2 * l), high = static_cast<uint32_t>(b[66 + g]) << (8 - 2 * l);
        values(grid[(q & 255u) | (high & 256u)], grid[(q >> 8) | ((high >> 1) & 256u)], b[74 + 4 * g + l], 0x07050301u, 0x0F0D0B09u, v);
        f = odd(static_cast<uint32_t>(b[106 + (g >> 1)]) >> (4 * (g & 1)));
    }
};

/// Block (b, r) of T threads: T / 4 * M weight rows with the V rows of activations from V r on, those past `rows` left out.
template <QuantFormat F, int M, int V, int T>
__global__ void __launch_bounds__(T) int_block_kernel(const uint8_t* __restrict__ w, int64_t row_bytes, int n_out, int n_in, IntCodes x, int rows,
                                                     float* __restrict__ out, int64_t ld_out) {
    using Type = Packed<F>;
    using Span = IntSpan<F>;
    constexpr int kFours = 2 * V * kSpan / 16;   // the window's codes of a span, in 16 bytes
    constexpr int kMine = (kFours + T - 1) / T;
    __shared__ BlockRoom<F, M, T> room;
    __shared__ uint4 held[2][2][V][4][kSpan / 64];   // [span & 1][high, low][row][thread][]
    room.fill();
    const int first = (blockIdx.x * (T / 32) + (threadIdx.x >> 5)) * kBlockGroups * M, r0 = blockIdx.y * V;
    const auto at = [=](int i) { return w + min(first + i, n_out - 1) * row_bytes; };
    const int lane = threadIdx.x & 31, l = lane & 3;
    typename Copy<F, M>::Room& mine = room.rows[threadIdx.x >> 5];
    const Copy<F, M> copy(at, lane);
    uint32_t start[M];
#pragma unroll
    for (int m = 0; m < M; ++m) start[m] = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(at(kBlockGroups * m + (lane >> 2))));
    // the next span's weights and codes are on their way while one is summed
    typename Copy<F, M>::Words next;
    uint4 codes[kMine];
    const auto read = [&](int s) {
        copy.load(next, s / kSpan * Type::kBytes, Type::kBytes);
#pragma unroll
        for (int i = 0; i < kMine; ++i) {
            const int j = min(i * T + static_cast<int>(threadIdx.x), kFours - 1), k = j / (kSpan / 16) % V;
            const int8_t* from = j < kFours / 2 ? x.high : x.low;
            codes[i] = reinterpret_cast<const uint4*>(from + static_cast<int64_t>(min(r0 + k, rows - 1)) * n_in + s)[j % (kSpan / 16)];
        }
    };
    float acc[M][V] = {};
    read(0);
    for (int s = 0; s < n_in; s += kSpan) {
        const int off = s / kSpan * Type::kBytes;
        uint4 (&now)[2][V][4][kSpan / 64] = held[s / kSpan & 1];
        copy.store(next, off, lane, mine);
#pragma unroll
        for (int i = 0; i < kMine; ++i)
            if (const int j = i * T + threadIdx.x; j < kFours) (&now[0][0][0][0])[j] = codes[i];
        if (s + kSpan < n_in) read(s + kSpan);
        __syncthreads();
        const uint8_t* b[M];
        int high[M][V] = {}, low[M][V] = {};
#pragma unroll
        for (int m = 0; m < M; ++m) b[m] = reinterpret_cast<const uint8_t*>(mine[kBlockGroups * m + (lane >> 2)]) + Copy<F, M>::begin(start[m] + off);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            uint32_t v[M][2];
            int f[M];
#pragma unroll
            for (int m = 0; m < M; ++m) Span::at(b[m], room.table, g, l, v[m], f[m]);
#pragma unroll
            for (int k = 0; k < V; ++k) {
                const int *h = reinterpret_cast<const int*>(now[0][k][l]) + 2 * g, *o = reinterpret_cast<const int*>(now[1][k][l]) + 2 * g;
                const int h0 = h[0], h1 = h[1], o0 = o[0], o1 = o[1];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const int v0 = static_cast<int>(v[m][0]), v1 = static_cast<int>(v[m][1]);
                    high[m][k] += f[m] * __dp4a(v1, h1, __dp4a(v0, h0, 0)), low[m][k] += f[m] * __dp4a(v1, o1, __dp4a(v0, o0, 0));
                }
            }
        }
#pragma unroll
        for (int k = 0; k < V; ++k) {
            const float scale = x.scales[static_cast<int64_t>(min(r0 + k, rows - 1)) * (n_in / kSpan) + s / kSpan];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const auto whole = [](int c) {   // of the group's four threads
                    c += __shfl_xor_sync(0xFFFFFFFFu, c, 1);
                    return c + __shfl_xor_sync(0xFFFFFFFFu, c, 2);
                };
                const long long sum = 256 * static_cast<long long>(whole(high[m][k])) + whole(low[m][k]);
                acc[m][k] = fmaf(scale, Span::unit(b[m]) * static_cast<float>(sum), acc[m][k]);
            }
        }
        __syncwarp();   // the weights are read before the next are stored
    }
    if (l != 0) return;
#pragma unroll
    for (int m = 0; m < M; ++m)
#pragma unroll
        for (int k = 0; k < V; ++k)
            if (const int o = first + kBlockGroups * m + (lane >> 2); o < n_out && r0 + k < rows) out[static_cast<int64_t>(r0 + k) * ld_out + o] = acc[m][k];
}

}  // namespace basalt::oldgpu::row
