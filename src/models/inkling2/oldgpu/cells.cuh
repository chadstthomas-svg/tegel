// src/models/inkling2/oldgpu/cells.cuh - how a cache's cells lie on the card, for the kernels that write and read them
// (kernels.hpp Kv). A cell holds one position's keys or values, kHeadDim of them for each key/value head. The INT8 codes and
// scales are rounded as Basalt's runtime of this model does it (src/models/inkling2/kernels/prep.cuh, int8_scales and store_kv).
#pragma once

#include "models/inkling2/oldgpu/kernels.hpp"

#include <cuda_fp16.h>

namespace basalt::models::inkling2::oldgpu {

constexpr int kScales = kHeadDim / kKvGroup;   ///< of a head

/// A head of a cell is named by the address its values begin at.
struct Fp16Cells {
    typedef half Raw;   ///< a value as it is read
    __device__ static __forceinline__ const uint8_t* head(const uint8_t* cache, size_t cell, int heads, int g) { return cache + (cell * heads + g) * (kHeadDim * sizeof(half)); }
    __device__ static __forceinline__ Raw raw(const uint8_t* h, int, int, int d) { return reinterpret_cast<const half*>(h)[d]; }
    __device__ static __forceinline__ float value(Raw r) { return __half2float(r); }
    /// Four values from value i, a multiple of 4.
    __device__ static __forceinline__ void four(const uint8_t* h, int, int, int i, float* x) {
        const uint2 bits = *reinterpret_cast<const uint2*>(h + i * sizeof(half));
        const __half2 a = *reinterpret_cast<const __half2*>(&bits.x), b = *reinterpret_cast<const __half2*>(&bits.y);
        x[0] = __low2float(a), x[1] = __high2float(a), x[2] = __low2float(b), x[3] = __high2float(b);
    }
    /// Eight from value i, a multiple of 8, as halves.
    __device__ static __forceinline__ uint4 eight(const uint8_t* h, int, int, int i) { return *reinterpret_cast<const uint4*>(h + i * sizeof(half)); }
};

/// Codes [heads][kHeadDim], behind them the scales [heads][kScales] in FP16; a value is code * scale, which FP32 holds exactly.
struct Int8Cells {
    struct Raw {
        int8_t code;
        half scale;
    };
    __device__ static __forceinline__ const uint8_t* head(const uint8_t* cache, size_t cell, int heads, int g) { return cache + cell * kv_cell_bytes(Kv::Int8, heads) + g * kHeadDim; }
    __device__ static __forceinline__ half* scales(const uint8_t* h, int heads, int g) {
        return reinterpret_cast<half*>(const_cast<uint8_t*>(h) + (heads - g) * kHeadDim) + g * kScales;
    }
    __device__ static __forceinline__ Raw raw(const uint8_t* h, int heads, int g, int d) { return {reinterpret_cast<const int8_t*>(h)[d], scales(h, heads, g)[d / kKvGroup]}; }
    __device__ static __forceinline__ float value(Raw r) { return (float) r.code * __half2float(r.scale); }
    __device__ static __forceinline__ void four(const uint8_t* h, int heads, int g, int i, float* x) {
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(h + i);
        const float s = __half2float(scales(h, heads, g)[i / kKvGroup]);
#pragma unroll
        for (int k = 0; k < 4; ++k) x[k] = (float) (int8_t) (codes >> (8 * k)) * s;
    }
    __device__ static __forceinline__ uint4 eight(const uint8_t* h, int heads, int g, int i) {
        const uint2 codes = *reinterpret_cast<const uint2*>(h + i);
        const float s = __half2float(scales(h, heads, g)[i / kKvGroup]);
        const auto two = [&](uint32_t c) {
            const __half2 v = __floats2half2_rn((float) (int8_t) c * s, (float) (int8_t) (c >> 8) * s);
            return *reinterpret_cast<const uint32_t*>(&v);
        };
        return make_uint4(two(codes.x), two(codes.x >> 16), two(codes.y), two(codes.y >> 16));
    }
};

}  // namespace basalt::models::inkling2::oldgpu
