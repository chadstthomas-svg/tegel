// src/models/qwen4exp/backend_ext_hc_chunk.cu - see backend_ext_hc_chunk.hpp.
//
// Both kernels fill the tile of backend_ext_cores.cuh.
#include "models/qwen4exp/backend_ext_hc_chunk.hpp"

#include "models/qwen4exp/backend_ext_cores.cuh"
#include "models/qwen4exp/backend_ext_math.cuh"
#include "oldgpu/load_kernels.hpp"

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

using namespace cores;

constexpr int kQ8Bytes = 34;     ///< a Q8_0 block: an FP16 scale, 32 codes
constexpr int kQ6Bytes = 210;    ///< a Q6_K block: 128 bytes of low bits, 64 of high bits, 16 scales, an FP16 scale

/// Block (64 outputs, 128 rows, kHcSegment inputs): the outputs are down's rows, then inject's.  A thread copies 16 values
/// of a row and 8 codes of a weight row a step.  The matrix has few outputs, so its inputs are divided among blocks to
/// fill the card; a block leaves its sums in a.work and hc_down_sum_kernel adds the segments in their order.
__global__ void __launch_bounds__(kThreads) hc_down_kernel(HcChunkArgs a) {
    __shared__ Tile tile[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int o0 = blockIdx.x * kTileOut, r0 = blockIdx.y * kTileRows, D = a.hc * a.n_embd;
    const int xrow = t >> 1, wrow = t >> 2, part = t & 3;
    const size_t rb = static_cast<size_t>(D / 32) * kQ8Bytes;
    const uint4* xp = reinterpret_cast<const uint4*>(a.xn + static_cast<size_t>(min(r0 + xrow, a.rows - 1)) * D) + 2 * (t & 1);
    const int o = o0 + wrow;
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(o < a.lr ? a.down + o * rb : a.inject + min(o - a.lr, a.hc - 1) * rb);
    const int first = blockIdx.z * (kHcSegment / kStep), steps = kHcSegment / kStep;
    uint4 xa, xb;
    uint16_t code[4], scale;
    const auto load = [&](int k) {
        xa = xp[4 * k], xb = xp[4 * k + 1];
        const uint16_t* block = wp + k * (kQ8Bytes / 2);
        scale = block[0];
#pragma unroll
        for (int i = 0; i < 4; ++i) code[i] = block[1 + 4 * part + i];
    };
    const auto store = [&](Tile& d) {
        uint4* xs = reinterpret_cast<uint4*>(d.x[xrow]) + 2 * (t & 1);
        xs[0] = xa, xs[1] = xb;
        uint32_t* ws = reinterpret_cast<uint32_t*>(d.w[wrow]) + 4 * part;
#pragma unroll
        const float f = __half2float(__ushort_as_half(scale));
#pragma unroll
        for (int i = 0; i < 4; ++i) ws[i] = halves(static_cast<float>(static_cast<int8_t>(code[i] & 255)) * f, static_cast<float>(static_cast<int8_t>(code[i] >> 8)) * f);
    };
    float acc[kTileOut / 8][4];
#pragma unroll
    for (int j = 0; j < kTileOut / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    load(first);
    for (int k = 0; k < steps; ++k) {
        Tile& cur = tile[k & 1];
        store(cur);
        if (k + 1 < steps) load(first + k + 1);
        __syncthreads();
        multiply(cur, acc);
    }
    const int g = lane >> 2, c = 2 * (lane & 3), width = static_cast<int>(gridDim.x) * kTileOut;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = r0 + warp * 16 + g + 8 * h;
        if (r >= a.rows) continue;
        float* to = a.work + (static_cast<size_t>(blockIdx.z) * a.rows + r) * width + o0 + c;
#pragma unroll
        for (int j = 0; j < kTileOut / 8; ++j) *reinterpret_cast<float2*>(to + 8 * j) = make_float2(acc[j][2 * h], acc[j][2 * h + 1]);
    }
}

/// Where the low-rank rows lie in FP16 for `up`: behind the segments' sums.
__device__ __forceinline__ uint16_t* lo_half(const HcChunkArgs& a, int width, int segments) {
    return reinterpret_cast<uint16_t*>(a.work + static_cast<size_t>(segments) * a.rows * width);
}

/// lo, in FP32 and in FP16, and inject_out from the segments' sums: a thread an output of a row.
__global__ void hc_down_sum_kernel(HcChunkArgs a, int width, int segments) {
    const int outs = a.lr + (a.inject_out != nullptr ? a.hc : 0);
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(a.rows) * outs) return;
    const int r = static_cast<int>(i / outs), o = static_cast<int>(i - static_cast<int64_t>(r) * outs);
    float sum = 0.0f;
    for (int s = 0; s < segments; ++s) sum += a.work[(static_cast<size_t>(s) * a.rows + r) * width + o];
    if (o < a.lr) {
        const float v = math::silu(sum / static_cast<float>(a.hc));
        a.lo[static_cast<size_t>(r) * a.lr + o] = v;
        lo_half(a, width, segments)[static_cast<size_t>(r) * a.lr + o] = __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -kMost), kMost)));
    } else {
        a.inject_out[static_cast<size_t>(r) * a.hc + o - a.lr] = sum;
    }
}

/// Block (16 residual columns, 128 rows): its 64 outputs are the 16 columns of each of the 4 streams, which it mixes.
__global__ void __launch_bounds__(kThreads) hc_up_kernel(HcChunkArgs a, const uint16_t* __restrict__ lo) {
    __shared__ Tile tile[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * 16, r0 = blockIdx.y * kTileRows, N = a.n_embd;
    const int xrow = t >> 1, wrow = t >> 2, part = t & 3;
    const size_t rb = static_cast<size_t>(a.lr / 256) * kQ6Bytes;
    const uint4* xp = reinterpret_cast<const uint4*>(lo + static_cast<size_t>(min(r0 + xrow, a.rows - 1)) * a.lr) + 2 * (t & 1);
    const uint8_t* wp = a.up + (static_cast<size_t>(wrow >> 4) * N + d0 + (wrow & 15)) * rb;
    const int steps = a.lr / kStep;
    uint4 xa, xb;
    uint8_t low[8], high[8];
    float scale;   // of the 16 values this thread's 8 lie in
    const auto load = [&](int k) {
        xa = xp[4 * k], xb = xp[4 * k + 1];
        const uint8_t* block = wp + (k >> 3) * kQ6Bytes;
        const int half = (k >> 2) & 1, quarter = k & 3;
        const uint8_t* ql = block + half * 64 + (quarter & 1) * 32 + 8 * part;
        const uint8_t* qh = block + 128 + half * 32 + 8 * part;
#pragma unroll
        for (int i = 0; i < 8; ++i) low[i] = ql[i], high[i] = qh[i];
        const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(block[208] | (block[209] << 8))));
        scale = d * static_cast<float>(static_cast<int8_t>(block[192 + half * 8 + quarter * 2 + (part >> 1)]));
    };
    const auto store = [&](Tile& d, int k) {
        uint4* xs = reinterpret_cast<uint4*>(d.x[xrow]) + 2 * (t & 1);
        xs[0] = xa, xs[1] = xb;
        const int quarter = k & 3, nib = (quarter >> 1) * 4, up2 = 2 * quarter;
        uint32_t* ws = reinterpret_cast<uint32_t*>(d.w[wrow]) + 4 * part;
        const auto value = [&](int i) { return static_cast<float>(static_cast<int>(((low[i] >> nib) & 15) | (((high[i] >> up2) & 3) << 4)) - 32) * scale; };
#pragma unroll
        for (int i = 0; i < 4; ++i) ws[i] = halves(value(2 * i), value(2 * i + 1));
    };
    float acc[kTileOut / 8][4];
#pragma unroll
    for (int j = 0; j < kTileOut / 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;
    load(0);
    for (int k = 0; k < steps; ++k) {
        Tile& cur = tile[k & 1];
        store(cur, k);
        if (k + 1 < steps) load(k + 1);
        __syncthreads();
        multiply(cur, acc);
    }
    // output 16 c + i of the tile is column d0 + i of stream c: group j holds stream j / 2, columns 8 (j % 2) + 0..7
    const float inv_hc = 1.0f / static_cast<float>(a.hc);
    const int g = lane >> 2, c2 = 2 * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = r0 + warp * 16 + g + 8 * h;
        if (r >= a.rows) continue;
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int d = d0 + 8 * side + c2;
            float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float2 xn = __half22float2(*reinterpret_cast<const __half2*>(a.xn + (static_cast<size_t>(r) * a.hc + s) * N + d));
                sum.x += xn.x * math::sigmoid(acc[2 * s + side][2 * h]);
                sum.y += xn.y * math::sigmoid(acc[2 * s + side][2 * h + 1]);
            }
            *reinterpret_cast<float2*>(a.mixed + static_cast<size_t>(r) * N + d) = make_float2(sum.x * inv_hc, sum.y * inv_hc);
        }
    }
}

}  // namespace

void hc_chunk_products(cudaStream_t stream, const HcChunkArgs& a) {
    const unsigned row_tiles = static_cast<unsigned>((a.rows + kTileRows - 1) / kTileRows);
    const int outs = a.lr + (a.inject != nullptr ? a.hc : 0), tiles = (outs + kTileOut - 1) / kTileOut, segments = a.hc * a.n_embd / kHcSegment;
    hc_down_kernel<<<dim3(static_cast<unsigned>(tiles), row_tiles, static_cast<unsigned>(segments)), kThreads, 0, stream>>>(a);
    hc_down_sum_kernel<<<static_cast<unsigned>((static_cast<int64_t>(a.rows) * outs + kThreads - 1) / kThreads), kThreads, 0, stream>>>(a, tiles * kTileOut, segments);
    const uint16_t* lo = reinterpret_cast<const uint16_t*>(a.work + static_cast<size_t>(segments) * a.rows * tiles * kTileOut);
    hc_up_kernel<<<dim3(static_cast<unsigned>(a.n_embd / 16), row_tiles), kThreads, 0, stream>>>(a, lo);
}

void load_hc_chunk() { oldgpu::load_kernels(hc_down_kernel, hc_down_sum_kernel, hc_up_kernel); }

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
