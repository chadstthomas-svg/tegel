// src/models/qwen4exp/backend_ext_wide_gemm.cu - see backend_ext_wide_gemm.hpp.
#include "models/qwen4exp/backend_ext_wide_gemm.hpp"

#include "oldgpu/load_kernels.hpp"

namespace basalt::models::qwen4exp::backend_ext::cuda {
namespace {

constexpr int BM = 128, BN = 128, BK = 32, ST = 3, THREADS = 256;
constexpr int SMEM = ST * (BM + BN) * BK * 2;

// A row's four 16-byte pieces are rotated by half its number, so eight rows in a line fall on eight different banks.
__device__ __forceinline__ int at(int row, int ch) { return row * BK + ((ch ^ ((row >> 1) & 3)) << 3); }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
template <bool F16>
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#endif

template <bool F16>
__global__ void __launch_bounds__(THREADS, 2) wide_gemm_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                                            float* __restrict__ Y, int T, int N, int K, int64_t ldy, bool add) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint16_t smem[];
    uint16_t* As = smem;
    uint16_t* Bs = smem + ST * BM * BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.x * BM;
    const int n0 = (int) blockIdx.y * BN, KT = K / BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * THREADS, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            cp16(As + st * BM * BK + at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * THREADS, row = id >> 2, ch = id & 3;
            const bool ok = n0 + row < N;
            cp16(Bs + st * BN * BK + at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * BK + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int wm = warp >> 2, wn = warp & 3;   // the warp's 64 tokens and 32 rows of the block
    float acc[4][4][4] = {};
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));
        __syncthreads();
        if (kt + ST - 1 < KT) load((kt + ST - 1) % ST, kt + ST - 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t* a_s = As + (kt % ST) * BM * BK;
        const uint16_t* b_s = Bs + (kt % ST) * BN * BK;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t a[4][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) ldsm4(a[mt], a_s + at(wm * 64 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                ldsm4(b[nb], b_s + at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    mma<F16>(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 64 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n = n0 + wn * 32 + nt * 8 + 2 * q;
                if (n >= N) continue;
                float* y = Y + t * ldy + n;
                if (add) {
                    y[0] += acc[mt][nt][rh * 2];
                    if (n + 1 < N) y[1] += acc[mt][nt][rh * 2 + 1];
                } else {
                    y[0] = acc[mt][nt][rh * 2];
                    if (n + 1 < N) y[1] = acc[mt][nt][rh * 2 + 1];
                }
            }
        }
#endif
}

template <bool F16>
void launch(cudaStream_t stream, const WideGemmArgs& a) {
    static const cudaError_t room = cudaFuncSetAttribute(wide_gemm_kernel<F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    (void) room;   // a refusal shows as the launch's error, which the stream's next check reports
    const dim3 grid((unsigned) ((a.rows + BM - 1) / BM), (unsigned) ((a.n_out + BN - 1) / BN));
    wide_gemm_kernel<F16><<<grid, THREADS, SMEM, stream>>>(a.x, a.w, a.out, a.rows, a.n_out, a.n_in, a.out_stride, a.add);
}

}  // namespace

void wide_gemm_product(cudaStream_t stream, const WideGemmArgs& args) {
    if (args.bf16) launch<false>(stream, args);
    else launch<true>(stream, args);
}

void load_wide_gemm() { oldgpu::load_kernels(wide_gemm_kernel<true>, wide_gemm_kernel<false>); }

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
