// src/models/qwen4exp/backend_ext_wide_gemm.hpp - a long prompt's wide products of FP16 or BF16 rows and weights, on the
// FP16 tensor cores of cards from sm_80 on.
//
// out[r] = W x[r] (or out[r] += W x[r]), W [n_out][n_in] and x [rows][n_in] both FP16 or both BF16, the sums FP32.  A
// block is 128 rows by 128 outputs; its inputs come 32 values a step through cp.async, three steps ahead, which is
// what cards before sm_80 lack.  A row's result does not depend on the rows beside it.
//
// The layout follows the thin tensor-core product of Basalt's prompt path (src/models/qwen4exp/prefill/gemm.cu,
// Basalt-Ampere 4aaccf2ab, MIT, see THIRD_PARTY_LICENSES); the kernel is written new for matrices of up to 8,192
// outputs, which that engine sends to cuBLAS.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {

struct WideGemmArgs {
    const uint16_t* w;    ///< [n_out][n_in], 16-byte aligned
    const uint16_t* x;    ///< [rows][n_in], 16-byte aligned
    float* out;           ///< row r at out + r * out_stride
    int64_t out_stride;   ///< floats from one row's results to the next, at least n_out
    int rows, n_out, n_in;
    bool bf16;            ///< x and w are BF16, else FP16
    bool add;             ///< adds to `out` in place of writing it
};

/// Whether the kernel takes the shape: whole steps of 32 inputs.
constexpr bool wide_gemm_covers(int64_t n_out, int64_t n_in) { return n_out > 0 && n_in > 0 && n_in % 32 == 0; }
/// Enqueues the product on `stream`.  Only on a card from sm_80 on.
void wide_gemm_product(cudaStream_t stream, const WideGemmArgs& args);
/// Loads the kernels now.
void load_wide_gemm();

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
