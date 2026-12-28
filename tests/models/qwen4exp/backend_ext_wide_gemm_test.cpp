// tests/models/qwen4exp/backend_ext_wide_gemm_test.cpp - the wide FP16 / BF16 product of backend_ext_wide_gemm.hpp on a
// card from sm_80.
//
// Against sums made on the CPU in double precision, on shapes of Qwen4-35B-A3B's long prompts (8192 x 2048,
// 4096 x 2048, 2048 x 2048, 512 x 2048) and on ragged ones (rows and outputs that end inside a tile, one output, the
// shortest input). A token's bits must not depend on the chunk's width, and beta 1 must add. Ends with the card
// time of the two large FP16 products; `--time` gives that alone. Exit 77 without a card from sm_80.
#include "models/qwen4exp/backend_ext_wide_gemm.hpp"
#include "../../common/card_below.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace ext = basalt::models::qwen4exp::backend_ext::cuda;

uint32_t rng = 20261228u;
float next_value() {
    rng = rng * 1664525u + 1013904223u;
    return ((rng >> 8) & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f;
}
uint16_t pack(bool f16, float v) {
    uint16_t bits = 0;
    if (f16) {
        const __half h = __float2half(v);
        std::memcpy(&bits, &h, sizeof bits);
    } else {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof u);
        bits = (uint16_t) (u >> 16);
    }
    return bits;
}
double unpack(bool f16, uint16_t bits) {
    if (f16) {
        __half h;
        std::memcpy(&h, &bits, sizeof bits);
        return (double) __half2float(h);
    }
    const uint32_t u = (uint32_t) bits << 16;
    float v = 0;
    std::memcpy(&v, &u, sizeof v);
    return (double) v;
}

int failures = 0;
void expect(bool ok, const char* what, bool f16, int64_t T, int64_t N, int64_t K) {
    if (ok) return;
    std::printf("FAIL %s: %s T=%lld N=%lld K=%lld\n", what, f16 ? "fp16" : "bf16", (long long) T, (long long) N, (long long) K);
    ++failures;
}

struct Card {
    uint16_t *x = nullptr, *w = nullptr;
    float* y = nullptr;
};

std::vector<float> run(const Card& c, bool f16, const std::vector<uint16_t>& x, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, float fill) {
    std::vector<float> y((size_t) (T * ldy), fill);
    cudaMemcpy(c.x, x.data(), (size_t) (T * K) * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(c.y, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
    ext::wide_gemm_product(nullptr, {c.w, c.x, c.y, ldy, (int) T, (int) N, (int) K, !f16, beta != 0.0f});
    cudaDeviceSynchronize();
    cudaMemcpy(y.data(), c.y, y.size() * 4, cudaMemcpyDeviceToHost);
    return y;
}

void check(const Card& c, bool f16, int64_t T, int64_t N, int64_t K) {
    const int64_t ldy = N + 3;   // a row stride past N: the cells between stay as they were
    std::vector<uint16_t> x((size_t) (T * K)), w((size_t) (N * K));
    for (auto& v : x) v = pack(f16, next_value());
    for (auto& v : w) v = pack(f16, next_value() * 0.25f);
    cudaMemcpy(c.w, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    const std::vector<float> y = run(c, f16, x, T, N, K, ldy, 0.0f, 7.0f);
    // the sums in double, for a sample of tokens and every row of W
    bool close = true, kept = true;
    for (int64_t t = 0; t < T; t += (T > 64 ? T / 13 : 1)) {
        for (int64_t n = 0; n < N; ++n) {
            double s = 0, mag = 0;
            for (int64_t k = 0; k < K; ++k) {
                const double p = unpack(f16, x[(size_t) (t * K + k)]) * unpack(f16, w[(size_t) (n * K + k)]);
                s += p;
                mag += std::fabs(p);
            }
            close &= std::fabs((double) y[(size_t) (t * ldy + n)] - s) <= 2e-6 * mag + 1e-6;
        }
        for (int64_t n = N; n < ldy; ++n) kept &= y[(size_t) (t * ldy + n)] == 7.0f;
    }
    expect(close, "the sums against double precision", f16, T, N, K);
    expect(kept, "cells past N untouched", f16, T, N, K);
    // beta 1 adds to what was there
    const std::vector<float> added = run(c, f16, x, T, N, K, ldy, 1.0f, 0.5f);
    bool adds = true;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) adds &= added[(size_t) (t * ldy + n)] == 0.5f + y[(size_t) (t * ldy + n)];
    expect(adds, "beta 1 adds", f16, T, N, K);
    // the same tokens in a narrower chunk, moved: the same bits
    for (const int64_t width : {(int64_t) 1, (int64_t) 37, (int64_t) 129}) {
        if (width >= T) continue;
        std::vector<uint16_t> part((size_t) (width * K));
        for (int64_t r = 0; r < width; ++r)
            std::memcpy(part.data() + (size_t) (((r + 7) % width) * K), x.data() + (size_t) (r * K), (size_t) K * 2);
        const std::vector<float> narrow = run(c, f16, part, width, N, K, ldy, 0.0f, 7.0f);
        bool same = true;
        for (int64_t r = 0; r < width; ++r)
            same &= std::memcmp(narrow.data() + (size_t) (((r + 7) % width) * ldy), y.data() + (size_t) (r * ldy), (size_t) N * 4) == 0;
        expect(same, "a token's bits at another chunk width", f16, T, N, K);
    }
}

void time_product(const Card& c, int64_t T, int64_t N, int64_t K) {
    const ext::WideGemmArgs a{c.w, c.x, c.y, N, (int) T, (int) N, (int) K, false, false};
    ext::wide_gemm_product(nullptr, a);
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    const int reps = 20;
    for (int i = 0; i < reps; ++i) ext::wide_gemm_product(nullptr, a);
    cudaDeviceSynchronize();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    std::printf("time: %lld tokens, %lld x %lld fp16: %.0f us, %.1f G products a ms\n", (long long) T, (long long) N,
                (long long) K, us, (double) (T * N * K) / us / 1e6);
}

}  // namespace

int main(int argc, char** argv) {
    const bool time_only = argc > 1 && std::strcmp(argv[1], "--time") == 0;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (basalt::test::card_below(8, 0, "the wide product (cp.async)")) return 77;
    const int64_t max_t = 2048, max_n = 8192, max_k = 2048;
    Card c;
    if (cudaMalloc((void**) &c.x, (size_t) (max_t * max_k) * 2) != cudaSuccess ||
        cudaMalloc((void**) &c.w, (size_t) (max_n * max_k) * 2) != cudaSuccess ||
        cudaMalloc((void**) &c.y, (size_t) (max_t * (max_n + 3)) * 4) != cudaSuccess) {
        std::printf("SKIP: no room on the card for the test's buffers\n");
        return 77;
    }
    expect(ext::wide_gemm_covers(8192, 2048) && ext::wide_gemm_covers(1, 32) && !ext::wide_gemm_covers(8192, 2040),
           "covers whole steps of 32 inputs only", true, 0, 0, 2040);
    ext::load_wide_gemm();
    for (const bool f16 : {true, false}) {
        if (time_only) break;
        check(c, f16, 1024, 8192, 2048);
        check(c, f16, 2047, 4096, 2048);
        check(c, f16, 300, 512, 2048);
        check(c, f16, 130, 2048, 2048);
        check(c, f16, 129, 300, 64);
        check(c, f16, 5, 1, 32);
        check(c, f16, 200, 129, 96);
    }
    time_product(c, 1024, 8192, 2048);
    time_product(c, 2048, 4096, 2048);
    cudaFree(c.x);
    cudaFree(c.w);
    cudaFree(c.y);
    if (failures) {
        std::printf("backend_ext_wide_gemm_test: %d failures\n", failures);
        return 1;
    }
    std::printf("backend_ext_wide_gemm_test: ok\n");
    return 0;
}
