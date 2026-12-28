// src/models/qwen4exp/backend_ext_prompt_qsa.hpp - the attention of a long prompt chunk.
#pragma once

#include "basalt/models/qwen4exp/backend_ext.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::backend_ext::cuda {


/// Whether prompt_qsa serves this shape: any with 256-wide heads, so every model this runtime runs (Qwen4-35B-A3B and
/// Flash-Next).  A change of its arithmetic changes the long-prompt bits of each of them and is checked on each.
bool prompt_qsa_covers(const QsaShape& s);
uint64_t prompt_qsa_scratch_bytes(int64_t rows, int64_t cap);

/// The attention of qsa_prompt_attn over the pools as they are; the caller has appended the rows and checked the
/// arguments.  On tensor cores queries and softmax weights are rounded to FP16 once; a row's bits depend on its place in
/// the call.
backend::Result prompt_qsa(const QsaAttnPlan& plan, const QsaAttnArgs& args);
/// Loads its kernels for these K/V; `cores`: with tensor cores.
void load_prompt_qsa(QsaKvMode mode, bool cores);

}  // namespace basalt::models::qwen4exp::backend_ext::cuda
