// src/model/oldgpu_flags.cpp - the flags that a model takes and its runtime for cards before RTX 40 does not read.
#include "basalt/model/flag_table.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>

namespace basalt::model {

#if defined(BASALT_TEGEL_OLDGPU)
namespace {

struct Unread {
    Flag id;
    const char* arch;   // "": each of kRuntimes
};

constexpr const char* kRuntimes[] = {"qwen4exp", "qwen35", "inkling2", "mistral5", "museglimmer", "nemotronh"};

constexpr Unread kUnread[] = {
    // upstream's expert tier, its pool for K/V and its workers
    {Flag::expert_cache, ""},
    {Flag::peer_reserve_mib, ""},
    {Flag::pool_affinity, ""},
    {Flag::kv_pool, ""},
    // one conversation at a time
    {Flag::max_running, "qwen35"},
    {Flag::max_running, "inkling2"},
    {Flag::max_running, "mistral5"},
    {Flag::max_running, "museglimmer"},
    {Flag::max_running, "nemotronh"},
    {Flag::resident_budget_gib, "qwen35"},
    {Flag::resident_budget_gib, "inkling2"},
    {Flag::resident_budget_gib, "mistral5"},
    {Flag::resident_budget_gib, "museglimmer"},
    {Flag::resident_budget_gib, "nemotronh"},
    {Flag::expert_profile, "qwen35"},
    {Flag::expert_profile, "museglimmer"},
    {Flag::draft_vocab, "inkling2"},
    {Flag::draft_vocab, "mistral5"},
    // Qwen4's own flags: the drafters inside a pack
    {Flag::dmtp_weights, "qwen4exp"},
    {Flag::mtp_max_t, "qwen4exp"},
    {Flag::relaxed_drafting, "qwen4exp"},
    // the n-gram table's direct reads
    {Flag::ple_row_cache, "qwen4exp"},
    {Flag::ple_inflight, "qwen4exp"},
    {Flag::ple_delay_us, "qwen4exp"},
    // memory
    {Flag::kv_disk, "qwen4exp"},
    {Flag::vram_elastic, "qwen4exp"},
    {Flag::vram_segment_mib, "qwen4exp"},
    {Flag::shared_expert_arena, "qwen4exp"},
    {Flag::adapt_every, "qwen4exp"},
    {Flag::adapt_decay, "qwen4exp"},
    {Flag::adapt_swaps, "qwen4exp"},
    {Flag::peer_adapt_swaps, "qwen4exp"},
    {Flag::peer_exclusive, "qwen4exp"},
    {Flag::expert_profile_save, "qwen4exp"},
    {Flag::expert_profile_save_every, "qwen4exp"},
    // the prompt
    {Flag::prefill, "qwen4exp"},
    {Flag::prefill_until, "qwen4exp"},
    {Flag::short_read, "qwen4exp"},
    {Flag::no_prompt_split, "qwen4exp"},
    // what changes the model's output
    {Flag::route_prior, "qwen4exp"},
    {Flag::route_tail_skip, "qwen4exp"},
    {Flag::control_vector, "qwen4exp"},
    {Flag::control_vector_scaled, "qwen4exp"},
    {Flag::control_vector_layer_range, "qwen4exp"},
    {Flag::cvec_mode, "qwen4exp"},
    {Flag::cvec_dir, "qwen4exp"},
    // measurements and tests
    {Flag::dump_residual, "qwen4exp"},
    {Flag::dump_routing, "qwen4exp"},
    {Flag::dump_mixed, "qwen4exp"},
    {Flag::dump_final_r, "qwen4exp"},
    {Flag::no_capture, "qwen4exp"},
    {Flag::no_pool, "qwen4exp"},
    {Flag::stage_timing, "qwen4exp"},
    {Flag::graph_only, "qwen4exp"},
    {Flag::gpu_only_full, "qwen4exp"},
    {Flag::gpu_stages, "qwen4exp"},
    {Flag::stats, "qwen4exp"},
    {Flag::profile, "qwen4exp"},
    {Flag::wait_stats, "qwen4exp"},
    {Flag::force_zero_doorbell, "qwen4exp"},
    {Flag::exp, "qwen4exp"},
};

}  // namespace

bool no_effect_here(Flag id, const char* arch) {
    if (arch == nullptr || std::none_of(std::begin(kRuntimes), std::end(kRuntimes), [&](const char* r) { return std::strcmp(r, arch) == 0; })) return false;
    return std::any_of(std::begin(kUnread), std::end(kUnread), [&](const Unread& u) { return u.id == id && (u.arch[0] == '\0' || std::strcmp(u.arch, arch) == 0); });
}
#else
bool no_effect_here(Flag, const char*) { return false; }
#endif

}  // namespace basalt::model
