// src/oldgpu/codebook.hpp - one of a DFlash 2 drafter's selector codebooks: a row of values a token, in host memory in the
// type the pack stores it in.
#pragma once

#include "backend/common/cpu_expert_quant.hpp"
#include "basalt/platform/memory.hpp"
#include "oldgpu/memory.hpp"

#include <cstring>

namespace basalt::oldgpu {

class Codebook {
public:
    bool open(const Tensors& pack, const std::string& name, int64_t tokens, int rank, std::string& err) {
        namespace cpu = backend::common::cpu_detail;
        PackTensor t;
        if (!pack(name, t)) return err = "the pack lacks " + name, false;
        type_ = backend::quant_format_from_type(static_cast<uint16_t>(t.type));
        rank_ = rank;
        if (!cpu::format_geometry(type_, elems_, bytes_) || rank % elems_ != 0 || t.bytes != static_cast<uint64_t>(tokens) * row_bytes())
            return err = name + " (type " + std::to_string(t.type) + ", " + std::to_string(t.bytes) + " bytes) is no codebook of " + std::to_string(tokens) +
                         " rows of " + std::to_string(rank) + " values", false;
        w_ = t.at;
        // a draft reads rows all over it, and none should wait for the drive: held in RAM where the system allows it
        if (platform::lock_resident(const_cast<uint8_t*>(w_), t.bytes).locked_bytes < t.bytes) platform::advise_willneed(w_, t.bytes);
        return true;
    }
    void row(int32_t token, float* out) const {
        const uint8_t* at = w_ + static_cast<size_t>(token) * row_bytes();
        if (type_ == backend::QuantFormat::BF16) {   // the same values, a row at a time
            for (int i = 0; i < rank_; ++i) {
                uint16_t half;
                std::memcpy(&half, at + 2 * i, 2);
                const uint32_t bits = static_cast<uint32_t>(half) << 16;
                std::memcpy(out + i, &bits, 4);
            }
            return;
        }
        for (int i = 0; i < rank_; ++i) out[i] = backend::common::cpu_detail::decode_elem(type_, at + i / elems_ * bytes_, i % elems_);
    }

private:
    size_t row_bytes() const { return static_cast<size_t>(rank_ / elems_) * static_cast<size_t>(bytes_); }
    const uint8_t* w_ = nullptr;
    backend::QuantFormat type_ = backend::QuantFormat::Unknown;
    int rank_ = 0, elems_ = 1, bytes_ = 0;
};

}  // namespace basalt::oldgpu
