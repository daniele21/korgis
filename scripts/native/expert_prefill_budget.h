// Conservative prefill capacity from the actual shared-bank slot count.
// The router may choose completely distinct experts for every token.
#pragma once
#include <algorithm>
#include <cstdint>

namespace korgis::ssd {

constexpr uint32_t safe_prefill_tokens(uint32_t slots, uint32_t total_experts,
                                      uint32_t active_per_token, uint32_t ceiling) noexcept {
    if (!active_per_token || active_per_token > total_experts ||
        slots < active_per_token || !ceiling) {
        return 0;
    }
    // Once all experts of one layer fit, no additional distinct experts
    // can be needed, even for a larger microbatch.
    return slots >= total_experts ? ceiling : std::min(ceiling, slots / active_per_token);
}

} // namespace korgis::ssd
