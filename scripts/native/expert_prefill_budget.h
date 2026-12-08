// Conservative prefill capacity from the actual shared-bank slot count.
// The router may choose completely distinct experts for every token.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <vector>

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

// Sparse route ownership: do not allocate a dense mask for every wave.
struct expert_wave {
    struct route {
        std::size_t position;
        int32_t slot;
    };
    std::vector<int32_t> experts; // original expert IDs, sorted for coalescing
    std::vector<route> routes;   // original token/top-k positions, in order
};

// Partition DISTINCT selected experts, never arbitrary token groups.
// Every original route belongs to exactly one wave, including repeated IDs.
// Bank reuse requires completion of the previous graph.
inline std::vector<expert_wave> plan_expert_waves(
        const std::vector<int32_t> & ids, uint32_t total_experts, uint32_t slots) {
    constexpr std::size_t max_routes = 65536;
    if (!total_experts || !slots || ids.empty() || ids.size() > max_routes) {
        throw std::invalid_argument("invalid expert wave geometry");
    }
    for (auto id : ids) {
        if (id < 0 || static_cast<uint32_t>(id) >= total_experts) {
            throw std::invalid_argument("expert wave route out of range");
        }
    }
    auto unique = ids;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    const std::size_t capacity = std::min<std::size_t>(slots, unique.size());
    std::vector<expert_wave> waves;
    waves.reserve((unique.size() + capacity - 1)/capacity);
    for (std::size_t i = 0; i < unique.size(); i += capacity) {
        const auto count = std::min(capacity, unique.size()-i);
        waves.emplace_back();
        waves.back().experts.assign(unique.begin()+i, unique.begin()+i+count);
    }
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto index = static_cast<std::size_t>(
            std::lower_bound(unique.begin(), unique.end(), ids[i])-unique.begin());
        waves[index/capacity].routes.push_back({i, static_cast<int32_t>(index%capacity)});
    }
    return waves;
}

// GGML MUL_MAT_ID uses -1 to skip a route. Materialize only the current wave.
// Restore contributions and reduce in original top-k order, not wave order.
inline std::vector<int32_t> wave_route_ids(const expert_wave & wave, std::size_t route_count) {
    if (!route_count || route_count > 65536 || wave.experts.empty()) {
        throw std::invalid_argument("invalid expert wave mask geometry");
    }
    std::vector<int32_t> ids(route_count, -1);
    for (const auto & route : wave.routes) {
        if (route.position >= route_count || route.slot < 0 ||
                static_cast<std::size_t>(route.slot) >= wave.experts.size() ||
                ids[route.position] != -1) {
            throw std::invalid_argument("invalid expert wave route");
        }
        ids[route.position] = route.slot;
    }
    return ids;
}

} // namespace korgis::ssd
