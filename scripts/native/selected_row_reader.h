// Compact selected-row gather using the same positional reader as expert fills.
// Isolated primitive, not wired to the Qwen PLE graph.
#pragma once
#include "expert_range_reader.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace korgis::ssd {

// Compact staging belongs to the caller. Original route order (including
// duplicates) is represented by remap. On failure discard partial staging;
// no remap is published.
template <class ReadAt>
bool gather_rows(const int * shards, std::size_t shard_count, std::size_t shard,
                 std::uint64_t offset, std::uint64_t tensor_bytes,
                 std::uint64_t stride, const std::vector<std::uint32_t> & ids,
                 void * staging, std::size_t capacity,
                 std::vector<std::uint32_t> & remap, ReadAt read_at) {
    remap.clear();
    constexpr std::size_t max_rows = 65536;
    if (!stride || !tensor_bytes || tensor_bytes % stride || !staging ||
        ids.empty() || ids.size() > max_rows) return false;
    const auto row_count = tensor_bytes / stride;
    for (auto id : ids) if (id >= row_count) return false;
    auto unique = ids;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    if (unique.size() > capacity / stride) return false;
    std::vector<std::uint32_t> next;
    next.reserve(ids.size());
    for (auto id : ids) {
        next.push_back(static_cast<std::uint32_t>(
            std::lower_bound(unique.begin(), unique.end(), id) - unique.begin()));
    }
    auto * dst = static_cast<unsigned char *>(staging);
    for (std::size_t i = 0; i < unique.size();) {
        std::size_t count = 1;
        while (i + count < unique.size() && unique[i+count] - unique[i] == count) ++count;
        const auto result = detail::read_experts_with(shards, shard_count, shard,
            offset, tensor_bytes, stride, unique[i], count, dst+i*stride,
            capacity-i*stride, read_at);
        if (result.status != read_status::ok || result.bytes != count*stride) return false;
        i += count;
    }
    remap.swap(next);
    return true;
}

} // namespace korgis::ssd
