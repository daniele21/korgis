// Experimental POSIX expert-range reader; used by the isolated native candidate.
// Caller owns descriptors and staging, and publishes only a successful read.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>

namespace korgis::ssd {

enum class read_status { ok, invalid_range, io_error, short_read };

struct read_result {
    read_status status;
    std::size_t bytes;
};

// The descriptor table is in verified GGUF shard order. Offsets are absolute.
// No allocation, shared seek position, silent padding or fallback full read.
namespace detail {
// Injectable syscall boundary for deterministic interrupted/partial-read tests.
template <class ReadAt>
inline read_result read_experts_with(const int * shards, std::size_t shard_count,
                               std::size_t shard, std::uint64_t tensor_offset,
                               std::uint64_t tensor_bytes, std::uint64_t stride,
                               std::uint64_t expert, std::uint64_t experts, void * staging,
                               std::size_t capacity, ReadAt read_at) noexcept {
    constexpr auto max_offset = static_cast<std::uint64_t>(
        std::numeric_limits<off_t>::max());
    if (!shards || shard >= shard_count || !staging || !stride || !experts ||
        tensor_bytes % stride || expert >= tensor_bytes / stride ||
        experts > tensor_bytes / stride - expert || experts > capacity / stride ||
        tensor_offset > max_offset || tensor_bytes > max_offset - tensor_offset) {
        return {read_status::invalid_range, 0};
    }
    const int fd = shards[shard];
    struct stat st {};
    if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return {read_status::io_error, 0};
    }
    if (tensor_offset + tensor_bytes > static_cast<std::uint64_t>(st.st_size)) {
        return {read_status::invalid_range, 0};
    }
    const auto offset = tensor_offset + expert * stride;
    const auto total = experts * stride;
    auto * dst = static_cast<unsigned char *>(staging);
    std::size_t done = 0;
    while (done < total) {
        const auto count = std::min<std::uint64_t>(total - done,
            static_cast<std::uint64_t>(std::numeric_limits<ssize_t>::max()));
        const auto n = read_at(fd, dst + done, static_cast<std::size_t>(count),
                             static_cast<off_t>(offset + done));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0 || static_cast<std::uint64_t>(n) > count) {
            return {read_status::io_error, done};
        }
        if (n == 0) {
            return {read_status::short_read, done};
        }
        done += static_cast<std::size_t>(n);
    }
    return {read_status::ok, done};
}

template <class ReadAt>
inline read_result read_expert_with(const int * shards, std::size_t shard_count,
                               std::size_t shard, std::uint64_t tensor_offset,
                               std::uint64_t tensor_bytes, std::uint64_t stride,
                               std::uint64_t expert, void * staging,
                               std::size_t capacity, ReadAt read_at) noexcept {
    return read_experts_with(shards, shard_count, shard, tensor_offset,
        tensor_bytes, stride, expert, 1, staging, capacity, read_at);
}

} // namespace detail

inline read_result read_experts(const int * shards, std::size_t shard_count,
                                std::size_t shard, std::uint64_t tensor_offset,
                                std::uint64_t tensor_bytes, std::uint64_t stride,
                                std::uint64_t first, std::uint64_t count,
                                void * staging, std::size_t capacity) noexcept {
    return detail::read_experts_with(shards, shard_count, shard, tensor_offset,
        tensor_bytes, stride, first, count, staging, capacity, ::pread);
}

inline read_result read_expert(const int * shards, std::size_t shard_count,
                               std::size_t shard, std::uint64_t tensor_offset,
                               std::uint64_t tensor_bytes, std::uint64_t stride,
                               std::uint64_t expert, void * staging,
                               std::size_t capacity) noexcept {
    return detail::read_expert_with(shards, shard_count, shard, tensor_offset,
        tensor_bytes, stride, expert, staging, capacity, ::pread);
}

} // namespace korgis::ssd
