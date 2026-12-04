// Bounded, single-caller SSD staging. Only the worker reads; only the caller uploads.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <future>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace korgis::ssd {

struct expert_chunk {
    std::size_t expert;
    std::size_t slot;
    std::size_t count;
};

// Coalesce contiguous expert IDs AND contiguous destination slots.
// Preserve LRU plan order and never read an unselected expert.
template <class Fill>
std::vector<expert_chunk> coalesce_fills(const std::vector<Fill> & fills, std::size_t limit) {
    if (!limit) throw std::invalid_argument("zero coalescing capacity");
    std::vector<expert_chunk> result;
    for (const auto & f : fills) {
        if (f.expert < 0 || f.slot < 0) throw std::invalid_argument("negative expert or slot");
        const auto e = static_cast<std::size_t>(f.expert);
        const auto s = static_cast<std::size_t>(f.slot);
        if (!result.empty()) {
            auto & last = result.back();
            if (last.count < limit && e >= last.expert && s >= last.slot &&
                e - last.expert == last.count && s - last.slot == last.count) {
                ++last.count;
                continue;
            }
        }
        result.push_back({e, s, 1});
    }
    return result;
}

struct selected_range {
    std::size_t first = 0;
    std::size_t count = 0;
};

// One contiguous run, from sorted, distinct, actually missing expert IDs.
// Never bridge a gap (which could read an unselected expert).
inline selected_range first_selected_run(const std::vector<int32_t> & missing, std::size_t limit) {
    for (std::size_t i = 0; i < missing.size(); ++i) {
        if (missing[i] < 0 || (i && missing[i] <= missing[i-1])) {
            throw std::invalid_argument("invalid selected lookahead IDs");
        }
    }
    if (missing.empty() || !limit) return {};
    selected_range result{static_cast<std::size_t>(missing[0]), 1};
    while (result.count < missing.size() && result.count < limit &&
           static_cast<std::size_t>(missing[result.count])-result.first == result.count) {
        ++result.count;
    }
    return result;
}

// Combine an immutable staged range and ordinary selected reads. Only read
// the non-overlapping prefix/suffix, never reread the staged intersection.
// The caller owns staging lifetime and must discard output on failure.
template <class Read>
bool read_with_lookahead(std::size_t first, std::size_t count, std::size_t stride,
                         void * dst, std::size_t capacity, selected_range staged,
                         const void * staged_data, std::size_t staged_capacity,
                         std::size_t & reused_bytes, Read read) {
    reused_bytes = 0;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (!count || !stride || !dst || count > capacity/stride || first > max-count ||
            (staged.count && (!staged_data || staged.count > staged_capacity/stride ||
                              staged.first > max-staged.count))) return false;
    const auto end = first+count;
    const auto begin_hit = std::max(first, staged.first);
    const auto end_hit = std::min(end, staged.first+staged.count);
    if (!staged.count || begin_hit >= end_hit) return read(first, count, dst, capacity);
    auto * out = static_cast<std::uint8_t *>(dst);
    if (first < begin_hit && !read(first, begin_hit-first, out, capacity)) return false;
    const auto copied = (end_hit-begin_hit)*stride;
    std::memcpy(out+(begin_hit-first)*stride,
                static_cast<const std::uint8_t *>(staged_data)+(begin_hit-staged.first)*stride,
                copied);
    if (end_hit < end && !read(end_hit, end-end_hit, out+(end_hit-first)*stride,
                               capacity-(end_hit-first)*stride)) return false;
    reused_bytes = copied;
    return true;
}

class read_pipeline {
public:
    static constexpr std::size_t budget = 64ull * 1024 * 1024;

    static constexpr std::size_t max_workers = 4;

    struct geometry {
        std::size_t slots, slab, lookahead, workers;
        std::size_t bytes() const noexcept { return slots*slab + lookahead; }
    };

    static geometry layout(std::size_t largest_stride, std::size_t requested_workers,
                           std::size_t lookahead_bytes = 0) {
        if (!largest_stride || largest_stride > budget || !requested_workers ||
                requested_workers > max_workers || lookahead_bytes > budget-largest_stride) {
            throw std::invalid_argument("invalid SSD pipeline geometry");
        }
        const auto remaining = budget-lookahead_bytes;
        const auto slots = std::min(requested_workers+1, remaining/largest_stride);
        auto slab = std::max(largest_stride,
            std::min<std::size_t>(8ull*1024*1024, largest_stride*4));
        slab = std::min(slab, remaining/slots);
        // Even a single ordinary slab can have a background lookahead reader.
        const auto workers = std::max(slots-1, std::size_t(lookahead_bytes != 0));
        return {slots, slab, lookahead_bytes, workers};
    }

    explicit read_pipeline(std::size_t largest_stride, std::size_t requested_workers = 1,
                           std::size_t lookahead_bytes = 0) {
        const auto g = layout(largest_stride, requested_workers, lookahead_bytes);
        slots_ = g.slots;
        slab_ = g.slab;
        lookahead_.resize(g.lookahead);
        buffers_.reserve(slots_);
        for (std::size_t i = 0; i < slots_; ++i) {
            buffers_.push_back(std::make_unique<std::uint8_t[]>(slab_));
        }
        workers_.reserve(g.workers);
        try {
            for (std::size_t i = 0; i < g.workers; ++i) {
                workers_.emplace_back([this] { work(); });
            }
        } catch (...) {
            shutdown();
            throw;
        }
    }

    read_pipeline(const read_pipeline &) = delete;
    read_pipeline & operator=(const read_pipeline &) = delete;

    ~read_pipeline() { shutdown(); }

    std::size_t capacity() const noexcept { return slab_; }
    std::size_t staging_bytes() const noexcept { return slab_*slots_ + lookahead_.size(); }
    std::size_t slot_count() const noexcept { return slots_; }
    std::size_t worker_count() const noexcept { return workers_.size(); }

    std::size_t lookahead_capacity() const noexcept { return lookahead_.size(); }

    // One background job on the existing pool, no GPU/cache mutations.
    // The single caller must wait before running the next upload plan, and
    // retain the immutable result until that plan's readers have drained.
    template <class Read>
    void start_lookahead(Read read) {
        if (lookahead_.empty() || workers_.empty() || lookahead_future_.valid() || lookahead_ready_) {
            throw std::logic_error("SSD lookahead unavailable or already active");
        }
        std::packaged_task<bool()> task([this, read = std::move(read)]() mutable {
            return read(lookahead_.data(), lookahead_.size());
        });
        auto future = task.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!jobs_.empty()) throw std::logic_error("SSD lookahead queue not empty");
            jobs_.push_back(std::move(task));
        }
        lookahead_future_ = std::move(future);
        ready_.notify_one();
    }

    bool wait_lookahead() {
        if (!lookahead_future_.valid()) return lookahead_ready_;
        lookahead_ready_ = lookahead_future_.get();
        return lookahead_ready_;
    }

    const void * lookahead_data() const noexcept {
        return lookahead_ready_ ? lookahead_.data() : nullptr;
    }

    void clear_lookahead() {
        if (lookahead_future_.valid()) throw std::logic_error("SSD lookahead still pending");
        lookahead_ready_ = false;
    }

    // upload must finish consuming its slab before returning (e.g. backend sync).
    // Reads may run concurrently (the callback must be thread-safe).
    // Only planned chunks are queued; uploads remain in original order.
    // Single caller. On failure drain all reads before returning; the caller
    // must discard the whole cache plan and partially populated banks.
    template <class Read, class Upload>
    bool run(const std::vector<expert_chunk> & chunks, Read read, Upload upload) {
        if (lookahead_future_.valid()) throw std::logic_error("SSD lookahead must be joined before upload");
        if (chunks.empty()) return true;
        if (slots_ == 1) {
            for (const auto & chunk : chunks) {
                if (!read(chunk, buffers_[0].get(), slab_)) return false;
                upload(chunk, buffers_[0].get());
            }
            return true;
        }
        std::vector<std::future<bool>> pending(slots_);
        auto drain = [&] {
            for (auto & future : pending) if (future.valid()) future.wait();
        };
        auto submit = [&](std::size_t i) {
            const auto slot = i % slots_;
            std::packaged_task<bool()> task([&, i, slot] {
                return read(chunks[i], buffers_[slot].get(), slab_);
            });
            auto future = task.get_future();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (jobs_.size() >= slots_) throw std::logic_error("SSD queue capacity exceeded");
                jobs_.push_back(std::move(task));
            }
            pending[slot] = std::move(future);
            ready_.notify_one();
        };

        try {
            for (std::size_t i = 0; i < std::min(slots_, chunks.size()); ++i) submit(i);
            for (std::size_t i = 0; i < chunks.size(); ++i) {
                const auto slot = i % slots_;
                if (!pending[slot].get()) {
                    drain();
                    return false;
                }
                // The caller must finish consuming this slab before reuse.
                upload(chunks[i], buffers_[slot].get());
                if (i + slots_ < chunks.size()) submit(i + slots_);
            }
        } catch (...) {
            drain();
            throw;
        }
        return true;
    }

private:
    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        ready_.notify_all();
        for (auto & worker : workers_) if (worker.joinable()) worker.join();
    }

    void work() {
        for (;;) {
            std::packaged_task<bool()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                task = std::move(jobs_.front());
                jobs_.pop_front();
            }
            task();
        }
    }

    std::size_t slots_ = 0;
    std::size_t slab_ = 0;
    std::vector<std::unique_ptr<std::uint8_t[]>> buffers_;
    std::vector<std::uint8_t> lookahead_;
    std::future<bool> lookahead_future_;
    bool lookahead_ready_ = false;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::packaged_task<bool()>> jobs_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

} // namespace korgis::ssd
