// Bounded, single-caller SSD staging. Only the worker reads; only the caller uploads.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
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

class read_pipeline {
public:
    static constexpr std::size_t budget = 64ull * 1024 * 1024;

    static constexpr std::size_t max_workers = 4;

    explicit read_pipeline(std::size_t largest_stride, std::size_t requested_workers = 1) {
        if (!largest_stride || largest_stride > budget || !requested_workers ||
                requested_workers > max_workers) {
            throw std::invalid_argument("invalid SSD pipeline geometry");
        }
        // Reserve one slab for the upload caller and one per reader, within
        // the SAME aggregate staging ceiling. Large experts reduce concurrency.
        slots_ = std::min(requested_workers + 1, budget / largest_stride);
        slab_ = std::max(largest_stride,
            std::min<std::size_t>(8ull * 1024 * 1024, largest_stride * 4));
        slab_ = std::min(slab_, budget / slots_);
        buffers_.reserve(slots_);
        for (std::size_t i = 0; i < slots_; ++i) {
            buffers_.push_back(std::make_unique<std::uint8_t[]>(slab_));
        }
        workers_.reserve(slots_ - 1);
        try {
            for (std::size_t i = 1; i < slots_; ++i) {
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
    std::size_t staging_bytes() const noexcept { return slab_ * slots_; }
    std::size_t slot_count() const noexcept { return slots_; }
    std::size_t worker_count() const noexcept { return workers_.size(); }

    // upload must finish consuming its slab before returning (e.g. backend sync).
    // Reads may run concurrently (the callback must be thread-safe).
    // Only planned chunks are queued; uploads remain in original order.
    // Single caller. On failure drain all reads before returning; the caller
    // must discard the whole cache plan and partially populated banks.
    template <class Read, class Upload>
    bool run(const std::vector<expert_chunk> & chunks, Read read, Upload upload) {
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
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::packaged_task<bool()>> jobs_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

} // namespace korgis::ssd
