// Bounded, single-caller SSD staging. Only the worker reads; only the caller uploads.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <future>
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

    explicit read_pipeline(std::size_t largest_stride) {
        if (!largest_stride || largest_stride > budget) {
            throw std::invalid_argument("expert exceeds staging budget");
        }
        // Two slabs whenever one expert fits within half the budget.
        // Aggregate allocation never exceeds 64 MiB.
        slots_ = largest_stride <= budget / 2 ? 2 : 1;
        slab_ = std::max(largest_stride,
            std::min<std::size_t>(8ull * 1024 * 1024, largest_stride * 4));
        slab_ = std::min(slab_, budget / slots_);
        for (std::size_t i = 0; i < slots_; ++i) {
            buffers_[i] = std::make_unique<std::uint8_t[]>(slab_);
        }
        if (slots_ == 2) worker_ = std::thread([this] { work(); });
    }

    read_pipeline(const read_pipeline &) = delete;
    read_pipeline & operator=(const read_pipeline &) = delete;

    ~read_pipeline() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        ready_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    std::size_t capacity() const noexcept { return slab_; }
    std::size_t staging_bytes() const noexcept { return slab_ * slots_; }
    std::size_t slot_count() const noexcept { return slots_; }

    // upload must finish consuming its slab before returning (e.g. backend sync).
    // Only the next planned chunk may be in flight, never speculative IDs.
    // On failure the caller must discard the whole cache plan.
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
        auto submit = [&](std::size_t i) {
            std::packaged_task<bool()> task([&, i] {
                return read(chunks[i], buffers_[i % 2].get(), slab_);
            });
            auto future = task.get_future();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (job_.valid()) throw std::logic_error("SSD pipeline already has a queued job");
                job_ = std::move(task);
            }
            ready_.notify_one();
            return future;
        };

        auto pending = submit(0);
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            if (!pending.get()) return false;
            if (i + 1 < chunks.size()) pending = submit(i + 1);
            try {
                upload(chunks[i], buffers_[i % 2].get());
            } catch (...) {
                if (pending.valid()) pending.wait();
                throw;
            }
        }
        return true;
    }

private:
    void work() {
        for (;;) {
            std::packaged_task<bool()> task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                ready_.wait(lock, [&] { return stop_ || job_.valid(); });
                if (!job_.valid()) return;
                task = std::move(job_);
            }
            task();
        }
    }

    std::size_t slots_ = 0;
    std::size_t slab_ = 0;
    std::unique_ptr<std::uint8_t[]> buffers_[2];
    std::mutex mutex_;
    std::condition_variable ready_;
    std::packaged_task<bool()> job_;
    bool stop_ = false;
    std::thread worker_;
};

} // namespace korgis::ssd
