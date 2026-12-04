#include "expert_range_reader.h"
#include "expert_read_pipeline.h"
#include "expert_prefill_budget.h"
#include "selected_row_reader.h"
#include <chrono>
#include <array>
#include <cassert>
#include <fcntl.h>
#include <limits>
#include <thread>

using korgis::ssd::read_expert;
using korgis::ssd::read_status;

int main(int argc, char ** argv) {
    assert(argc == 3);
    using korgis::ssd::safe_prefill_tokens;
    static_assert(safe_prefill_tokens(0, 128, 8, 32) == 0);
    static_assert(safe_prefill_tokens(7, 128, 8, 32) == 0);
    static_assert(safe_prefill_tokens(8, 128, 8, 32) == 1);
    static_assert(safe_prefill_tokens(63, 128, 8, 32) == 7);
    static_assert(safe_prefill_tokens(64, 128, 8, 32) == 8);
    static_assert(safe_prefill_tokens(127, 128, 8, 32) == 15);
    static_assert(safe_prefill_tokens(128, 128, 8, 32) == 32);
    static_assert(safe_prefill_tokens(256, 128, 8, 16) == 16);
    static_assert(safe_prefill_tokens(128, 128, 0, 32) == 0);
    static_assert(safe_prefill_tokens(128, 4, 8, 32) == 0);
    static_assert(safe_prefill_tokens(128, 128, 8, 0) == 0);
    // Exhaustive small geometries: match the native graph's distinct-ID bound.
    for (uint32_t total = 1; total <= 32; ++total) {
        for (uint32_t used = 1; used <= total; ++used) {
            for (uint32_t slots = 0; slots <= total+2; ++slots) {
                for (uint32_t ceiling : {8u, 32u}) {
                    uint32_t expected = 0;
                    for (uint32_t tokens = 1; tokens <= ceiling; ++tokens) {
                        if (std::min(total, tokens*used) <= slots) expected = tokens;
                    }
                    assert(safe_prefill_tokens(slots, total, used, ceiling) == expected);
                }
            }
        }
    }

    // Exhaustive coverage, capacity, original route order and slot remap:
    // all possible four-expert, four-route selections at five capacities.
    for (uint32_t encoded = 0; encoded < 256; ++encoded) {
        std::vector<int32_t> ids(4);
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = (encoded >> (2*i)) & 3;
        for (uint32_t slots = 1; slots <= 5; ++slots) {
            const auto waves = korgis::ssd::plan_expert_waves(ids, 4, slots);
            std::array<int, 4> selected{}, seen{};
            std::vector<int> covered(ids.size(), 0);
            for (auto id : ids) selected[id] = 1;
            for (const auto & wave : waves) {
                assert(!wave.experts.empty() && wave.experts.size() <= slots);
                assert(std::is_sorted(wave.experts.begin(), wave.experts.end()));
                for (auto expert : wave.experts) ++seen[expert];
                const auto mask = korgis::ssd::wave_route_ids(wave, ids.size());
                for (std::size_t i = 0; i < mask.size(); ++i) {
                    if (mask[i] == -1) continue;
                    assert(wave.experts[mask[i]] == ids[i]);
                    ++covered[i];
                }
            }
            assert(seen == selected);
            for (auto n : covered) assert(n == 1);
            const auto distinct = std::count(selected.begin(), selected.end(), 1);
            assert(waves.size() == (static_cast<std::size_t>(distinct)+slots-1)/slots);
        }
    }
    for (const auto & invalid : std::vector<std::vector<int32_t>>{{}, {-1}, {4}}) {
        try {
            korgis::ssd::plan_expert_waves(invalid, 4, 2);
            assert(false);
        } catch (const std::invalid_argument &) {}
    }
    try {
        korgis::ssd::plan_expert_waves({0}, 4, 0);
        assert(false);
    } catch (const std::invalid_argument &) {}
    try {
        korgis::ssd::wave_route_ids({{0}, {{0, 0}, {0, 0}}}, 1);
        assert(false);
    } catch (const std::invalid_argument &) {}

    const int fds[] = {open(argv[1], O_RDONLY), open(argv[2], O_RDONLY)};
    assert(fds[0] >= 0 && fds[1] >= 0);
    // Two shards, two 4-byte expert slabs after a 4-byte header.
    // Parallel reads share a descriptor but must not mutate its position.
    assert(lseek(fds[0], 2, SEEK_SET) == 2);
    auto check = [&](std::size_t shard, std::uint64_t expert, unsigned char expected) {
        std::array<unsigned char, 6> out{};
        out.front() = out.back() = 0xcc;
        auto r = read_expert(fds, 2, shard, 4, 8, 4, expert, out.data() + 1, 4);
        assert(r.status == read_status::ok && r.bytes == 4);
        assert(out.front() == 0xcc && out.back() == 0xcc);
        for (std::size_t i = 1; i < 5; ++i) assert(out[i] == expected);
    };
    std::thread a([&] { for (int i = 0; i < 100; ++i) check(0, 0, 'a'); });
    std::thread b([&] { for (int i = 0; i < 100; ++i) check(0, 1, 'b'); });
    a.join();
    b.join();
    check(1, 1, 'd');
    assert(lseek(fds[0], 0, SEEK_CUR) == 2);
    std::array<unsigned char, 4> out{};
    auto reject = [&](std::size_t shard, std::uint64_t offset, std::uint64_t size,
                      std::uint64_t stride, std::uint64_t expert, std::size_t cap) {
        auto r = read_expert(fds, 2, shard, offset, size, stride, expert, out.data(), cap);
        assert(r.status == read_status::invalid_range && r.bytes == 0);
        for (auto v : out) assert(v == 0);
    };
    reject(2, 4, 8, 4, 0, 4);
    reject(0, 4, 8, 4, 2, 4);
    reject(0, 4, 8, 4, 0, 3);
    reject(0, 4, 8, 0, 0, 4);
    reject(0, 4, 7, 4, 0, 4);
    reject(0, 4, 12, 4, 0, 4);
    reject(0, std::numeric_limits<std::uint64_t>::max(), 8, 4, 0, 4);
    // Real descriptor and deterministic injected read interruptions/short reads.
    int calls = 0;
    auto interrupted = [&](int fd, void * dst, std::size_t size, off_t offset) -> ssize_t {
        ++calls;
        if (calls == 1) {
            errno = EINTR;
            return -1;
        }
        assert(offset == (calls == 2 ? 8 : 10));
        return ::pread(fd, dst, std::min<std::size_t>(size, 2), offset);
    };
    auto r = korgis::ssd::detail::read_expert_with(
        fds, 2, 0, 4, 8, 4, 1, out.data(), 4, interrupted);
    assert(r.status == read_status::ok && r.bytes == 4 && calls == 3);
    for (auto v : out) assert(v == 'b');

    for (const bool eof : {true, false}) {
        calls = 0;
        auto incomplete = [&](int fd, void * dst, std::size_t size, off_t offset) -> ssize_t {
            if (++calls == 1) return ::pread(fd, dst, std::min<std::size_t>(size, 2), offset);
            assert(offset == 10);
            errno = EIO;
            return eof ? 0 : -1;
        };
        r = korgis::ssd::detail::read_expert_with(
            fds, 2, 0, 4, 8, 4, 1, out.data(), 4, incomplete);
        assert(r.status == (eof ? read_status::short_read : read_status::io_error));
        assert(r.bytes == 2 && calls == 2);
    }
    std::array<unsigned char, 10> pair{};
    pair.front() = pair.back() = 0xcc;
    calls = 0;
    auto counted = [&](int fd, void * dst, std::size_t size, off_t offset) -> ssize_t {
        ++calls;
        assert(size == 8 && offset == 4);
        return ::pread(fd, dst, size, offset);
    };
    r = korgis::ssd::detail::read_experts_with(
        fds, 2, 0, 4, 8, 4, 0, 2, pair.data()+1, 8, counted);
    assert(r.status == read_status::ok && r.bytes == 8 && calls == 1);
    assert(pair.front() == 0xcc && pair.back() == 0xcc);
    for (int i = 1; i <= 8; ++i) assert(pair[i] == (i <= 4 ? 'a' : 'b'));
    for (const auto count : {0ull, 3ull, std::numeric_limits<unsigned long long>::max()}) {
        r = korgis::ssd::read_experts(fds, 2, 0, 4, 8, 4, 0, count, pair.data()+1, 8);
        assert(r.status == read_status::invalid_range && r.bytes == 0);
    }
    assert(korgis::ssd::read_experts(fds, 2, 0, 4, 8, 4, 1, 2, pair.data()+1, 8).status
        == read_status::invalid_range);
    assert(korgis::ssd::read_experts(fds, 2, 0, 4, 8, 4, 0, 2, pair.data()+1, 7).status
        == read_status::invalid_range);

    struct fill { int expert; int slot; };
    const std::vector<fill> fills{{0, 3}, {1, 4}, {3, 5}, {4, 8}, {5, 9}};
    const auto merged = korgis::ssd::coalesce_fills(fills, 2);
    assert(merged.size() == 3 && merged[0].count == 2 && merged[1].expert == 3 &&
           merged[1].count == 1 && merged[2].slot == 8 && merged[2].count == 2);
    assert(korgis::ssd::coalesce_fills(fills, 1).size() == fills.size());
    korgis::ssd::read_pipeline pipe(4);
    assert(pipe.slot_count() == 2 && pipe.staging_bytes() == 32);
    const auto chunks = korgis::ssd::coalesce_fills(std::vector<fill>{{0, 0}, {1, 1}, {0, 3}}, 2);
    std::promise<void> second_started;
    auto started = second_started.get_future();
    std::size_t uploads = 0;
    const bool success = pipe.run(chunks,
        [&](const auto & c, void * dst, std::size_t cap) {
            if (c.slot == 3) second_started.set_value();
            return korgis::ssd::read_experts(fds, 2, 0, 4, 8, 4, c.expert, c.count, dst, cap).status
                == read_status::ok;
        },
        [&](const auto & c, const void * dst) {
            if (uploads == 0) assert(started.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
            const auto * data = static_cast<const unsigned char *>(dst);
            assert(data[0] == 'a' && c.slot == (uploads == 0 ? 0u : 3u));
            if (c.count == 2) assert(data[4] == 'b');
            ++uploads;
        });
    assert(success && uploads == 2);
    uploads = 0;
    assert(!pipe.run(chunks, [](const auto & c, void *, std::size_t) { return c.slot != 3; },
        [&](const auto &, const void *) { ++uploads; }));
    assert(uploads == 1);
    try {
        pipe.run(chunks, [](const auto &, void *, std::size_t) { return true; },
            [](const auto &, const void *) { throw std::runtime_error("injected upload failure"); });
        assert(false);
    } catch (const std::runtime_error &) {}
    assert(pipe.run(chunks, [](const auto &, void *, std::size_t) { return true; },
        [](const auto &, const void *) {}));
    // Two actual readers can be active simultaneously, with ordered uploads.
    korgis::ssd::read_pipeline pool(4, 2);
    assert(pool.worker_count() == 2 && pool.slot_count() == 3 && pool.staging_bytes() == 48);
    const std::vector<korgis::ssd::expert_chunk> jobs{{0,0,1},{1,1,1},{0,2,1},{1,3,1},{0,4,1}};
    std::mutex gate;
    std::condition_variable arrived;
    unsigned entered = 0;
    uploads = 0;
    assert(pool.run(jobs, [&](const auto & c, void * dst, std::size_t cap) {
        if (c.slot < 2) {
            std::unique_lock<std::mutex> lock(gate);
            ++entered;
            arrived.notify_all();
            if (!arrived.wait_for(lock, std::chrono::seconds(2), [&] { return entered == 2; })) return false;
        }
        return korgis::ssd::read_experts(fds, 2, 0, 4, 8, 4, c.expert, c.count, dst, cap).status
            == read_status::ok;
    }, [&](const auto & c, const void * dst) {
        assert(c.slot == uploads++);
        assert(static_cast<const unsigned char *>(dst)[0] == (c.expert ? 'b' : 'a'));
    }));
    assert(uploads == jobs.size());
    uploads = 0;
    assert(!pool.run(jobs, [](const auto & c, void *, std::size_t) { return c.slot != 0; },
        [&](const auto &, const void *) { ++uploads; }));
    assert(uploads == 0);
    // Failed and throwing callbacks must leave no worker using old arguments.
    try {
        pool.run(jobs, [](const auto &, void *, std::size_t) { return true; },
            [](const auto &, const void *) { throw std::runtime_error("upload"); });
        assert(false);
    } catch (const std::runtime_error &) {}
    assert(pool.run(jobs, [](const auto &, void *, std::size_t) { return true; },
        [](const auto &, const void *) {}));
    // Shared staging geometry: the reserve is part of, not additional to,
    // the 64 MiB ceiling. Probe edge cases without large allocations.
    using pipeline = korgis::ssd::read_pipeline;
    for (auto stride : {std::size_t(4), pipeline::budget/4, pipeline::budget/2, pipeline::budget-1}) {
        const auto reserve = std::min<std::size_t>(16ull*1024*1024, pipeline::budget-stride);
        for (auto workers : {1u, 2u, 4u}) {
            const auto g = pipeline::layout(stride, workers, reserve);
            assert(g.slab >= stride && g.slots >= 1 && g.bytes() <= pipeline::budget);
            assert(g.lookahead == reserve && g.workers >= 1);
        }
    }
    assert(korgis::ssd::first_selected_run({1,2,4,5}, 8).count == 2);
    assert(korgis::ssd::first_selected_run({1,2,4,5}, 1).count == 1);
    assert(korgis::ssd::first_selected_run({}, 4).count == 0);
    try {
        korgis::ssd::first_selected_run({1,1}, 4);
        assert(false);
    } catch (const std::invalid_argument &) {}

    pipeline ahead(4, 2, 8);
    assert(ahead.staging_bytes() == 56 && ahead.lookahead_capacity() == 8);
    std::promise<void> look_started, release_read;
    auto look_started_future = look_started.get_future();
    auto release_future = release_read.get_future();
    ahead.start_lookahead([&](void * dst, std::size_t cap) {
        look_started.set_value();
        if (release_future.wait_for(std::chrono::seconds(2)) != std::future_status::ready) return false;
        return korgis::ssd::read_experts(fds, 2, 0, 4, 8, 4, 1, 1, dst, cap).status == read_status::ok;
    });
    // Simulated compute can run after submission while the selected read is
    // still pending. No timing assertion about actual SSD/GPU throughput.
    assert(look_started_future.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    assert(ahead.lookahead_data() == nullptr);
    try {
        ahead.run(jobs, [](const auto &, void *, std::size_t) { return true; },
            [](const auto &, const void *) {});
        assert(false);
    } catch (const std::logic_error &) {}
    release_read.set_value();
    assert(ahead.wait_lookahead());
    std::array<unsigned char, 10> look_out{};
    look_out.front() = look_out.back() = 0xcc;
    std::size_t reused = 0;
    calls = 0;
    assert(korgis::ssd::read_with_lookahead(0, 2, 4, look_out.data()+1, 8, {1,1},
        ahead.lookahead_data(), ahead.lookahead_capacity(), reused,
        [&](std::size_t first, std::size_t count, void * dst, std::size_t cap) {
            ++calls;
            assert(first == 0 && count == 1);
            return korgis::ssd::read_experts(fds, 2, 0, 4, 8, 4, first, count, dst, cap).status == read_status::ok;
        }));
    assert(calls == 1 && reused == 4 && look_out[1] == 'a' && look_out[5] == 'b');
    assert(look_out.front() == 0xcc && look_out.back() == 0xcc);
    ahead.clear_lookahead();
    assert(ahead.lookahead_data() == nullptr);
    ahead.start_lookahead([](void *, std::size_t) { return false; });
    assert(!ahead.wait_lookahead() && ahead.lookahead_data() == nullptr);
    ahead.clear_lookahead();
    ahead.start_lookahead([](void *, std::size_t) -> bool { throw std::runtime_error("read"); });
    try {
        ahead.wait_lookahead();
        assert(false);
    } catch (const std::runtime_error &) {}
    ahead.clear_lookahead();
    ahead.start_lookahead([](void *, std::size_t) { return true; });
    assert(ahead.wait_lookahead());
    ahead.clear_lookahead();
    // Middle intersection must read only the leading and trailing ranges.
    std::array<unsigned char, 12> mixed{};
    const std::array<unsigned char, 4> middle{{9,9,9,9}};
    std::vector<std::size_t> read_ids;
    assert(korgis::ssd::read_with_lookahead(3, 3, 4, mixed.data(), mixed.size(), {4,1},
        middle.data(), middle.size(), reused,
        [&](std::size_t first, std::size_t count, void * dst, std::size_t) {
            read_ids.push_back(first);
            assert(count == 1);
            std::memset(dst, static_cast<int>(first), 4);
            return true;
        }));
    assert((read_ids == std::vector<std::size_t>{3,5}) && reused == 4);
    assert(mixed[0] == 3 && mixed[4] == 9 && mixed[8] == 5);
    std::array<unsigned char, 10> rows{};
    rows.front() = rows.back() = 0xcc;
    std::vector<uint32_t> remap;
    calls = 0;
    auto row_read = [&](int fd, void * dst, std::size_t n, off_t off) -> ssize_t {
        ++calls;
        assert(off == 4 && n == 8);
        return ::pread(fd, dst, n, off);
    };
    assert(korgis::ssd::gather_rows(fds, 2, 0, 4, 8, 4, {1, 0, 1},
                                  rows.data()+1, 8, remap, row_read));
    assert((remap == std::vector<uint32_t>{1, 0, 1}));
    assert(calls == 1 && rows[1] == 'a' && rows[5] == 'b');
    assert(rows.front() == 0xcc && rows.back() == 0xcc);
    calls = 0;
    assert(!korgis::ssd::gather_rows(fds, 2, 0, 4, 8, 4, {0, 2},
                                   rows.data()+1, 8, remap, row_read));
    assert(remap.empty() && calls == 0);
    assert(!korgis::ssd::gather_rows(fds, 2, 0, 4, 8, 4, {0, 1},
                                   rows.data()+1, 7, remap, row_read));
    assert(remap.empty() && calls == 0);
    auto failed_row = [](int, void *, std::size_t, off_t) -> ssize_t {
        errno = EIO;
        return -1;
    };
    assert(!korgis::ssd::gather_rows(fds, 2, 0, 4, 8, 4, {0, 1},
                                   rows.data()+1, 8, remap, failed_row));
    assert(remap.empty());
    calls = 0;
    auto selected_one = [&](int fd, void * dst, std::size_t n, off_t off) -> ssize_t {
        ++calls;
        assert(off == 8 && n == 4);
        return ::pread(fd, dst, n, off);
    };
    assert(korgis::ssd::gather_rows(fds, 2, 0, 4, 8, 4, {1, 1},
                                  rows.data()+1, 4, remap, selected_one));
    assert(calls == 1 && (remap == std::vector<uint32_t>{0, 0}) && rows[1] == 'b');
    close(fds[0]);
    assert(read_expert(fds, 2, 0, 4, 8, 4, 0, out.data(), 4).status == read_status::io_error);
    close(fds[1]);
}
