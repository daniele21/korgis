#include "expert_range_reader.h"
#include <array>
#include <cassert>
#include <fcntl.h>
#include <limits>
#include <thread>

using korgis::ssd::read_expert;
using korgis::ssd::read_status;

int main(int argc, char ** argv) {
    assert(argc == 3);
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
    close(fds[0]);
    assert(read_expert(fds, 2, 0, 4, 8, 4, 0, out.data(), 4).status == read_status::io_error);
    close(fds[1]);
}
