// Co-resident allocation rehearsal using exact no_alloc buffer rows.
// Not a model load, graph execution, physical upper bound or admission bypass.
// Only a fixed, independently supervised process may send stage grants.
#pragma once

#include "ggml-cpp.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace korgis::replay {
constexpr uint64_t mib = 1024*1024;
constexpr uint64_t chunk_cap = 256*mib;
constexpr uint64_t total_cap = 5ull*1024*mib;
struct row {
    const char * component;
    ggml_backend_buffer_type_t buft;
    uint64_t bytes;
};

inline void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

inline uint64_t footprint() {
#ifdef __APPLE__
    task_vm_info_data_t vm {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm), &count) == KERN_SUCCESS &&
            count >= TASK_VM_INFO_REV0_COUNT) return vm.phys_footprint;
#endif
    return 0;
}

inline void phase(const char * event, uint64_t id, uint64_t bytes) {
    std::cout << "{\"event\":\"" << event << "\",\"id\":" << id
              << ",\"held_bytes\":" << bytes << ",\"footprint_bytes\":";
    auto fp = footprint();
    if (fp) std::cout << fp; else std::cout << "null";
    std::cout << "}" << std::endl;
}

inline bool command(const std::string & expected) {
    std::string line;
    if (!std::getline(std::cin, line) || line == "stop") return false;
    require(line == expected, "invalid replay grant");
    return true;
}

inline int run(const std::vector<row> & rows, bool fixture = false) {
    uint64_t total = 0, held = 0, id = 0;
    for (const auto & r : rows) {
        require(r.buft && r.bytes <= total_cap-total, "replay geometry cap exceeded");
        total += r.bytes;
    }
    require(total && rows.size() <= 64, "invalid replay geometry");
    std::cout << "{\"event\":\"plan\",\"total_bytes\":" << total
              << ",\"fixture\":" << (fixture ? "true" : "false") << ",\"rows\":[";
    bool first = true;
    for (const auto & r : rows) {
        if (!r.bytes) continue;
        auto dev = ggml_backend_buft_get_device(r.buft);
        const bool host = ggml_backend_buft_is_host(r.buft);
        require(host || dev, "unidentified replay buffer");
        if (!first) std::cout << ",";
        first = false;
        std::cout << "{\"component\":\"" << r.component << "\",\"bytes\":" << r.bytes
                  << ",\"host_buffer\":" << (host ? "true" : "false") << "}";
    }
    std::cout << "]}" << std::endl;
    if (!command("begin")) return 2;
    std::vector<ggml_backend_buffer_ptr> buffers;
    for (const auto & r : rows) {
        for (uint64_t remaining = r.bytes; remaining;) {
            auto bytes = std::min(remaining, chunk_cap);
            ++id;
            std::cout << "{\"event\":\"request\",\"id\":" << id
                      << ",\"bytes\":" << bytes << "}" << std::endl;
            if (!command("admit " + std::to_string(id))) return 2;
            if (!ggml_backend_buft_is_host(r.buft)) {
                size_t free = 0, total_device = 0;
                ggml_backend_dev_memory(ggml_backend_buft_get_device(r.buft), &free, &total_device);
                require(total_device && free >= bytes + 128*mib && free <= total_device,
                        "device headroom unavailable");
            }
            ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer(r.buft, bytes));
            require(buffer != nullptr, "replay allocation failed");
            const auto actual = ggml_backend_buffer_get_size(buffer.get());
            require(actual >= bytes && actual <= bytes+65536, "replay allocation geometry mismatch");
            ggml_backend_buffer_clear(buffer.get(), 0x5a);
            buffers.push_back(std::move(buffer));
            held += actual;
            remaining -= bytes;
            phase("allocated", id, held);
        }
    }
    phase("held", id, held);
    if (!command("release")) return 2;
    buffers.clear();
    phase("released", id, 0);
    return 0;
}
} // namespace korgis::replay
