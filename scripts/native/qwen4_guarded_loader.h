// Diagnostic-only hooks for the isolated loader and supervised HTTP worker.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

namespace korgis::load_guard {
constexpr uint64_t mib = 1024*1024;
constexpr uint64_t single_cap = 2048*mib;
constexpr uint64_t total_cap = 5ull*1024*mib;
// Publish the owner before any server thread can observe an active guard.
inline std::atomic<bool> active{false};
inline uint64_t sequence = 0, requested = 0;
inline std::thread::id owner;
inline void require(bool ok, const char * reason) {
    if (!ok) throw std::runtime_error(reason);
}
inline void command(const std::string & expected) {
    std::string line;
    require(bool(std::getline(std::cin,line)) && line == expected, "guard refused");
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
inline void print_footprint() {
    auto fp = footprint();
    if (fp) std::cout << fp; else std::cout << "null";
}
inline uint64_t before(const char * kind, uint64_t bytes) {
    if (!active || !bytes) return 0;
    require(owner == std::this_thread::get_id(), "unqualified allocation thread");
    if (bytes > single_cap || bytes > total_cap-requested || sequence >= 512) {
        std::cout << "{\"event\":\"native_refusal\",\"reason\":\"allocation_cap\",\"bytes\":" << bytes << "}" << std::endl;
        throw std::runtime_error("native allocation cap exceeded");
    }
    const auto id = ++sequence;
    std::cout << "{\"event\":\"request\",\"id\":" << id << ",\"kind\":\"" << kind
              << "\",\"bytes\":" << bytes << "}" << std::endl;
    command("admit "+std::to_string(id));
    requested += bytes;
    return id;
}
inline void after(uint64_t id, uint64_t expected, uint64_t actual) {
    if (!id) return;
    require(actual >= expected && actual <= expected+65536, "native allocation geometry mismatch");
    std::cout << "{\"event\":\"allocated\",\"id\":" << id << ",\"bytes\":" << actual
              << ",\"footprint_bytes\":";
    print_footprint();
    std::cout << "}" << std::endl;
    command("continue "+std::to_string(id));
}
inline void checkpoint(const char * name, uint64_t model, uint64_t context, uint64_t compute) {
    std::cout << "{\"event\":\"" << name << "\",\"model_bytes\":" << model
              << ",\"context_bytes\":" << context << ",\"compute_bytes\":" << compute
              << ",\"footprint_bytes\":";
    print_footprint();
    std::cout << "}" << std::endl;
    command(std::string("continue ")+name);
}
inline void start() {
    require(!active, "duplicate start");
    owner = std::this_thread::get_id();
    command("begin");
    active = true;
}
} // namespace korgis::load_guard
