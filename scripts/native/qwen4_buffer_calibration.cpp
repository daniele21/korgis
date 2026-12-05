// Fixed synthetic native allocator calibration. No GGUF, graph or inference.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "expert_range_reader.h"
#include "selected_row_reader.h"
#include "expert_read_pipeline.h"
#include <array>
#include <limits>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __APPLE__
#include <mach/mach.h>
#endif

static constexpr size_t mib = 1024 * 1024;
static void require(bool ok, const char * error) {
    if (!ok) throw std::runtime_error(error);
}

struct observation {
    size_t available = 0;
    size_t total = 0;
    uint64_t footprint = 0;
    bool footprint_measured = false;
};

static observation observe(ggml_backend_dev_t device) {
    observation result;
    ggml_backend_dev_memory(device, &result.available, &result.total);
#ifdef __APPLE__
    task_vm_info_data_t vm {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&vm), &count) == KERN_SUCCESS &&
            count >= TASK_VM_INFO_REV0_COUNT) {
        result.footprint = vm.phys_footprint;
        result.footprint_measured = true;
    }
#endif
    return result;
}

static void print_observation(const observation & value) {
    std::cout << "{\"device_available_bytes\":";
    if (value.total && value.available <= value.total) std::cout << value.available;
    else std::cout << "null";
    std::cout << ",\"device_total_or_recommended_bytes\":";
    if (value.total) std::cout << value.total; else std::cout << "null";
    std::cout << ",\"process_physical_footprint_bytes\":";
    if (value.footprint_measured) std::cout << value.footprint; else std::cout << "null";
    std::cout << "}";
}

static void run(bool metal, size_t bytes) {
    auto device = ggml_backend_dev_by_type(metal ? GGML_BACKEND_DEVICE_TYPE_GPU :
                                                GGML_BACKEND_DEVICE_TYPE_CPU);
    if (metal && !device) device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    require(device != nullptr, "requested device unavailable");
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    require(backend != nullptr, "backend unavailable");
    const auto before = observe(device);
    if (metal) require(before.total && before.available >= bytes + 128*mib,
                       "device headroom unavailable");
    observation allocated, touched, released;
    size_t actual = 0;
    {
        ggml_context_ptr ctx(ggml_init({mib, nullptr, true}));
        require(ctx != nullptr, "metadata context unavailable");
        auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, bytes);
        require(tensor && ggml_nbytes(tensor) == bytes, "unexpected tensor geometry");
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        require(buffer != nullptr, "buffer allocation failed");
        actual = ggml_backend_buffer_get_size(buffer.get());
        require(actual >= bytes && actual <= bytes + 64*1024, "unexpected allocation geometry");
        allocated = observe(device);
        // Reuse a single bounded staging buffer, touch and verify every byte.
        std::vector<uint8_t> staging(mib, 0x5a);
        for (size_t offset = 0; offset < bytes; offset += staging.size()) {
            ggml_backend_tensor_set(tensor, staging.data(), offset, staging.size());
        }
        ggml_backend_synchronize(backend.get());
        touched = observe(device);
        for (size_t offset = 0; offset < bytes; offset += staging.size()) {
            std::fill(staging.begin(), staging.end(), 0);
            ggml_backend_tensor_get(tensor, staging.data(), offset, staging.size());
            require(std::all_of(staging.begin(), staging.end(),
                [](uint8_t v) { return v == 0x5a; }), "copy verification failed");
        }
        ggml_backend_synchronize(backend.get());
    }
    released = observe(device);
    const std::string desc = ggml_backend_dev_description(device);
    std::cout << "{\"schema\":\"korgis-native-buffer-calibration-v1\",\"backend\":\""
              << (metal ? "metal" : "cpu") << "\",\"paravirtual_device\":"
              << (desc.find("Paravirtual") != std::string::npos ? "true" : "false")
              << ",\"requested_bytes\":" << bytes << ",\"backend_buffer_bytes\":" << actual
              << ",\"staging_cap_bytes\":" << mib
              << ",\"copy_verified\":true,\"model_loaded\":false,\"inference_exercised\":false"
              << ",\"load_authorized\":false,\"physical_upper_bound\":null,\"before\":";
    print_observation(before);
    std::cout << ",\"allocated\":"; print_observation(allocated);
    std::cout << ",\"touched\":"; print_observation(touched);
    std::cout << ",\"released\":"; print_observation(released);
    std::cout << "}\n";
}

// Real GGUF bytes, selected by the source-owned supervisor from a verified
// descriptor. I8 storage is a byte-roundtrip diagnostic, not quantized math.
static void run_payload(bool metal, const std::string & kind, int fd,
                        uint64_t offset, uint64_t span, uint64_t stride) {
    require(fd >= 0 && stride && stride <= 8*mib && span % stride == 0,
            "invalid payload geometry");
    const auto count = span / stride;
    const bool single = kind == "static";
    require((single && count == 1) || (!single && count >= 2 && count <= UINT32_MAX),
            "invalid selected geometry");
    const size_t bytes = size_t(stride) * (single ? 1 : 2);
    auto device = ggml_backend_dev_by_type(metal ? GGML_BACKEND_DEVICE_TYPE_GPU :
                                                GGML_BACKEND_DEVICE_TYPE_CPU);
    if (metal && !device) device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    require(device != nullptr, "requested device unavailable");
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    require(backend != nullptr, "backend unavailable");
    const auto before = observe(device);
    if (metal) require(before.total && before.available >= bytes + 128*mib,
                       "device headroom unavailable");
    observation allocated, touched, released;
    size_t actual = 0, staging_bytes = 0;
    {
        ggml_context_ptr ctx(ggml_init({mib, nullptr, true}));
        require(ctx != nullptr, "metadata context unavailable");
        auto * tensor = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, bytes);
        require(tensor && ggml_nbytes(tensor) == bytes, "unexpected payload geometry");
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        require(buffer != nullptr, "payload allocation failed");
        actual = ggml_backend_buffer_get_size(buffer.get());
        require(actual >= bytes && actual <= bytes + 64*1024, "unexpected allocation geometry");
        allocated = observe(device);
        std::vector<uint8_t> expected(stride), observed(stride);
        auto read_one = [&](uint64_t id, void * dst) {
            const auto result = korgis::ssd::read_expert(&fd, 1, 0, offset, span,
                                                         stride, id, dst, stride);
            require(result.status == korgis::ssd::read_status::ok && result.bytes == stride,
                    "payload reference read failed");
        };
        staging_bytes = 2*stride;
        if (kind == "experts") {
            korgis::ssd::read_pipeline pipe(stride, 2);
            staging_bytes += pipe.staging_bytes();
            require(pipe.staging_bytes() <= 64*mib, "pipeline staging exceeded");
            const std::vector<korgis::ssd::expert_chunk> chunks{{0,0,1},{size_t(count-1),1,1}};
            require(pipe.run(chunks,
                [&](const auto & c, void * dst, size_t cap) {
                    const auto result = korgis::ssd::read_experts(&fd, 1, 0, offset, span,
                        stride, c.expert, c.count, dst, cap);
                    return result.status == korgis::ssd::read_status::ok && result.bytes == stride;
                },
                [&](const auto & c, const void * dst) {
                    ggml_backend_tensor_set(tensor, dst, c.slot*stride, stride);
                    ggml_backend_synchronize(backend.get());
                }), "selected expert upload failed");
        } else if (kind == "ple") {
            std::vector<uint8_t> rows(bytes);
            std::vector<uint32_t> remap;
            const auto last = uint32_t(count-1);
            require(korgis::ssd::gather_rows(&fd, 1, 0, offset, span, stride,
                {last, 0, last}, rows.data(), rows.size(), remap, ::pread)
                && remap == std::vector<uint32_t>{1,0,1}, "PLE gather/remap failed");
            staging_bytes += rows.size();
            ggml_backend_tensor_set(tensor, rows.data(), 0, bytes);
            ggml_backend_synchronize(backend.get());
        } else {
            read_one(0, expected.data());
            ggml_backend_tensor_set(tensor, expected.data(), 0, bytes);
            ggml_backend_synchronize(backend.get());
        }
        touched = observe(device);
        for (size_t slot = 0; slot < (single ? 1u : 2u); ++slot) {
            read_one(slot == 0 ? 0 : count-1, expected.data());
            ggml_backend_tensor_get(tensor, observed.data(), slot*stride, stride);
            ggml_backend_synchronize(backend.get());
            require(expected == observed, "payload roundtrip mismatch");
        }
    }
    released = observe(device);
    const std::string desc = ggml_backend_dev_description(device);
    std::cout << "{\"schema\":\"korgis-native-payload-calibration-v1\",\"backend\":\""
              << (metal ? "metal" : "cpu") << "\",\"component\":\"" << kind
              << "\",\"paravirtual_device\":"
              << (desc.find("Paravirtual") != std::string::npos ? "true" : "false")
              << ",\"requested_bytes\":" << bytes << ",\"backend_buffer_bytes\":" << actual
              << ",\"staging_bytes\":" << staging_bytes
              << ",\"selected_count\":" << (single ? 1 : 2)
              << ",\"copy_verified\":true,\"model_loaded\":false,\"inference_exercised\":false"
              << ",\"load_authorized\":false,\"physical_upper_bound\":null,\"before\":";
    print_observation(before);
    std::cout << ",\"allocated\":"; print_observation(allocated);
    std::cout << ",\"touched\":"; print_observation(touched);
    std::cout << ",\"released\":"; print_observation(released);
    std::cout << "}\n";
}

static uint64_t number(const char * value) {
    const std::string s(value);
    require(!s.empty() && s.find_first_not_of("0123456789") == std::string::npos,
            "invalid numeric argument");
    return std::stoull(s);
}

int main(int argc, char ** argv) {
    if ((argc != 3 && argc != 7) ||
            (std::strcmp(argv[1], "cpu") && std::strcmp(argv[1], "metal"))) return 2;
    const std::string mode(argv[2]);
    if (argc == 3 && mode != "8" && mode != "32" && mode != "128" && mode != "256") return 2;
    if (argc == 7 && mode != "static" && mode != "ple" && mode != "experts") return 2;
    const bool metal = std::strcmp(argv[1], "metal") == 0;
#ifndef __APPLE__
    if (metal) return 2;
#endif
    llama_backend_init();
    int rc = 2;
    try {
        if (argc == 3) run(metal, size_t(number(argv[2])) * mib);
        else {
            const auto fd = number(argv[3]);
            require(fd <= uint64_t(std::numeric_limits<int>::max()), "invalid descriptor");
            run_payload(metal, mode, int(fd), number(argv[4]), number(argv[5]), number(argv[6]));
        }
        rc = 0;
    } catch (const std::exception &) {
        std::cerr << "native buffer calibration failed\n";
    }
    llama_backend_free();
    return rc;
}
