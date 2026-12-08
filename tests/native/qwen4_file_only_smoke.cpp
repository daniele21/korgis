// Linked to the exact patched llama core, not a second mmap implementation.
// Synthetic bytes only; Release builds use explicit checks, never assert().
#include "llama-mmap.h"
#include "korgis-expert-range-reader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "korgis-expert-read-pipeline.h"
#include "korgis-expert-prefill-budget.h"
#include <atomic>
#include "korgis-selected-row-reader.h"
#include <array>
#include <cmath>
#include <cstring>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#ifdef __APPLE__
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif
#include <unistd.h>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct temporary_file {
    std::string path;
    int fd = -1;
    explicit temporary_file(const char * root) : path(std::string(root) + "/korgis-file-only-XXXXXX") {
        fd = mkstemp(path.data());
        require(fd >= 0, "mkstemp failed");
    }
    ~temporary_file() {
        if (fd >= 0) close(fd);
        unlink(path.c_str());
    }
};

struct retained_fd {
    int value = -1;
    ~retained_fd() { if (value >= 0) close(value); }
};

static bool is_mapped(void * address, size_t page) {
#ifdef __APPLE__
    // Darwin mincore reports page state, not the existence of a VM region.
    // mach_vm_region returns the next region when the address lies in a hole.
    const auto target = reinterpret_cast<mach_vm_address_t>(address);
    mach_vm_address_t start = target;
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info {};
    mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    const kern_return_t rc = mach_vm_region(mach_task_self(), &start, &size,
        VM_REGION_BASIC_INFO_64, reinterpret_cast<vm_region_info_t>(&info), &count, &object);
    if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
    if (rc == KERN_INVALID_ADDRESS) return false;
    require(rc == KERN_SUCCESS, "mach_vm_region failed");
    if (start > target) return false;
    require(target - start < size && page <= size - (target - start),
            "VM region does not contain complete page");
    return true;
#else
    unsigned char state = 0;
    errno = 0;
    const int rc = mincore(address, page, &state);
    if (rc == 0) return true;
    require(errno == ENOMEM, "unexpected mincore failure");
    return false;
#endif
}

// Real GGML routed matmul/SwiGLU/down operations, resident vs selected reads.
// Synthetic F32 CPU only; not the production Qwen cache or Metal execution.
static void routed_equivalence(const char * root, bool require_routed_gpu) {
    constexpr int width = 32, experts = 8, selected = 2, tokens = 3;
    constexpr size_t stride = width*width*sizeof(float), tensor_bytes = experts*stride;
    temporary_file file(root);
    std::array<std::vector<float>, 3> original;
    for (size_t p = 0; p < original.size(); ++p) {
        auto & weights = original[p];
        weights.resize(experts*width*width);
        for (size_t i = 0; i < weights.size(); ++i) {
            weights[i] = float(int((i*13 + i/(width*width)*7 + p*11) % 31)-15)/128.0f;
        }
        require(pwrite(file.fd, weights.data(), tensor_bytes, p*tensor_bytes)
                == static_cast<ssize_t>(tensor_bytes), "routed fixture write");
    }
    const std::vector<int32_t> routes{7, 1, 3, 7, 1, 3};
    auto compute = [&](const std::vector<int32_t> & slot_experts,
                       const std::vector<int32_t> & mapped) {
        const bool streamed = !slot_experts.empty();
        const auto slots = slot_experts.size();
        require(mapped.size() == routes.size(), "route shape mismatch");
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({8*1024*1024, nullptr, false}), &ggml_free);
        require(ctx != nullptr, "routed compute context");
        auto * input = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, 1, tokens);
        auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, selected, tokens);
        for (int i = 0; i < width*tokens; ++i) {
            static_cast<float *>(input->data)[i] = float(i%11 - 5)/32.0f;
        }
        std::memcpy(ids->data, mapped.data(), mapped.size()*sizeof(int32_t));
        std::array<ggml_tensor *, 3> weights{};
        for (size_t p = 0; p < weights.size(); ++p) {
            weights[p] = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, width,
                                           streamed ? static_cast<int64_t>(slots) : experts);
            if (!streamed) {
                std::memcpy(weights[p]->data, original[p].data(), tensor_bytes);
                continue;
            }
            struct fill { int expert; int slot; };
            std::vector<fill> fills;
            for (size_t s = 0; s < slots; ++s) fills.push_back({slot_experts[s], static_cast<int>(s)});
            korgis::ssd::read_pipeline pipe(stride, 2);
            const auto chunks = korgis::ssd::coalesce_fills(fills, pipe.capacity()/stride);
            std::atomic<size_t> bytes{0};
            require(pipe.run(chunks,
                [&](const auto & c, void * dst, size_t cap) {
                    const auto checked_read = [&](int fd, void * out, size_t n, off_t off) -> ssize_t {
                        const auto relative = static_cast<size_t>(off) - p*tensor_bytes;
                        if (relative >= tensor_bytes || n > tensor_bytes-relative ||
                                relative % stride || n % stride) { errno = EIO; return -1; }
                        for (size_t e = relative/stride; e < (relative+n)/stride; ++e) {
                            if (std::find(slot_experts.begin(), slot_experts.end(), e)
                                    == slot_experts.end()) { errno = EIO; return -1; }
                        }
                        bytes.fetch_add(n, std::memory_order_relaxed);
                        return ::pread(fd, out, n, off);
                    };
                    const auto r = korgis::ssd::detail::read_experts_with(&file.fd, 1, 0,
                        p*tensor_bytes, tensor_bytes, stride, c.expert, c.count, dst, cap, checked_read);
                    return r.status == korgis::ssd::read_status::ok;
                },
                [&](const auto & c, const void * src) {
                    std::memcpy(static_cast<unsigned char *>(weights[p]->data)+c.slot*stride,
                                src, c.count*stride);
                }), "routed selected reads failed");
            require(bytes.load(std::memory_order_relaxed) == slots*stride, "unexpected routed read volume");
        }
        auto * gate = ggml_mul_mat_id(ctx.get(), weights[0], input, ids);
        auto * up = ggml_mul_mat_id(ctx.get(), weights[1], input, ids);
        auto * mid = ggml_swiglu_split(ctx.get(), gate, up);
        auto * down = ggml_mul_mat_id(ctx.get(), weights[2], mid, ids);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, down);
        require(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS,
                "routed ggml compute failed");
        const auto * data = static_cast<const float *>(down->data);
        return std::vector<float>(data, data+ggml_nelements(down));
    };
    const auto resident = compute({}, routes);
    require(resident.size() == width*routes.size(), "routed result shape");
    const auto streamed = compute({3, 7, 1}, {1, 2, 0, 1, 2, 0});
    bool nonzero = false;
    for (size_t i = 0; i < resident.size(); ++i) {
        require(std::isfinite(resident[i]) && std::isfinite(streamed[i]) &&
                std::abs(resident[i]-streamed[i]) <= 1e-6f, "routed result mismatch");
        nonzero |= resident[i] != 0.0f;
    }
    require(nonzero, "trivial routed result");
    std::puts("PASS: synthetic F32 CPU GGML routed equivalence and exact selected reads");

    // Capacity 1 and 2 are smaller than the selected union of 3 experts.
    // GGML negative-ID masks, original top-k contributions and weighted sum.
    // This oracle does not exercise the production graph scheduler.
    const std::array<float, selected*tokens> coefficients{0.25f,0.75f,0.6f,0.4f,0.1f,0.9f};
    auto reduce = [&](const std::vector<float> & input) {
        std::vector<float> result(width*tokens, 0.0f);
        for (int t = 0; t < tokens; ++t) {
            for (int s = 0; s < selected; ++s) {
                const auto route = t*selected+s;
                for (int x = 0; x < width; ++x) {
                    result[t*width+x] += coefficients[route]*input[route*width+x];
                }
            }
        }
        return result;
    };
    const auto reference = reduce(resident);
    for (uint32_t capacity : {1u, 2u, 3u}) {
        const auto waves = korgis::ssd::plan_expert_waves(routes, experts, capacity);
        std::vector<float> restored(resident.size());
        std::vector<bool> seen(routes.size(), false);
        for (const auto & wave : waves) {
            const auto ids = korgis::ssd::wave_route_ids(wave, routes.size());
            const auto output = compute(wave.experts, ids);
            require(output.size() == resident.size(), "wave result shape");
            for (size_t route = 0; route < ids.size(); ++route) {
                for (int x = 0; x < width; ++x) {
                    const auto value = output[route*width+x];
                    if (ids[route] == -1) {
                        require(value == 0.0f, "masked route produced a value");
                    } else {
                        restored[route*width+x] = value;
                    }
                }
                if (ids[route] != -1) {
                    require(!seen[route], "duplicate route contribution");
                    seen[route] = true;
                }
            }
        }
        require(std::all_of(seen.begin(), seen.end(), [](bool v) { return v; }), "missing route");
        for (size_t i = 0; i < resident.size(); ++i) {
            require(std::isfinite(restored[i]) && std::abs(resident[i]-restored[i]) <= 1e-6f,
                    "wave route mismatch");
        }
        const auto reduced = reduce(restored);
        for (size_t i = 0; i < reference.size(); ++i) {
            require(std::abs(reference[i]-reduced[i]) <= 1e-6f, "wave reduction mismatch");
        }
    }
    std::puts("PASS: synthetic F32 CPU compact waves and original-order weighted reduction");

    // Exercise the real GGML scheduler's host-weight copy boundary with
    // shared device banks and independently copied maps. This is a scheduler
    // oracle, not a loaded Qwen model or a representative-device benchmark.
    auto * device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!device) device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!device) {
        require(!require_routed_gpu, "required routed GPU unavailable");
        std::puts("SKIP: compact wave scheduler device unavailable (CPU oracle passed)");
        return;
    }
    ggml_backend_ptr gpu(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    require(gpu && cpu, "scheduler oracle backend init");
    require(!ggml_backend_supports_buft(gpu.get(), ggml_backend_cpu_buffer_type()),
            "scheduler oracle requires independent host map copies");
    ggml_context_ptr map_ctx(ggml_init({1024*1024, nullptr, true}));
    ggml_context_ptr bank_ctx(ggml_init({1024*1024, nullptr, true}));
    ggml_context_ptr graph_ctx(ggml_init({2*1024*1024, nullptr, true}));
    require(map_ctx && bank_ctx && graph_ctx, "scheduler oracle contexts");
    // The hosted Apple paravirtual GPU lacks SIMD-group reduction. Probe
    // the actual routed operation, then test the copy boundary with row
    // gathers on that known environment; never label it MoE equivalence.
    ggml_context_ptr probe_ctx(ggml_init({1024*1024, nullptr, true}));
    require(probe_ctx != nullptr, "scheduler capability probe context");
    auto * probe_w = ggml_new_tensor_3d(probe_ctx.get(), GGML_TYPE_F32, width, width, 2);
    auto * probe_x = ggml_new_tensor_3d(probe_ctx.get(), GGML_TYPE_F32, width, 1, tokens);
    auto * probe_ids = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, selected, tokens);
    const bool routed_gpu = ggml_backend_supports_op(gpu.get(),
        ggml_mul_mat_id(probe_ctx.get(), probe_w, probe_x, probe_ids));
    const std::string desc = ggml_backend_dev_description(device);
    if (require_routed_gpu) {
        require(desc.find("Paravirtual") == std::string::npos && routed_gpu,
                "required non-paravirtual routed GPU unavailable");
    }
    if (!routed_gpu) {
        require(desc.find("Paravirtual") != std::string::npos,
                "physical/unknown GPU lacks routed matmul");
        std::puts("UNAVAILABLE: paravirtual GPU routed matmul; testing copy boundary with gathers only");
    }
    struct wave_state {
        int fd;
        size_t stride;
        size_t tensor_bytes;
        uint32_t experts;
        uint32_t slots;
        bool routed;
        std::array<ggml_tensor *, 2> maps{};
        std::array<ggml_tensor *, 3> banks{};
        std::vector<int32_t> expected_ids;
        size_t copies = 0;
        size_t reads = 0;
    } state{file.fd, stride, tensor_bytes, experts, 2, routed_gpu, {}, {}, {}, 0, 0};

    for (auto & map : state.maps) {
        map = ggml_new_tensor_2d(map_ctx.get(), GGML_TYPE_I32, 1, experts);
    }
    for (auto & bank : state.banks) {
        bank = routed_gpu ? ggml_new_tensor_3d(bank_ctx.get(), GGML_TYPE_F32, width, width, state.slots) :
            ggml_new_tensor_2d(bank_ctx.get(), GGML_TYPE_F32, width, state.slots+1);
    }
    ggml_backend_buffer_ptr maps_buffer(ggml_backend_alloc_ctx_tensors(map_ctx.get(), cpu.get()));
    ggml_backend_buffer_ptr bank_buffer(ggml_backend_alloc_ctx_tensors(bank_ctx.get(), gpu.get()));
    require(maps_buffer && bank_buffer, "scheduler oracle weights allocation");
    ggml_backend_buffer_set_usage(maps_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(bank_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(maps_buffer.get(), 0xff);
    ggml_backend_buffer_clear(bank_buffer.get(), 0); // last row is permanently zero in gather control

    ggml_backend_t backends[] = {gpu.get(), cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, 1024, false, false));
    require(sched != nullptr, "scheduler oracle allocation");
    ggml_backend_sched_set_copy_callback(sched.get(),
        [](ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst,
                ggml_cgraph * split, void * data) -> bool {
            auto & st = *static_cast<wave_state *>(data);
            const auto found = std::find(st.maps.begin(), st.maps.end(), src);
            if (found == st.maps.end()) return false;
            const size_t wave = static_cast<size_t>(found - st.maps.begin());
            require(wave == st.copies, "scheduler wave copy order");
            const ggml_tensor * lookup = nullptr;
            int lookups = 0;
            for (int i = 0; i < ggml_graph_n_nodes(split); ++i) {
                const auto * node = ggml_graph_node(split, i);
                if (node->op == GGML_OP_GET_ROWS &&
                        std::strncmp(ggml_get_name(node), "scheduler_wave_lookup_", sizeof("scheduler_wave_lookup_")-1) == 0) {
                    ++lookups;
                    if (node->src[0] == dst) lookup = node;
                }
            }
            require(lookup && lookups == 1, "wave copies combined in one split");
            auto * ids = lookup->src[1];
            std::vector<int32_t> selected_ids(ggml_nelements(ids));
            ggml_backend_tensor_get_async(backend, ids, selected_ids.data(), 0, ggml_nbytes(ids));
            // Finish all prior bank consumers before changing their contents.
            ggml_backend_synchronize(backend);
            require(selected_ids == st.expected_ids, "scheduler route snapshot changed");
            const auto waves = korgis::ssd::plan_expert_waves(selected_ids, st.experts, st.slots);
            require(waves.size() <= st.maps.size(), "scheduler wave capacity");
            std::vector<int32_t> map(st.experts, st.routed ? -1 : static_cast<int32_t>(st.slots));
            if (wave < waves.size()) {
                const auto & chosen = waves[wave].experts;
                std::vector<uint8_t> staging(st.stride);
                for (size_t slot = 0; slot < chosen.size(); ++slot) {
                    map[chosen[slot]] = static_cast<int32_t>(slot);
                    for (size_t projection = 0; projection < st.banks.size(); ++projection) {
                        auto result = korgis::ssd::read_expert(&st.fd, 1, 0,
                            projection*st.tensor_bytes, st.tensor_bytes, st.stride,
                            chosen[slot], staging.data(), staging.size());
                        require(result.status == korgis::ssd::read_status::ok &&
                                result.bytes == st.stride, "scheduler selected read");
                        const size_t copy_bytes = st.routed ? st.stride : st.banks[projection]->nb[1];
                        ggml_backend_tensor_set_async(backend, st.banks[projection],
                            staging.data(), slot*copy_bytes, copy_bytes);
                        ggml_backend_synchronize(backend);
                        ++st.reads;
                    }
                }
            }
            ggml_backend_tensor_set_async(backend, dst, map.data(), 0, ggml_nbytes(dst));
            ggml_backend_synchronize(backend);
            ++st.copies;
            return true;
        }, &state);

    auto * input = routed_gpu ? ggml_new_tensor_3d(graph_ctx.get(), GGML_TYPE_F32, width, 1, tokens) : nullptr;
    auto * selected_ids = ggml_new_tensor_2d(graph_ctx.get(), GGML_TYPE_I32, selected, tokens);
    if (input) {
        ggml_set_input(input);
        ggml_backend_sched_set_tensor_backend(sched.get(), input, gpu.get());
    }
    ggml_set_input(selected_ids);
    ggml_backend_sched_set_tensor_backend(sched.get(), selected_ids, gpu.get());
    auto * flat_ids = ggml_reshape_1d(graph_ctx.get(), selected_ids, selected*tokens);
    auto * graph = ggml_new_graph(graph_ctx.get());
    std::array<ggml_tensor *, 2> outputs{};
    auto pin = [&](ggml_tensor * node) {
        if (!ggml_backend_supports_op(gpu.get(), node)) {
            throw std::runtime_error(std::string("scheduler oracle unsupported op: ") + ggml_op_name(node->op));
        }
        ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu.get());
        return node;
    };
    for (size_t wave = 0; wave < outputs.size(); ++wave) {
        auto * lookup = pin(ggml_get_rows(graph_ctx.get(), state.maps[wave], flat_ids));
        ggml_format_name(lookup, "scheduler_wave_lookup_%zu", wave);
        ggml_build_forward_expand(graph, lookup);
        if (routed_gpu) {
            auto * ids = ggml_reshape_2d(graph_ctx.get(), lookup, selected, tokens);
            auto * gate = pin(ggml_mul_mat_id(graph_ctx.get(), state.banks[0], input, ids));
            auto * up = pin(ggml_mul_mat_id(graph_ctx.get(), state.banks[1], input, ids));
            auto * mid = pin(ggml_swiglu_split(graph_ctx.get(), gate, up));
            outputs[wave] = pin(ggml_mul_mat_id(graph_ctx.get(), state.banks[2], mid, ids));
        } else {
            auto * ids = ggml_reshape_1d(graph_ctx.get(), lookup, selected*tokens);
            auto * first = pin(ggml_get_rows(graph_ctx.get(), state.banks[0], ids));
            auto * second = pin(ggml_get_rows(graph_ctx.get(), state.banks[1], ids));
            auto * third = pin(ggml_get_rows(graph_ctx.get(), state.banks[2], ids));
            outputs[wave] = pin(ggml_add(graph_ctx.get(), pin(ggml_add(graph_ctx.get(), first, second)), third));
        }
        ggml_build_forward_expand(graph, outputs[wave]);
    }
    auto * result = pin(ggml_add(graph_ctx.get(), outputs[0], outputs[1]));
    ggml_set_output(result);
    ggml_build_forward_expand(graph, result);
    require(ggml_backend_sched_alloc_graph(sched.get(), graph), "scheduler oracle graph allocation");
    std::vector<float> input_data(width*tokens);
    for (int i = 0; i < width*tokens; ++i) input_data[i] = float(i%11 - 5)/32.0f;

    // Reuse the same graph with overflow and then a completely masked
    // second wave. Verify actual copy order and no reads on the empty wave.
    for (const auto & route_ids : std::vector<std::vector<int32_t>>{
            routes, {7, 1, 1, 7, 1, 7}, routes}) {
        state.expected_ids = route_ids;
        state.copies = state.reads = 0;
        if (input) ggml_backend_tensor_set(input, input_data.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(selected_ids, route_ids.data(), 0, ggml_nbytes(selected_ids));
        require(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS,
                "scheduler wave compute");
        std::vector<float> expected;
        if (routed_gpu) {
            expected = compute({}, route_ids);
        } else {
            expected.resize(width*route_ids.size());
            for (size_t route = 0; route < route_ids.size(); ++route) {
                for (int x = 0; x < width; ++x) {
                    const auto pos = static_cast<size_t>(route_ids[route])*width*width+x;
                    expected[route*width+x] = (original[0][pos] + original[1][pos]) + original[2][pos];
                }
            }
        }
        require(ggml_nbytes(result) == expected.size()*sizeof(float), "scheduler output extent");
        std::vector<float> actual(expected.size());
        ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
        auto unique_ids = route_ids;
        std::sort(unique_ids.begin(), unique_ids.end());
        unique_ids.erase(std::unique(unique_ids.begin(), unique_ids.end()), unique_ids.end());
        require(state.copies == 2 && state.reads == 3*unique_ids.size(), "scheduler read/copy count");
        for (size_t i = 0; i < actual.size(); ++i) {
            require(std::isfinite(actual[i]) && std::abs(actual[i]-expected[i]) <= 2e-5f,
                    "scheduler shared bank equivalence");
        }
    }
    std::puts(routed_gpu ? "PASS: synthetic GPU routed scheduler copy order, shared bank reuse and empty wave" :
        "PASS: synthetic GPU gather scheduler copy boundary and shared bank reuse (not routed matmul)");

}

// Same GGML gather used by Qwen's PLE graph, with duplicate/out-of-order
// rows and the same post-gather scale. CPU F32 control, not a full model.
static void ple_equivalence(const char * root) {
    constexpr int width = 32, nrows = 12;
    constexpr size_t stride = width*sizeof(float);
    const std::vector<uint32_t> ids{9, 1, 2, 9, 5, 1};
    std::vector<float> table(width*nrows);
    for (size_t i = 0; i < table.size(); ++i) table[i] = float(int(i%113)-56)/16.0f;
    temporary_file file(root);
    require(pwrite(file.fd, table.data(), table.size()*sizeof(float), 0)
            == static_cast<ssize_t>(table.size()*sizeof(float)), "PLE fixture write");
    std::vector<float> compact(width*ids.size(), 0);
    std::vector<uint32_t> remap;
    size_t ranges = 0, bytes = 0;
    auto read = [&](int fd, void * dst, size_t n, off_t off) -> ssize_t {
        ++ranges;
        bytes += n;
        if (off < 0 || off % stride || n % stride) { errno = EIO; return -1; }
        for (size_t row = static_cast<size_t>(off)/stride; row < (static_cast<size_t>(off)+n)/stride; ++row) {
            if (std::find(ids.begin(), ids.end(), row) == ids.end()) { errno = EIO; return -1; }
        }
        return ::pread(fd, dst, n, off);
    };
    require(korgis::ssd::gather_rows(&file.fd, 1, 0, 0, table.size()*sizeof(float),
        stride, ids, compact.data(), compact.size()*sizeof(float), remap, read), "PLE gather failed");
    require(ranges == 3 && bytes == 4*stride, "PLE read extent mismatch");
    auto compute = [&](const std::vector<float> & source, const std::vector<uint32_t> & row_ids) {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({2*1024*1024, nullptr, false}), &ggml_free);
        require(ctx != nullptr, "PLE context");
        auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, source.size()/width);
        auto * rows = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, row_ids.size());
        std::memcpy(weights->data, source.data(), source.size()*sizeof(float));
        for (size_t i = 0; i < row_ids.size(); ++i) static_cast<int32_t *>(rows->data)[i] = row_ids[i];
        auto * result = ggml_scale(ctx.get(), ggml_get_rows(ctx.get(), weights, rows), 0.75f);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, result);
        require(ggml_graph_compute_with_ctx(ctx.get(), graph, 1) == GGML_STATUS_SUCCESS, "PLE compute");
        const auto * data = static_cast<const float *>(result->data);
        return std::vector<float>(data, data+ggml_nelements(result));
    };
    require(compute(table, ids) == compute(compact, remap), "PLE gather mismatch");
    std::puts("PASS: synthetic F32 PLE gather equivalence with exact selected reads");
}

int main(int argc, char ** argv) {
    try {
        require(argc == 2 || (argc == 3 && std::strcmp(argv[2], "--require-routed-gpu") == 0),
                "usage: korgis-file-only-smoke TMP_DIR [--require-routed-gpu]");
        const bool require_routed_gpu = argc == 3;
        const long page_result = sysconf(_SC_PAGESIZE);
        require(page_result > 0, "page size unavailable");
        const size_t p = static_cast<size_t>(page_result);
        temporary_file tmp(argv[1]);
        require(ftruncate(tmp.fd, static_cast<off_t>(6*p)) == 0, "fixture truncate failed");
        for (size_t i = 0; i < 6; ++i) {
            const unsigned char value = static_cast<unsigned char>('A' + i);
            require(pwrite(tmp.fd, &value, 1, static_cast<off_t>(i*p)) == 1, "fixture write failed");
        }

        retained_fd shard;
        std::unique_ptr<llama_mmap> mapping;
        {
            llama_file source(tmp.path.c_str(), "rb");
            shard.value = fcntl(source.file_id(), F_DUPFD_CLOEXEC, 0);
            require(shard.value >= 0, "descriptor duplication failed");
            mapping = std::make_unique<llama_mmap>(&source, 0, false,
                                                   llama_mmap::ranges{{p+1, 5*p-1}});
        }
        // The model loader file is gone; both the mapping and retained FD survive.
        auto * base = static_cast<unsigned char *>(mapping->addr());
        require(base[p] == 'B' && base[4*p] == 'E', "fixture boundary mismatch");
        require(is_mapped(base+2*p, p) && is_mapped(base+3*p, p), "fixture mapping absent");
        mapping->unmap_fragment(p+1, 5*p-1, true);
        require(!is_mapped(base+2*p, p) && !is_mapped(base+3*p, p), "expert interiors remain mapped");
        require(is_mapped(base+p, p) && is_mapped(base+4*p, p), "shared boundary page lost");
        require(base[p] == 'B' && base[4*p] == 'E', "shared boundary payload changed");

        std::vector<unsigned char> staging(p);
        auto result = korgis::ssd::read_expert(&shard.value, 1, 0, p, 4*p, p, 1,
                                               staging.data(), staging.size());
        require(result.status == korgis::ssd::read_status::ok && result.bytes == p,
                "pread of unmapped expert failed");
        require(staging[0] == 'C' && staging[1] == 0, "expert bytes mismatch");
        mapping.reset();
        result = korgis::ssd::read_expert(&shard.value, 1, 0, p, 4*p, p, 2,
                                          staging.data(), staging.size());
        require(result.status == korgis::ssd::read_status::ok && staging[0] == 'D',
                "pread after mapping destruction failed");

        // Verify the exact ggml zero-sized host-weight buffer assumption used by
        // the candidate loader. Shape metadata survives without payload storage.
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({ggml_tensor_overhead()*2, nullptr, true}), &ggml_free);
        require(ctx != nullptr, "metadata context allocation failed");
        auto * weight = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, 32, 4, 8);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
            ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 0),
            &ggml_backend_buffer_free);
        require(buffer != nullptr, "metadata buffer allocation failed");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        weight->buffer = buffer.get();
        require(ggml_backend_buffer_is_host(buffer.get()), "metadata placement is not host");
        require(ggml_backend_buffer_get_size(buffer.get()) == 0 && weight->data == nullptr,
                "metadata-only tensor has payload");
        require(ggml_nbytes(weight) == 32*4*8*2 && weight->nb[2] == 32*4*2,
                "expert shape or stride changed");

        std::puts("PASS: strict mmap interiors, shared boundary pages, retained pread and metadata-only ggml buffer");
        routed_equivalence(argv[1], require_routed_gpu);
        ple_equivalence(argv[1]);
        if (require_routed_gpu) std::puts("PASS: strict routed GPU synthetic oracle");
        return 0;
    } catch (const std::exception & exc) {
        std::fprintf(stderr, "FAIL: %s\n", exc.what());
        return 1;
    }
}
