// Pinned experimental candidate allocation diagnostic. No inference path.
#include "llama.h"
#include "llama-cpp.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-memory.h"
#include "common.h"
#ifdef KORGIS_QWEN_ALLOCATION_REPLAY
#include "qwen4_allocation_replay.h"
#include "ggml-cpu.h"
#endif

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

static uint64_t add(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        throw std::runtime_error("allocation estimate overflow");
    }
    return a + b;
}

static int measure(const char * path, uint32_t n_ctx, uint32_t cache_mib, bool file_only) {
    // Match the native CPU expert override; use the upstream no_alloc/NONE
    // contract rather than a real model load or a modified serving estimator.
    const llama_model_tensor_buft_override overrides[] = {
        llm_ffn_exps_cpu_override(), {nullptr, nullptr},
    };
    auto m = llama_model_default_params();
    m.no_alloc = true;
    m.load_mode = LLAMA_LOAD_MODE_NONE;
    m.lazy_mode = LLAMA_LAZY_MODE_ON;
    m.n_gpu_layers = -1;
    m.use_extra_bufts = false;
    m.check_tensors = false;
    m.load_mtp = false;
    m.tensor_buft_overrides = overrides;
    llama_model_ptr model(llama_model_load_from_file(path, m));
    if (!model || !model->no_alloc() || model->arch != LLM_ARCH_QWEN4EXP ||
            llama_model_n_devices(model.get()) != 1) {
        throw std::runtime_error("unsupported diagnostic model/device");
    }
    size_t metal_free = 0, metal_total = 0;
    ggml_backend_dev_memory(llama_model_get_device(model.get(), 0), &metal_free, &metal_total);
    auto c = llama_context_default_params();
    c.n_ctx = n_ctx;
    c.n_batch = 32;
    c.n_ubatch = 8;
    c.n_seq_max = 1;
    c.n_rs_seq = 0;
    c.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    c.type_k = GGML_TYPE_F16;
    c.type_v = GGML_TYPE_F16;
    c.moe_cache_size = size_t(cache_mib)*1024*1024;
    c.moe_cache_cpu_share = 0.0f;
    llama_context_ptr ctx(llama_init_from_model(model.get(), c));
    if (!ctx || !ctx->get_memory()) throw std::runtime_error("diagnostic context failed");

    const auto combined = ctx->memory_breakdown();
    const auto kv = ctx->get_memory()->memory_breakdown();
    uint64_t model_bytes = 0, context_bytes = 0, compute_bytes = 0;
    uint64_t kv_bytes = 0, moe_bytes = 0;
#ifdef KORGIS_QWEN_ALLOCATION_REPLAY
    std::vector<korgis::replay::row> rows;
#endif
    for (const auto & [buft, row] : combined) {
        model_bytes = add(model_bytes, row.model);
        context_bytes = add(context_bytes, row.context);
        compute_bytes = add(compute_bytes, row.compute);
        const auto it = kv.find(buft);
        const uint64_t kb = it == kv.end() ? 0 : it->second;
        if (kb > row.context) throw std::runtime_error("overlapping context accounting");
        kv_bytes = add(kv_bytes, kb);
        // Upstream context.memory_breakdown sums only memory and moe_cache.
        moe_bytes = add(moe_bytes, row.context-kb);
#ifdef KORGIS_QWEN_ALLOCATION_REPLAY
        if (row.model) rows.push_back({"model", buft, row.model});
        if (kb) rows.push_back({"kv_recurrent", buft, kb});
        if (row.context-kb) rows.push_back({"cache_staging", buft, row.context-kb});
        if (row.compute) rows.push_back({"compute", buft, row.compute});
#endif
    }
    for (const auto & [buft, bytes] : kv) {
        if (bytes && combined.count(buft) == 0) throw std::runtime_error("missing context buffer");
    }
    if (!model_bytes || !kv_bytes || !compute_bytes || !moe_bytes ||
            add(kv_bytes, moe_bytes) != context_bytes) {
        throw std::runtime_error("incomplete allocation estimate");
    }
#ifdef KORGIS_QWEN_ALLOCATION_REPLAY
    return korgis::replay::run(rows);
#else
    std::cout << "{\"schema\":\"korgis-qwen4-candidate-fit-v1\","
              << "\"no_alloc\":true,\"inference_exercised\":false,"
              << "\"context_tokens\":" << ctx->n_ctx()
              << ",\"ubatch_tokens\":" << ctx->n_ubatch()
              << ",\"cache_requested_bytes\":" << c.moe_cache_size
              << ",\"model_buffer_estimate_bytes\":" << model_bytes
              << ",\"kv_recurrent_estimate_bytes\":" << kv_bytes
              << ",\"moe_cache_and_staging_estimate_bytes\":" << moe_bytes
              << ",\"compute_buffer_estimate_bytes\":" << compute_bytes
              << ",\"file_only_geometry\":" << (file_only ? "true" : "false")
              << ",\"device_available_bytes\":" << metal_free
              << ",\"device_recommended_bytes\":" << metal_total
              << "}\n";
    return 0;
#endif
}

#ifndef KORGIS_QWEN_ALLOCATION_REPLAY
int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--diagnostic-contract") == 0) {
        std::cout << "korgis-qwen4-candidate-fit-v1 no_alloc load_mode_none no_inference\n";
        return 0;
    }
    // Only the fixed diagnostic geometry is accepted. No remote model names,
    // generalized argument parser, fitting, server startup or inference.
    if ((argc != 4 && (argc != 5 || std::strcmp(argv[4], "--file-only"))) || argv[1][0] != '/' ||
            (std::strcmp(argv[2], "1024") && std::strcmp(argv[2], "4096") && std::strcmp(argv[2], "8192")) ||
            (std::strcmp(argv[3], "1024") && std::strcmp(argv[3], "2048"))) {
        return 2;
    }
    // Reject graph variants whose no_alloc geometry has not been qualified.
    for (const char * name : {"KORGIS_QWEN_FILE_ONLY", "KORGIS_QWEN_PLE_PREAD", "KORGIS_QWEN_PLE_FILE_ONLY",
            "KORGIS_QWEN_COMPACT_PREFILL", "KORGIS_QWEN_WAVE_LOOKAHEAD",
            "KORGIS_QWEN_ADAPTIVE_PREFILL", "KORGIS_QWEN_IO_PIPELINE", "KORGIS_QWEN_IO_WORKERS"}) {
        if (std::getenv(name)) return 2;
    }
    const bool file_only = argc == 5;
    if (file_only && (setenv("KORGIS_QWEN_FILE_ONLY", "1", 1) ||
            setenv("KORGIS_QWEN_PLE_PREAD", "1", 1) ||
            setenv("KORGIS_QWEN_PLE_FILE_ONLY", "1", 1))) return 2;
    llama_backend_init();
    int rc = 2;
    try {
        rc = measure(argv[1], static_cast<uint32_t>(std::stoul(argv[2])),
                     static_cast<uint32_t>(std::stoul(argv[3])), file_only);
    } catch (const std::exception &) {
        std::cerr << "candidate metadata allocation diagnostic failed\n";
    }
    llama_backend_free();
    return rc;
}

#else
int main(int argc, char ** argv) {
    if (argc != 2 || (argv[1][0] != '/' && std::strcmp(argv[1], "--fixture"))) return 2;
    for (const char * name : {"KORGIS_QWEN_FILE_ONLY", "KORGIS_QWEN_PLE_PREAD", "KORGIS_QWEN_PLE_FILE_ONLY",
            "KORGIS_QWEN_COMPACT_PREFILL", "KORGIS_QWEN_WAVE_LOOKAHEAD",
            "KORGIS_QWEN_ADAPTIVE_PREFILL", "KORGIS_QWEN_IO_PIPELINE", "KORGIS_QWEN_IO_WORKERS"}) {
        if (std::getenv(name)) return 2;
    }
    // The CPU-only protocol fixture must not enumerate or initialize Metal.
    // The real model-shaped rehearsal still uses ordinary llama backend init.
    if (!std::strcmp(argv[1], "--fixture")) {
        try {
            auto buft = ggml_backend_cpu_buffer_type();
            return korgis::replay::run({{"model",buft,8*korgis::replay::mib},
                {"kv_recurrent",buft,4*korgis::replay::mib},
                {"cache_staging",buft,8*korgis::replay::mib},
                {"compute",buft,4*korgis::replay::mib}}, true);
        } catch (const std::exception &) {
            std::cerr << "CPU fixture allocation rehearsal failed\n";
            return 2;
        }
    }
    llama_backend_init();
    int rc = 2;
    try {
        if (setenv("KORGIS_QWEN_FILE_ONLY", "1", 1) ||
            setenv("KORGIS_QWEN_PLE_PREAD", "1", 1) ||
            setenv("KORGIS_QWEN_PLE_FILE_ONLY", "1", 1)) throw std::runtime_error("env setup");
        rc = measure(argv[1], 1024, 1024, true);
    } catch (const std::exception &) {
        std::cerr << "candidate allocation rehearsal failed\n";
    }
    llama_backend_free();
    return rc;
}
#endif
