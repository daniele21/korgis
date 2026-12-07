// Actual file-only loader and context initialization, no decode or server.
#include "../ggml/src/korgis-guarded-loader.h"
#include "llama.h"
#include "llama-cpp.h"
#include "llama-model.h"
#include "llama-context.h"
#include "llama-memory.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"
#include "common.h"
#include <cstring>

namespace guard = korgis::load_guard;

static void fixture() {
    guard::start();
    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), 8*guard::mib));
    guard::require(buf != nullptr, "fixture allocation failed");
    ggml_backend_buffer_clear(buf.get(), 0x5a);
    guard::checkpoint("fixture_ready",8*guard::mib,0,0);
    buf.reset();
    guard::checkpoint("released",0,0,0);
}

static void load(const char * path) {
    const llama_model_tensor_buft_override overrides[] = {
        llm_ffn_exps_cpu_override(), {nullptr, nullptr},
    };
    auto m = llama_model_default_params();
    m.no_alloc = false;
    m.load_mode = LLAMA_LOAD_MODE_MMAP;
    m.lazy_mode = LLAMA_LAZY_MODE_ON;
    m.n_gpu_layers = -1;
    m.use_extra_bufts = false;
    m.check_tensors = false;
    m.load_mtp = false;
    m.tensor_buft_overrides = overrides;
    guard::start();
    llama_model_ptr model(llama_model_load_from_file(path, m));
    guard::require(model && !model->no_alloc() && model->arch == LLM_ARCH_QWEN4EXP &&
                   model->has_file_only_experts() && llama_model_n_devices(model.get()) == 1,
                   "unexpected actual model placement");
    const auto dev = llama_model_get_device(model.get(), 0);
    guard::require(dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                   ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                   std::string(ggml_backend_dev_description(dev)).find("Paravirtual") == std::string::npos,
                   "physical Metal required");
    uint64_t model_bytes = 0;
    for (const auto & [_, bytes] : model->memory_breakdown()) model_bytes += bytes;
    guard::checkpoint("model_loaded", model_bytes, 0, 0);
    auto c = llama_context_default_params();
    c.n_ctx = 1024;
    c.n_batch = 32;
    c.n_ubatch = 8;
    c.n_seq_max = 1;
    c.n_rs_seq = 0;
    c.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    c.type_k = GGML_TYPE_F16;
    c.type_v = GGML_TYPE_F16;
    c.moe_cache_size = 1024*guard::mib;
    c.moe_cache_cpu_share = 0.0f;
    llama_context_ptr ctx(llama_init_from_model(model.get(), c));
    guard::require(ctx && ctx->get_memory() && ctx->n_ctx() == 1024 && ctx->n_ubatch() == 8,
                   "unexpected actual context geometry");
    uint64_t model_actual = 0, context = 0, compute = 0;
    for (const auto & [_, row] : ctx->memory_breakdown()) {
        model_actual += row.model;
        context += row.context;
        compute += row.compute;
    }
    guard::require(model_actual && context && compute, "incomplete actual context");
    guard::checkpoint("context_ready", model_actual, context, compute);
    ctx.reset();
    model.reset();
    guard::checkpoint("released",0,0,0);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    try {
        if (!std::strcmp(argv[1],"--cap-fixture")) {
            // Exercise the real protocol limits without allocating GiB buffers.
            guard::start();
            guard::before("mapping",1671168000);
            guard::before("mapping",guard::single_cap);
            guard::before("mapping",guard::single_cap);
            return 2;
        }
        if (!std::strcmp(argv[1],"--fixture")) {
            fixture();
            return 0;
        }
        if (argv[1][0] != '/') return 2;
        for (const char * name : {"KORGIS_QWEN_FILE_ONLY", "KORGIS_QWEN_PLE_PREAD", "KORGIS_QWEN_PLE_FILE_ONLY",
                "KORGIS_QWEN_COMPACT_PREFILL", "KORGIS_QWEN_WAVE_LOOKAHEAD", "KORGIS_QWEN_ADAPTIVE_PREFILL",
                "KORGIS_QWEN_IO_PIPELINE", "KORGIS_QWEN_IO_WORKERS"}) {
            if (std::getenv(name)) return 2;
        }
        if (setenv("KORGIS_QWEN_FILE_ONLY","1",1) || setenv("KORGIS_QWEN_PLE_PREAD","1",1) ||
            setenv("KORGIS_QWEN_PLE_FILE_ONLY","1",1)) return 2;
        llama_backend_init();
        load(argv[1]);
        guard::active = false;
        llama_backend_free();
        return 0;
    } catch (const std::exception &) {
        std::cerr << "guarded native loader stopped\n";
        return 2;
    }
}
