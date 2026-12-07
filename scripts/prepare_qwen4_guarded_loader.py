"""Instrument only a disposable pinned Qwen4 candidate build, not the serving build."""
from pathlib import Path
import shutil
import subprocess
import sys

PIN = "1579b02545274244eb159d204218d8dfab37baf0"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"unexpected guarded-loader anchor: {old[:80]}")
    return text.replace(old, new)


def apply(root: Path, *, http: bool = False) -> None:
    if subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("unexpected upstream")
    src = Path(__file__).parent / "native"
    backend = root / "ggml/src/ggml-backend.cpp"
    model = root / "src/llama-model.cpp"
    text = backend.read_text()
    text = '#include "korgis-guarded-loader.h"\n' + text
    text = replace_once(text, "    return buft->iface.alloc_buffer(buft, size);", """    const auto id = korgis::load_guard::before("buffer", size);
    // The platform memory is unified; this is a second backend-local guard,
    // never additional host capacity.
    if (id) {
        auto dev = ggml_backend_buft_get_device(buft);
        if (dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                    ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(dev, &available, &total);
            korgis::load_guard::require(total && available <= total && available >= size + 128*korgis::load_guard::mib,
                                        "device headroom unavailable");
        }
    }
    auto result = buft->iface.alloc_buffer(buft, size);
    if (id && result) {
        try {
            korgis::load_guard::after(id, size, ggml_backend_buffer_get_size(result));
        } catch (...) {
            ggml_backend_buffer_free(result);
            throw;
        }
    }
    return result;""")
    text = replace_once(text, "    if (buft->iface.alloc_buffer_n) {\n        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);", """    if (buft->iface.alloc_buffer_n) {
        // A custom allocator could bypass the instrumented single-buffer path.
        if (korgis::load_guard::active) {
            throw std::runtime_error("unqualified custom buffer allocator");
        }
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);""")
    text = replace_once(text, "    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);", """    const auto id = korgis::load_guard::before("mapping", size);
    if (id && (ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
        size_t available = 0, total = 0;
        ggml_backend_dev_memory(device, &available, &total);
        korgis::load_guard::require(total && available <= total && available >= size + 128*korgis::load_guard::mib,
                                    "mapped device headroom unavailable");
    }
    auto result = device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
    if (id && result) {
        try {
            korgis::load_guard::after(id, size, ggml_backend_buffer_get_size(result));
        } catch (...) {
            ggml_backend_buffer_free(result);
            throw;
        }
    }
    return result;""")
    # Avoid speculative whole-file prefetch before the first grant. Actual mmap
    # registration and graph construction remain the real candidate paths.
    text_model = '#include "../ggml/src/korgis-guarded-loader.h"\n' + model.read_text()
    text_model = replace_once(text_model, "ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);",
        "ml.init_mappings(!korgis::load_guard::active, use_mlock ? &pimpl->mlock_mmaps : nullptr);")
    backend.write_text(text)
    model.write_text(text_model)
    shutil.copyfile(src / "qwen4_guarded_loader.h", root / "ggml/src/korgis-guarded-loader.h")
    if http:
        instrument_http(root)
    else:
        shutil.copyfile(src / "qwen4_guarded_loader.cpp", root / "src/korgis-qwen4-guarded-loader.cpp")
    subprocess.run(["git", "-C", str(root), "diff", "--check"], check=True)


def instrument_http(root: Path) -> None:
    server = root / "tools/server/server.cpp"
    text = ('#include "../../ggml/src/korgis-guarded-loader.h"\n'
            '#include "../../src/llama-context.h"\n'
            '#include "../../src/llama-model.h"\n' + server.read_text())
    text = replace_once(text, "    if (!ctx_server.load_model(params)) {", """    const bool guarded = std::getenv("KORGIS_QWEN_GUARDED_HTTP") != nullptr;
    if (guarded) {
        korgis::load_guard::require(params.n_parallel == 1 &&
            params.moe_cache_size == 1024*korgis::load_guard::mib && params.moe_cache_cpu_share == 0.0f,
            "unexpected guarded HTTP profile");
        korgis::load_guard::start();
    }
    if (!ctx_server.load_model(params)) {""")
    text = replace_once(text, "    routes.update_meta(ctx_server);\n    ctx_http.is_ready.store(true);", """    if (guarded) {
        const auto * ctx = ctx_server.get_llama_context();
        const auto * model = ctx ? llama_get_model(ctx) : nullptr;
        korgis::load_guard::require(model && model->arch == LLM_ARCH_QWEN4EXP &&
            model->has_file_only_experts() && llama_model_n_devices(model) == 1 &&
            llama_n_ctx(ctx) == 4096 && llama_n_batch(ctx) == 32 && llama_n_ubatch(ctx) == 8 &&
            llama_n_seq_max(ctx) == 1,
            "unexpected guarded HTTP geometry");
        uint64_t weights = 0, context = 0, compute = 0;
        for (const auto & [_, row] : ctx->memory_breakdown()) {
            weights += row.model;
            context += row.context;
            compute += row.compute;
        }
        korgis::load_guard::checkpoint("model_loaded", weights, 0, 0);
        korgis::load_guard::checkpoint("context_ready", weights, context, compute);
    }
    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);""")
    server.write_text(text)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--http"):
        raise SystemExit(2)
    apply(Path(sys.argv[1]), http=len(sys.argv) == 3)
