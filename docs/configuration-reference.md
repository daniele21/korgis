# Configuration reference

Status: active
Document type: operational-reference
Owner: runtime configuration
Canonical scope: operations.configuration
Read when: choosing server/runtime settings, diagnosing unexpected effective configuration, or preparing reproducible runs
Last reviewed: 2026-08-30

Local LLM Server resolves runtime configuration from multiple sources. This reference documents the supported precedence and the settings that materially affect serving behavior and execution identity.

## Resolution precedence

Configuration is resolved in this order, from highest to lowest priority:

1. explicit Python kwargs / CLI flags;
2. environment variables;
3. selected model registry `params`;
4. registry `defaults`;
5. hardcoded fallbacks.

A model registry entry may additionally own model-specific identity and capability metadata such as `model_id`, backend, quantization, artifact revision/hash, modalities and features.

The public `/v1/runtime/identity` endpoint exposes only a safe allowlisted effective configuration. It is not a dump of every private source used to build the runtime.

## Core server and inference settings

| Effective key | CLI | Environment | Fallback | Meaning |
| --- | --- | --- | --- | --- |
| `host` | `--host` | `LOCAL_LLM_HOST` | `127.0.0.1` | public bind address |
| `port` | `--port` | `LOCAL_LLM_PORT` | `1235` | public HTTP port |
| `backend` | `--backend` | `LOCAL_LLM_BACKEND` | `llama_cpp` | runtime adapter |
| `ctx_size` | `--ctx-size` | `LOCAL_LLM_CTX_SIZE` | `4096` | context limit used by compatible backends |
| `n_gpu_layers` | `--n-gpu-layers` | `LOCAL_LLM_N_GPU_LAYERS` | `0` | GGUF GPU/offload layer setting where supported |
| `n_threads` | `--n-threads` | `LOCAL_LLM_N_THREADS` | `8` | CPU thread setting where supported |
| `n_batch` | — | `LOCAL_LLM_N_BATCH` | `512` | batch size where supported |
| `n_ubatch` | — | `LOCAL_LLM_N_UBATCH` | `512` | micro-batch size where supported |
| `timeout` | — | `LOCAL_LLM_TIMEOUT` | `1200` | backend/request timeout configuration |
| `startup_timeout` | `--startup-timeout` | `LOCAL_LLM_STARTUP_TIMEOUT` | `60` | managed backend startup timeout |
| `max_concurrent_requests` | `--max-concurrent-requests` | `LOCAL_LLM_MAX_CONCURRENT_REQUESTS` | `1` | per-runtime concurrency limit |
| `max_kv_size` | `--max-kv-size` | `LOCAL_LLM_MAX_KV_SIZE` | `null` | MLX KV-cache bound when supported |
| `chat_format` | `--chat-format` | `LOCAL_LLM_CHAT_FORMAT` | `null` | explicit backend chat template/format override |
| `force_json` | `--force-json/--no-force-json` | `LOCAL_LLM_FORCE_JSON` | `false` | default structured JSON forcing policy |
| `enable_thinking` | `--enable-thinking/--no-enable-thinking` | `LOCAL_LLM_ENABLE_THINKING` | `false` | reasoning/thinking enablement when model supports it |
| `show_thinking` | `--show-thinking/--no-show-thinking` | `LOCAL_LLM_SHOW_THINKING` | `false` | whether reasoning content may be surfaced when supported |
| `verbose` | `--verbose` | `LOCAL_LLM_VERBOSE` | `false` | debug logging |

Boolean environment variables accept common truthy values such as `1`, `true`, `yes` and `on` case-insensitively.

## Host memory safety (macOS)

On macOS, Korgis enables a live host-memory admission guard by default, even if
no configured resource budget is supplied. Each new managed runtime load checks
the observed available system memory before starting the backend, and checks
headroom again before committing residency. It reserves an operational OS
margin of 18.75% of total RAM, bounded to 2–6 GiB (6 GiB on a 32 GiB Mac),
and allows 1.5x the estimated load size when evaluating new allocations.
Concurrent pending model reservations are included to prevent overlapping
loads within one Korgis process from independently passing the same check.
Unmeasurable available memory or entirely unknown resident load estimates
cause rejection rather than silently bypassing host admission.

Set `LOCAL_LLM_HOST_MEMORY_GUARD=0` to explicitly disable this guard, or
`LOCAL_LLM_HOST_MEMORY_GUARD=1` to force it on. Explicit configured limits
(`LOCAL_LLM_MEMORY_LIMIT_GIB` / `LOCAL_LLM_MEMORY_HEADROOM_GIB`) remain
separate and are enforced alongside host admission. On other platforms the
host guard is off by default; setting it on currently uses the macOS observer
and will reject when unavailable, rather than fabricating memory measurements.

This is a conservative best-effort **admission guard**, not a hard OS memory
quota or validated native peak predictor. `vm_stat` provides an approximation
of reclaimable host memory; concurrent non-Korgis allocations, memory-mapped
pages, unified-memory backend peaks, and unknown context/cache sizes mean a
safe outcome cannot be guaranteed by the heuristic. Representative Apple
Silicon evidence remains required. Automatic memory-pressure eviction is
still disabled.

## Request admission and global execution governor

Request admission is explicitly opt-in and is configured independently from per-model `build_config`. Leaving all values unset preserves the existing no-queue/no-global-cap behavior.

| Environment | Fallback | Meaning |
| --- | --- | --- |
| `LOCAL_LLM_REQUEST_QUEUE_CAPACITY` | `null` | bounded FIFO wait capacity for each resident runtime before execution admission |
| `LOCAL_LLM_QUEUE_TIMEOUT_MS` | `null` | deadline for the complete pre-execution wait; requires a per-runtime queue and/or global governor |
| `LOCAL_LLM_GLOBAL_MAX_RUNNING` | `null` | aggregate number of executions that may hold a global compute slot across resident runtimes |
| `LOCAL_LLM_GLOBAL_QUEUE_CAPACITY` | `null` | bounded aggregate wait capacity for the global execution governor |

`LOCAL_LLM_GLOBAL_MAX_RUNNING` and `LOCAL_LLM_GLOBAL_QUEUE_CAPACITY` must be configured together. The global governor uses runtime round-robin fairness and also respects each runtime's `max_concurrent_requests` as an eligibility bound so global slots are not consumed by work that would immediately block on that runtime's semaphore. The runtime semaphore remains the final per-runtime safeguard, and backend-native batching remains backend-owned.

The optional request header `x-local-llm-queue-timeout-ms` overrides `LOCAL_LLM_QUEUE_TIMEOUT_MS` for that HTTP request. The timeout covers the combined pre-execution wait rather than restarting between the per-runtime queue and global governor; it is not an end-to-end inference timeout.

Transient request memory is reserved only after execution admission, so queued requests do not claim transient RAM. When the global governor is configured, first-class chat/vision HTTP execution, resident transcription and evaluation samples share the same aggregate execution owner. Global admission does not create a second memory budget or enable automatic pressure eviction.

## Default generation settings

These defaults may be supplied through registry parameters or environment variables and are part of the resolved serving configuration when relevant:

| Key | Environment | Fallback |
| --- | --- | --- |
| `default_temperature` | `LOCAL_LLM_DEFAULT_TEMPERATURE` | `0.0` |
| `default_top_p` | `LOCAL_LLM_DEFAULT_TOP_P` | `0.8` |
| `default_top_k` | `LOCAL_LLM_DEFAULT_TOP_K` | `20` |
| `default_min_p` | `LOCAL_LLM_DEFAULT_MIN_P` | `0.0` |
| `default_repeat_penalty` | `LOCAL_LLM_DEFAULT_REPEAT_PENALTY` | `1.0` |

Request-level OpenAI-compatible generation values can still override applicable defaults for an individual inference request.

## Managed backend settings

| Key | CLI | Environment | Fallback |
| --- | --- | --- | --- |
| `llama_server_port` | `--llama-server-port` | `LOCAL_LLM_SERVER_PORT` | `8091` |
| `llama_server_bin` | `--llama-server-bin` | `LOCAL_LLM_SERVER_BIN` | `null` |
| `mlx_vlm_server_port` | `--mlx-vlm-server-port` | `LOCAL_LLM_MLX_VLM_SERVER_PORT` | `8092` |
| `sd_server_port` | `--sd-server-port` | `LOCAL_LLM_SD_SERVER_PORT` | `8093` |
| `sd_server_bin` | `--sd-server-bin` | `LOCAL_LLM_SD_SERVER_BIN` | `null` |
| `sd_server_poll_interval_seconds` | `--sd-server-poll-interval-seconds` | `LOCAL_LLM_SD_SERVER_POLL_INTERVAL_SECONDS` | `0.25` |
| `image_device` | `--image-device` | `LOCAL_LLM_IMAGE_DEVICE` | `auto` |
| `image_dtype` | `--image-dtype` | `LOCAL_LLM_IMAGE_DTYPE` | `bfloat16` |
| `image_width` | `--image-width` | `LOCAL_LLM_IMAGE_WIDTH` | `1024` |
| `image_height` | `--image-height` | `LOCAL_LLM_IMAGE_HEIGHT` | `1024` |
| `image_num_inference_steps` | `--image-num-inference-steps` | `LOCAL_LLM_IMAGE_NUM_INFERENCE_STEPS` | `40` |
| `image_quantization_bits` | `--image-quantization-bits` | `LOCAL_LLM_IMAGE_QUANTIZATION_BITS` | `null` |
| `image_max_inference_steps` | `--image-max-inference-steps` | `LOCAL_LLM_IMAGE_MAX_INFERENCE_STEPS` | `100` |
| `image_max_pixels` | `--image-max-pixels` | `LOCAL_LLM_IMAGE_MAX_PIXELS` | `4194304` |
| `image_guidance_scale` | `--image-guidance-scale` | `LOCAL_LLM_IMAGE_GUIDANCE_SCALE` | `null` |
| `image_output_format` | `--image-output-format` | `LOCAL_LLM_IMAGE_OUTPUT_FORMAT` | `png` |
| `image_sampling_method` | `--image-sampling-method` | `LOCAL_LLM_IMAGE_SAMPLING_METHOD` | `euler` |
| `image_scheduler` | `--image-scheduler` | `LOCAL_LLM_IMAGE_SCHEDULER` | `null` |
| `image_diffusion_flash_attention` | `--image-diffusion-flash-attention/--no-image-diffusion-flash-attention` | `LOCAL_LLM_IMAGE_DIFFUSION_FLASH_ATTENTION` | `true` |
| `image_offload_to_cpu` | `--image-offload-to-cpu/--no-image-offload-to-cpu` | `LOCAL_LLM_IMAGE_OFFLOAD_TO_CPU` | `true` |
| `mmproj_path` | `--mmproj-path` | — | `null` |

Paths and executable locations are private deployment details and are intentionally excluded from the public execution-identity response.

## Experimental MoE SSD expert streaming (llama-server only)

The preview requires a separately installed **experimental llama.cpp build** that
advertises `--moe-stream-cache` in its `--help` output. Stable/modern
`llama-server` version attribution alone is **not** sufficient evidence.
Korgis never downloads or substitutes such a binary; the explicitly selected
`llama_server_bin` remains authoritative. The preview is off by default.

| Key | Environment | Default | Meaning |
| --- | --- | --- | --- |
| `llama_server_moe_stream_cache_gib` | `LOCAL_LLM_SERVER_MOE_STREAM_CACHE_GIB` | `null` | Opt in with a positive whole-GiB expert-cache budget; maps to `--moe-stream-cache <N>G` (which implies `--moe-stream` in the experimental implementation). |
| `llama_server_moe_stream_io_threads` | `LOCAL_LLM_SERVER_MOE_STREAM_IO_THREADS` | `null` | Optional positive worker count for `--moe-stream-io-threads`; requires a cache budget. |

The launcher verifies the **selected** binary's exact advertised options before
starting a model. Unsupported binaries, legacy compatibility profiles, explicit
`mmap`/`mlock`/`dio` load modes and I/O threads without a cache budget fail
closed. The experimental backend itself disables memory mapping while expert
streaming is enabled. Korgis does not silently rewrite the configured load mode.

**Memory accounting is intentionally conservative:** the full GGUF artifact
size **plus** configured expert-cache GiB and existing overhead/context/safety
budgets remain reserved. This can reject models that exceed RAM, despite the
upstream feature's technical intent. No reduced resident-set estimate, SSD page
cache avoidance, output equivalence, token/s, or Apple Silicon memory-safety
claim is approved without calibrated 32-GiB Mac evidence. A configuration
override `resource_estimate_bytes` remains an operator assertion, not measured
proof, and must not be reduced merely to bypass admission.

For a pinned single-runtime pilot, the existing read-only Mac preflight
also accepts `--expected-binary-sha256`, `--expected-model-sha256` and the four
`--pilot-*` budget options: cache GiB, backend overhead bytes, context-cache
bytes and safety-margin bytes. All four positive integers and both exact
lowercase SHA-256 digests are required together for a budgeted pilot. The
binary digest is checked before invoking its CLI. The model digest and disk
size are observed without model loading. The configured resident envelope
includes the **entire artifact plus cache and overheads**, and a standalone
single-runtime snapshot calls the existing `ResourceManager.preview_reservation`
with the same conservative host gate and configured environment memory budget.
It does not read a running server's ledger, prove actual model fit, or
authorize a load; `load_authorized=false` even on a non-rejected snapshot.
The supplied component budgets are assertions, not measurements. This pilot
is scoped to a single-file text MoE GGUF, not split artifacts or multimodal
runtimes. No native engine or guard behavior changes.

For metadata-only OLMoE cache planning, run:
```bash
python -m local_llm_server.moe_gguf_inventory --model-path /path/to/olmoe.gguf \
  --cache-gib 1 --cache-gib 2
```
The diagnostic supports single-file little-endian GGUF v3 OLMoE with the
initial Q4_K_M tensor types. It reports routed expert and other serialized
tensor bytes, per-layer expert sizes, and the pinned fork's predicted
slot count (at least the active experts). It flags cache-floor overruns
and streaming-disabled/full-cache cases. Unknown formats fail closed.
It does not read tensor payloads, verify the artifact digest, estimate KV
or compute buffers, or establish actual RAM, cache use or safe admission.
No result feeds the ResourceManager; the existing full-weights accounting
remains unchanged. Verify the artifact separately with the pinned preflight.

Representative acceptance requires matched GGUF/model identity, standard
mmap vs experimental MoE streaming comparisons, TTFT/prefill/decode, page
fault/swap, real RSS/host headroom, cache behavior, error recovery,
multi-runtime lease/shutdown and output comparison. A safe refusal is valid
evidence. The upstream experimental proposal is
[llama.cpp PR #25294](https://github.com/ggml-org/llama.cpp/pull/25294);
it is not an endorsed stable backend contract.

## Stable llama.cpp v1.0.0 opt-in runtime features

Korgis accepts an **externally installed** `llama-server` attributable to the
upstream `v1.0.0` tag (commit `2d8a32502909...`). Build numbers may differ in
shallow-history rebuilds; the attributed commit and CLI options are authoritative.
Choose it with
`LOCAL_LLM_SERVER_BIN`; Korgis does not silently replace the installed binary.
A larger build number alone is not evidence of the v1 tag, and the legacy
v0.3-compatible runtime remains supported.

The optional features below are **disabled by default**. They require an
attributed v1.0.0 binary advertising the relevant CLI options, otherwise the
configuration fails before process start.

| Key | Environment | Default | Meaning |
| --- | --- | --- | --- |
| `llama_server_cache_type_k` / `llama_server_cache_type_v` = `f8_e4m3` | `LOCAL_LLM_SERVER_CACHE_TYPE_K` / `LOCAL_LLM_SERVER_CACHE_TYPE_V` | `null` | Opt-in FP8 KV cache; hardware/model correctness must be measured |
| `llama_server_moe_cache_mib` | `LOCAL_LLM_SERVER_MOE_CACHE_MIB` | `null` | Positive integer MiB size of v1 MoE host-expert GPU cache |
| `llama_server_moe_cache_cpu_share` | `LOCAL_LLM_SERVER_MOE_CACHE_CPU_SHARE` | `null` | Finite share 0–1 of cache misses computed on CPU; needs a cache budget |

The v1 MoE cache is **not** experimental SSD expert streaming. The two
caching modes are deliberately mutually exclusive here. The conservative
resident-memory estimate adds this configured cache budget to the full model
weights and other overhead; it does not assume free physical RAM from CPU
residency on Apple Silicon. Neither better throughput nor safe macOS swap
reclamation is claimed without representative evidence.

`llama-cpp-python` is a separately packaged Python binding. Selecting the
external v1 `llama-server` does not update that native dependency.

### Optional exact-tag Apple Silicon Metal installation

From a Mac with Apple Silicon, Xcode Command Line Tools, git and CMake installed:

```bash
bash scripts/install_llama_cpp_v1_macos.sh
```

The script builds **exact** upstream v1.0.0 source commit
`2d8a32502909ca065c41c4cf5f2fb1c427c047fc` with Metal, checks the
resulting server version/commit, FP8 and MoE CLI support, and stages the
runtime binary/resources in a versioned
directory below `~/.local-llm/engines/llama-cpp/`. Internal libraries are
linked statically; the installer checks the **relocated** executable with
the original build/bin directory absent, so no temporary macOS `@rpath`
remains a hidden dependency. Its build explicitly
skips upstream Web UI asset downloads, since Korgis serves its own UI. A path-free
`build-identity.json` records the source revision and binary SHA-256.
It never overwrites an existing directory, changes PATH or active runtime,
downloads GGUF files or automatically enables v1 options.

To activate it, copy the script's printed `export LOCAL_LLM_SERVER_BIN=...`
command to the **same shell/environment running Korgis**, and select
`LOCAL_LLM_BACKEND=llama_server`. For rollback, stop/unload the v1 model,
disable v1-only FP8/MoE flags and restore the previous verified binary path
(or unset the variable if it was originally discovered). Do not delete
the earlier binary until tests with a real GGUF pass.

The separately packaged **in-process** `llama-cpp-python` binding is
locked to `0.3.36` (bounded to the 0.3.x line), versus the previous
`0.3.28`. Its vendored llama.cpp source is commit `0c1e57098` from
2026-10-01; it is **not llama.cpp v1.0.0**. Do not link its native
libraries to the external v1 server. To produce a Metal-enabled
Python binding on macOS, an explicit native rebuild may be required,
for example with `CMAKE_ARGS='-DGGML_METAL=on'` when installing the
locked environment. The dependency bump alone does not prove any Metal
offloading, real-model inference, speedup or safe reclamation.

## Security-sensitive settings

| Key | Environment | Fallback | Rule |
| --- | --- | --- | --- |
| `trust_remote_code` | `LOCAL_LLM_TRUST_REMOTE_CODE` | `false` | enable only for an explicitly trusted model/source |
| `allow_remote_media` | `LOCAL_LLM_ALLOW_REMOTE_MEDIA` | `false` | remote HTTP(S) media remains fail-closed by default |

CORS and the administrative API are controlled at server startup rather than through `build_config`:

```bash
local-llm serve \
  --model nemotron-nano-4b-q8 \
  --enable-admin-api \
  --cors-origin http://127.0.0.1:3000
```

`--cors-origin` is repeatable. CORS is disabled by default. Enabling the admin API does not add authentication.

## Model selection and residency

The main selection options are:

```text
--model <registry-key>          start/select one configured model
--models <key> [<key> ...]     keep multiple runtimes resident
--default-model <key>          default route when request model is omitted
--model-path <path-or-ref>      direct model source override
--no-download                  fail rather than fetch a missing artifact
```

`--model-path` changes the runtime source but does not justify inventing missing revision, hash or quantization metadata. For evidence-grade identity, provide explicit owned metadata rather than relying on path/filename parsing.

## Identity metadata

The resolved configuration can carry the following identity evidence when supplied explicitly or through the registry:

- `quantization`;
- `artifact_sha256` / registry `sha256`;
- `artifact_revision` / registry `revision` / `hf_revision`;
- backend and resolvable backend version;
- allowlisted effective serving settings used to compute `runtime.config_digest`.

Missing identity remains missing. Local LLM Server does not claim a verified fingerprint simply because a filename happens to contain a quantization label.

See [`runtime-identity-api.md`](runtime-identity-api.md) for the public representation.

## Thinking-mode validation

Model registry metadata controls whether thinking is unsupported, always enabled or switchable. Invalid explicit combinations fail during configuration resolution rather than being silently ignored. Examples include trying to enable thinking for a model declared as non-thinking, or trying to disable it for a model declared as always-thinking.

## Reproducibility guidance

For comparisons or AI Performance Lab evidence campaigns, record at minimum:

- registry/model key and effective model ID;
- backend and backend version when available;
- artifact revision/hash/quantization when available;
- `/v1/runtime/identity` payload;
- relevant CLI/environment/registry settings;
- server package revision/version;
- hardware identity actually observed.

Do not treat two runs as the same execution configuration merely because the public model name matches.

## Inspecting the effective configuration safely

Use:

```bash
curl http://127.0.0.1:1235/v1/runtime/identity
```

The `runtime.config` object is generated from the same non-sensitive allowlist covered by `runtime.config_digest`. Private paths, download URLs and credentials are excluded by design.

## Local image-generation runtime

The built-in `qwen-image-2.1` entry uses the `diffusers_image` backend and declares
`image_generation` with text input and image output. The current built-in baseline is the
official BF16 pipeline and records a 33.12 GB weights lower-bound for runtime admission; it is
deliberately not presented as a lightweight local profile. Runtime defaults live in the registry and
can be overridden through the CLI/environment settings above. Public requests are rejected when
they exceed `image_max_pixels` or `image_max_inference_steps`; these are runtime policy bounds,
not provider hints.

Install the optional image-runtime dependency profile separately from the core Korgis lock:

```bash
python -m pip install -r requirements/image.txt
```

The image stack is intentionally not part of the default `uv sync --frozen` path, so text/VLM
users and normal CI do not inherit PyTorch/Diffusers dependencies. The dependency profile pins
the Diffusers source revision used for this integration instead of relying on a moving Git main.

Then download and serve:

```bash
local-llm download qwen-image-2.1
local-llm serve --model qwen-image-2.1 --no-download
```

`image_device=auto` prefers MPS when available, then CUDA, then CPU. This selection is runtime
behavior, not a hardware-performance guarantee. Representative Apple Silicon performance and
memory evidence remains separate from deterministic software validation.


### Qwen Image 2.1 MFlux Q8 profile

The Apple/MLX-oriented profile is a separate model key:

```text
qwen-image-2.1-mflux-q8
```

It uses `mflux==0.20.0` and the pre-quantized
`mflux-community/qwen-image-2-1-mflux-q8` checkpoint. Korgis verifies the checkpoint's indexed
shards and stored `quantization_level=8` metadata; it does not infer Q8 from the repository name.

Install the optional runtime independently from the core lock:

```bash
python -m pip install -r requirements/image-mlx.txt
local-llm download qwen-image-2.1-mflux-q8
local-llm serve --model qwen-image-2.1-mflux-q8 --no-download
```

The registry records 24.04 GB as artifact/catalog size and 24,025,558,302 bytes as a lower bound
for the three model-weight components used by MFlux. Those values are not peak runtime memory.
Backend overhead, activations and real peak unified-memory use remain unavailable until measured.

Korgis deliberately does not enable MFlux's low-RAM callback inside this resident backend. That
callback deletes the text encoder after prompt encoding, which is valid for a bounded CLI
generation but would make a long-lived server unable to encode later requests with different
prompts. The resident runtime prioritizes correct repeated-request semantics.

The model is governed by the upstream Qwen research license. Deterministic CI validates software
contracts only; it does not establish performance, memory-fit or production-safety claims for a
specific Mac.


### Qwen Image 2.1 GGUF Q4_K_M via stable-diffusion.cpp

The GGUF profile is a separate runtime identity:

```text
qwen-image-2.1-gguf-q4km
```

It is a three-artifact bundle rather than a single GGUF model:

```text
~/.local-llm/models/qwen-image-2.1-gguf-q4km/
├── diffusion/qwen-image-2.1-Q4_K_M.gguf
├── text_encoder/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf
└── vae/qwen_image_2.1_vae_bf16.safetensors
```

`local-llm download qwen-image-2.1-gguf-q4km` downloads all required files and verifies the
registry SHA-256 values. The model is considered downloaded only when all three required files
exist. A user-supplied `--model-path` for this backend denotes the bundle root, not the denoiser
GGUF file itself.

Korgis does not install or silently replace the native inference engine. Build/install
stable-diffusion.cpp separately and point Korgis to its `sd-server` executable:

```bash
export LOCAL_LLM_SD_SERVER_BIN="/absolute/path/to/sd-server"

uv run --frozen local-llm download qwen-image-2.1-gguf-q4km
uv run --frozen local-llm serve \
  --model qwen-image-2.1-gguf-q4km \
  --no-download
```

Korgis owns the `sd-server` subprocess lifecycle and talks to its native asynchronous
`/sdcpp/v1/img_gen` job API. The public application boundary remains
`POST /v1/images/generations`.

The built-in profile keeps 1024×1024, 20 steps, CFG 6.0 and Euler as its quality-oriented
generation defaults, while its `sd-server` startup is memory-bounded for Apple Silicon / shared-memory
machines:

```text
--offload-to-cpu
--params-backend diffusion=disk,te=cpu,vae=cpu
--max-vram -2
--model-args qwen_image_2_1_prefix_cache=false
--disable-prefetch
--vae-tiling --vae-tile-size 256x256
```

This keeps the largest diffusion parameters disk-backed, reserves approximately 2 GiB from the
managed device budget, avoids the persistent Qwen Image 2.1 prefix cache, prevents asynchronous
next-segment prefetch, and tiles VAE work. The trade-off is lower peak memory at the cost of more
disk I/O and slower generation. These settings are written into image-generation evidence under
`korgis.generation.memory`.

Dimensions for Qwen Image 2.1 must be divisible by 32. Request-level `size`,
`num_inference_steps`, `sampling_method`, `scheduler`, `guidance_scale` and `seed`
can override the configured generation defaults.

The low-memory startup controls are configurable through CLI or environment variables:

```text
--sd-server-params-backend     LOCAL_LLM_SD_SERVER_PARAMS_BACKEND
--sd-server-max-vram           LOCAL_LLM_SD_SERVER_MAX_VRAM
--sd-server-model-args         LOCAL_LLM_SD_SERVER_MODEL_ARGS
--sd-server-mmap               LOCAL_LLM_SD_SERVER_MMAP
--sd-server-disable-prefetch   LOCAL_LLM_SD_SERVER_DISABLE_PREFETCH
--image-vae-tiling             LOCAL_LLM_IMAGE_VAE_TILING
--image-vae-tile-size          LOCAL_LLM_IMAGE_VAE_TILE_SIZE
```

#### Reuse an existing local / LM Studio bundle without copying files

For the `stable_diffusion_cpp_image` backend, `--model-path` is a **bundle root**. Artifact
`local_path` values are resolved relative to that root. This allows Korgis to reuse files that
already exist under another model manager without duplicating multi-gigabyte weights.

Override the built-in artifact layout in `~/.local-llm/models.yaml`. For example:

```yaml
models:
  qwen-image-2.1-gguf-q4km:
    artifacts:
      diffusion_model:
        repo: "unsloth/Qwen-Image-2.1-GGUF"
        filename: "qwen-image-2.1-Q4_K_M.gguf"
        local_path: "unsloth/Qwen-Image-2.1-GGUF/qwen-image-2.1-Q4_K_M.gguf"
      text_encoder:
        repo: "unsloth/Qwen3-VL-8B-Instruct-GGUF"
        filename: "Qwen3-VL-8B-Instruct-Q4_K_S.gguf"
        local_path: "unsloth/Qwen3-VL-8B-Instruct-GGUF/Qwen3-VL-8B-Instruct-Q4_K_S.gguf"
      vae:
        repo: "Comfy-Org/Qwen-Image-2.1"
        filename: "vae/qwen_image_2.1_vae_bf16.safetensors"
        local_path: "qwen_image_2.1_vae_bf16.safetensors"
```

Then point Korgis at the common root:

```bash
uv run --frozen local-llm serve \
  --model qwen-image-2.1-gguf-q4km \
  --model-path "$HOME/.lmstudio/models" \
  --no-download
```

No absolute artifact paths are written into public generation metadata. Korgis records the safe
artifact basenames plus configured source repository/revision/hash metadata when available, so a
benchmark can distinguish different text-encoder quantizations without leaking the user's local
filesystem layout.

The built-in text encoder remains the validated `UD-Q4_K_XL` profile. A different compatible
Qwen3-VL GGUF quantization can be supplied through the override above, but it should be treated as
a distinct benchmark/runtime variant until representative generation evidence is collected.

The catalog size (~10.03 GB) describes the three artifacts, not peak runtime RAM. When the
files are local, resource admission uses their exact summed file size before falling back to
catalog size. Backend overhead, caches, activations and transient peak memory remain unknown
unless separately configured or measured.

The public runtime identity exposes backend/version, Q4_K_M quantization and the safe
configuration digest. Its evidence grade remains partial because the current generic
`verify-artifact` command is single-file; Korgis does not collapse three component hashes into
a fictitious single-file digest.

### Numbered GGUF and Qwen4 metadata inventory

Pass the first numbered shard of an existing local model. All sibling
shards must be present; unrelated GGUFs and the projector are not included.
The resident estimate counts the full shard size, even if a lower model
weight estimate or registry size is configured. No lazy memory discount.

```bash
python -m local_llm_server.qwen4_gguf_inventory --model-path /path/to/model-00001-of-00002.gguf
```

The diagnostic checks shard numbering, cross-shard tensor count, duplicate
names, quantization and spans; reports the Qwen4 per-layer embedding
table and routed expert weights separately. Lazy on/auto/off scenarios
describe serialized bytes only; actual RAM and buffers remain unknown.
Optional `--hash-bundle` reads all shards and reports the ordered manifest
digest; `verify-artifact` persists a complete receipt for registered numbered
GGUFs. Any changed shard invalidates it. A first-file SHA cannot certify the
complete model. The experimental OLMoE streaming preflight remains
single-file only. No projector is implicitly loaded or included.

### Official llama.cpp v1.1.1 lazy tensor loading

Use the existing pinned Metal installer with `--release v1.1.1` and
select its versioned binary explicitly. `LOCAL_LLM_SERVER_LAZY_MODE`
(on/auto/off) requires that exact release; unset maps to off on v1.1.1.
On/auto requires `LOCAL_LLM_SERVER_LOAD_MODE=mmap`; never combine with
experimental explicit SSD MoE streaming. A bounded native host-expert cache
experiment is available only under the conditions below. This does not reduce
resource accounting or enable Qwen4 automatically. See the Qwen4 pilot
workstream for remaining multi-shard and physical-device gates.


The v1.1.1 installer also produces a pinned `llama-fit-params` diagnostic.
After registering/verifying the local Qwen4 bundle (see pilot workstream),
run `python -m local_llm_server.qwen4_fit_probe --model-path FIRST_SHARD
--install-dir INSTALLATION_DIRECTORY --ctx-size 1024`. This reads a
current verified receipt, checks the tool digest and host pressure, and
reports the official no-alloc model/context/compute estimates per device.
It does not load an inference server or authorize admission. Context 8192
is a separate estimate for MCB. Existing installations are never overwritten.


For the attributed v1.1.1 lazy pilot, `LOCAL_LLM_SERVER_EXPERT_PLACEMENT`
accepts `auto` (normal native placement) or experimental `cpu`
(`--cpu-moe`, requires explicit mmap and lazy on/auto).
The resolved setting is included in runtime identity; native CPU-MoE
and tensor-override environment variables are rejected to prevent
unrecorded placement. It is not expert SSD streaming or a memory
discount. Admission continues to count the complete artifact.


For v1.1.1 only, `LOCAL_LLM_SERVER_REPACK_MODE=off` requests native
`--no-repack`, and `on` requests `--repack`. Unset preserves the existing
native default. Repacking can use extra CPU buffer layouts rather than
ordinary host-mapped weights; disabling it may avoid copies, but CPU speed
and memory residency must be measured. The setting is fingerprinted.

An explicitly selected v1.1.1 CPU expert configuration with mmap,
lazy on/auto and repack off may request `LOCAL_LLM_SERVER_MOE_CACHE_MIB=1024`
or `2048` and optional `LOCAL_LLM_SERVER_MOE_CACHE_CPU_SHARE=0.0..1.0`.
No default changes. The cache is additive to full artifact accounting,
not a bounded SSD read cache or a resident discount. Native cache flags,
repack and host-buffer overrides and cache trace environment variables
are rejected rather than silently altering runtime identity. Native
cache allocation/activation and throughput remain unqualified; inspect
actual allocation logs and cache statistics. FP8 remains v1.0.0-only.
