# DGX Spark GB10 qualification guide

Status: experimental candidate; target-device inference not yet qualified.
Scope: Linux ARM64, a single NVIDIA GB10, managed llama-server CUDA text inference.

## Prerequisites

Use the NVIDIA [llama.cpp Spark playbook](https://build.nvidia.com/spark/llama-cpp) to build a CUDA-enabled llama-server for GB10 (CUDA architecture 121a-real in the current playbook). Pin the upstream source revision and retain its binary SHA-256. Do not select a macOS binary or bypass Korgis's existing binary compatibility checks. Use an operator-owned installation; do not install drivers or alter shared-host settings without authorization.

Install Korgis using the normal locked development setup in the root README. Linux ARM64 installation of the pinned llama-cpp-python dependency and all CLI dependencies still needs a real-host qualification. The managed llama-server path is the first target; MLX and Metal paths are not part of this pilot.

## Repeatable setup helper

With a clean, operator-provisioned llama.cpp checkout at a reviewed exact commit,
and the DGX OS CUDA toolkit, CMake, Git and uv available:

```bash
bash scripts/setup_dgx_spark.sh /absolute/path/to/llama.cpp \
  "$(git -C /absolute/path/to/llama.cpp rev-parse HEAD)" \
  "$HOME/builds/llama-gb10-candidate"
```

Review the upstream commit before invoking this command. The new build directory
must not already exist, and its parent must exist. The script runs locked Korgis
setup, builds only llama-server and llama-bench with the GB10 CUDA target,
records the source revision, hashes both binaries, and runs read-only hardware
preflight. It does not install system packages, change drivers, start a service,
download model weights, or authorize a model load. Failed build directories are
retained for diagnosis; choose a fresh directory for a new build.
ARM64 installation/build and CUDA execution remain unqualified until real-host evidence.

## Preflight (no model load)

From the repository root:

```bash
export LOCAL_LLM_SERVER_BIN=/absolute/path/to/llama-server
uv run --frozen python -m local_llm_server.dgx_spark --llama-server "$LOCAL_LLM_SERVER_BIN"
```

This checks an allowlisted GB10 GPU name and driver version through nvidia-smi, Linux ARM64, measured host RAM and CUDA GB10 visibility in the selected binary. It does not certify kernel execution, artifact integrity, available capacity for a particular model or authorize loading. It never exposes hostnames, UUIDs, private paths or raw command output. Unavailable measurements remain null.

GB10 has shared DRAM. NVIDIA documents that [nvidia-smi GPU memory totals can be unsupported](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html); use /proc/meminfo MemTotal and MemAvailable for the single host pool. Swap is an observation, not an additional capacity budget. Accelerator memory remains unavailable rather than a second pool.

## First managed inference

Use a small already-downloaded and verified GGUF to minimize risk. The following is a candidate invocation using the existing registry entry and managed subprocess:

```bash
export LOCAL_LLM_DGX_SPARK=1
export LOCAL_LLM_HOST_MEMORY_GUARD=1
export LOCAL_LLM_SERVER_BIN=/absolute/path/to/llama-server
uv run --frozen local-llm download qwen3.5-4b-q4km
uv run --frozen local-llm verify-artifact qwen3.5-4b-q4km
uv run --frozen local-llm serve --model qwen3.5-4b-q4km \
  --backend llama_server --host 127.0.0.1 --port 1235 \
  --ctx-size 8192 --n-gpu-layers -1 --max-concurrent-requests 1 --no-download
```

Inspect the selected backend's startup evidence to confirm actual GPU offload rather than assume it from flags. Keep the existing admission and compatibility checks enabled. The Linux opt-in host guard uses the existing 1.5x estimated growth allowance, OS reserve and pressure refusal; these heuristics are not calibrated for GB10 and may legitimately refuse larger models. Do not reduce estimates or disable the guard to get around refusals. Configure a separate explicit memory budget with operator-owned limits if needed, not a fictional VRAM pool. Stop the foreground-owned service with its normal shutdown path.

```bash
curl -fsS http://127.0.0.1:1235/health
curl -fsS http://127.0.0.1:1235/v1/runtime/identity
curl -fsS http://127.0.0.1:1235/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b-q4km","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":32,"temperature":0}'
```

Use the model identifier returned by /v1/models if the registry key is not routable. The opt-in identity enrichment only attaches the observed GB10 family, driver version and UMA type after a successful probe; it does not claim that a particular inference ran on CUDA. The runtime binary identity and real execution logs provide separate evidence.

For remote clients use an authenticated SSH tunnel, keeping the inference server on loopback. Do not expose unauthenticated inference or admin routes.

```bash
ssh -N -L 1235:127.0.0.1:1235 user@spark
```

## Acceptance and scaling

1. Record OS, architecture, observed RAM, driver, exact Korgis revision, llama-server version and binary digest, verified GGUF identity.
2. Run health, non-streaming and true streaming inference; test cancellation, bounded queues, invalid requests and shutdown with no owned processes or ports remaining.
3. Record idle/load/peak/after-stop memory and swap, refusal under insufficient headroom and repeat load/unload cycles. No automatic eviction.
4. Compare the same GGUF, prompt, context, thinking and sampling parameters on Mac and GB10; collect quality, TTFT, prefill/decode, total latency and memory. Distinguish client network overhead.
5. Increase model size one step at a time: existing 4B, 27B and Qwen4 profiles before GPT-OSS 120B and experimental DeepSeek/GLM profiles. Qualify split artifact integrity, engine support and capacity independently.

The preview does not qualify 120B+ models, vLLM, TensorRT-LLM, SSD offload, distributed inference or production memory reclamation. These require separate measured evidence. A valid capacity refusal is not an inference failure.
