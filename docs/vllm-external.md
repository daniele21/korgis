# External vLLM runtime preview

Status: experimental adapter; not a qualified GPU deployment.
Scope: one externally owned text/chat model on an explicitly configured loopback
endpoint. Korgis does not install vLLM, download its weights, start or stop its
container, or own its memory. No remote/cloud fallback.

## 1. Start a verified external runtime

On DGX Spark choose the NVIDIA [single-device vLLM playbook](https://build.nvidia.com/spark/vllm/advanced)
and the recipe for your actual memory capacity. Start with the unmodified model,
container and runtime options; NVIDIA currently recommends Qwen3.8 27B NVFP4
for Spark. Keep the image digest, checkpoint revision, quantization, GPU choice
and all startup flags as separate deployment evidence. Keep the host-side API
bound to 127.0.0.1:8000 (host networking loopback, or explicit loopback port
mapping with the appropriate bind inside the container). Do not expose it on
an untrusted network. A larger model or longer context is a separate capacity
qualification.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

Record the exact served ID returned by /v1/models (which can differ from the
checkpoint name). Test direct non-streaming and streaming inference first.
If the endpoint is authenticated, use its bearer key without writing it into
registry files; export LOCAL_LLM_VLLM_API_KEY securely in the Korgis process.

## 2. Configure one external model

Create an operator-owned YAML registry overlay, for example
`$HOME/.local-llm/vllm-preview.yaml`, with the actual served model ID replacing
the placeholder below. The example declares plain text chat and streaming only;
declare structured generation or thinking only after checking the exact model's
recipe and template. Korgis never claims ownership of the external artifact.

```yaml
models:
  spark-vllm:
    backend: vllm_external
    model_id: example/served-model-id
    tasks: [chat]
    input_modalities: [text]
    output_modalities: [text]
    features: [streaming]
    thinking_mode: none
    params:
      vllm_base_url: http://127.0.0.1:8000/v1
      max_concurrent_requests: 1
      timeout: 1200
```

The optional `vllm_model_id` parameter sets a distinct upstream served alias.
Quantization in the overlay is descriptive configuration, not verified weights.
To test JSON Schema add `structured_generation` to tasks and
`structured_output` to features. Only set switchable thinking and add the
thinking feature if the specific model supports the enable_thinking template
variable; other templates, e.g. those using a different flag, are not qualified
by this preview. Model reasoning policy is fixed or template-specific.

```bash
export LOCAL_LLM_REGISTRY_PATHS="$HOME/.local-llm/vllm-preview.yaml"
uv run --frozen local-llm serve --model spark-vllm \
  --backend vllm_external --host 127.0.0.1 --port 1235 --no-download
```

Use a dedicated Korgis instance and keep the vLLM server running. The attach
server cannot use a managed resident memory budget or co-reside with managed
Korgis runtimes. Existing host guard settings are not silently changed; if a
configured budget is present the attachment refuses. External serving is
responsible for allocating its own memory with a qualified configuration.
Stop the external service separately; stopping Korgis detaches only. The
initial path is CLI/HTTP, not a fully supported browser download/load workflow.

## 3. Application requests

```bash
curl -fsS http://127.0.0.1:1235/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"spark-vllm","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":64,"temperature":0}'
```

The adapter uses the canonical Korgis request and response path, translates
repeat_penalty into repetition_penalty, passes response_format, forwards a
declared thinking toggle using chat_template_kwargs.enable_thinking, and
normalizes vLLM reasoning to reasoning_content. It requests streaming usage and
requires actual SSE termination; it does not synthesize timing or token counts.
Model health and served alias are checked at attach and before each request;
this adds HTTP overhead. The endpoint must be numeric IPv4 loopback with an
explicit distinct port; proxies and redirects are disabled.

The public runtime identity deliberately stays partial: externally owned
checkpoint bytes, actual execution hardware and effective server launch
settings have not been independently attested. Korgis does not reuse response
cache entries for external vLLM. A stop/detach is not evidence of memory
reclamation. Closing an SSE connection does not establish GPU cancellation.

## 4. Qualification and next steps

- Run fake endpoint tests and the normal exact-head deterministic CI.
- Run the same verified model recipe direct vs via Korgis; check output,
  structured schema, thinking on/off (if supported), streaming usage,
  timeout/error behavior and actual backend cancellation.
- Record actual server startup evidence, capacity, version, image/checkpoint
  digests and physical GB10 hardware; compare direct vs adapter latency.
- Managed vLLM container lifecycle, model artifact manifests, physical UMA
  budgets, native metrics and mixed-runtime admission are separate work.
  Do not lower existing guardrails to make an experiment fit.

The direct vLLM provider in Experiments remains usable independently of this
adapter. Do not mix partial identity with verified canonical comparisons.
