# Qwen4 bounded host payload sampling

Experimental physical qualification, first slice only. The existing candidate fit and preflight are unchanged. This diagnostic is not a native serving path and cannot authorize a load.

Run on the representative Apple Silicon Mac only via a separately reviewed, exclusive runner task, with an external 90-second process timeout and cleanup. Pin the exact diagnostic source, candidate build source/tree, and existing two-shard receipt digest. Do not reuse the metadata-only runner permission. No downloads, network serving, cache flushes or full model load.

```sh
python -m local_llm_server.qwen4_component_sample \
  --candidate-dir "$CANDIDATE_DIR" --expected-source "$BUILD_SOURCE" \
  --expected-tree "$BUILD_TREE" --expected-manifest "$MODEL_MANIFEST" \
  --component static_sample
```

Repeat in fresh processes for `ple_rows` and `routed_expert_sample`. Each probe reads at most 8 MiB of verified payload in 1 MiB chunks, checks descriptor identity, retains only the sampled buffers, samples host and diagnostic process before/during/after, stops on non-normal pressure, unavailable observations, insufficient headroom or swap growth above 128 MiB. The runner must enforce exclusive execution and the external timeout; the internal deadline is cooperative between reads. No private paths, raw payload or prompts in output.

The output is a host-only observation. It is not a native runtime component bound: Python allocator retention, kernel page cache, background activity, quantization and Metal buffer layout differ from serving. Do not extrapolate or sum sample deltas, or convert them into a memory admission discount. Required next probes: exact native static buffer allocation, PLE gather, cache/staging, KV/recurrent and compute buffers with Metal telemetry, plus overlap/cleanup evidence. Full-model load remains blocked until a conservative qualified envelope and ordinary managed admission allow it.
