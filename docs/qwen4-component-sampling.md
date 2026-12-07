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


## Progressive static payload experiment

To test the operator's hypothesis that macOS reclaims pages under load, the separate `static_ramp` component holds 8, 32, 128 and 256 MiB of **actual static GGUF tensor bytes** cumulatively. Each increment is reserved/committed using the unmodified Resource Manager in an isolated ledger; no reservation refusal is overridden. It records before/after observations and vm_stat page categories (including compressor, file-backed pages and swapouts), reports the first refusal or guard stop, and releases owned buffers/reservations. The ordinary canonical reserve and growth allowance are intentionally retained. Page categories overlap and process footprint cannot establish a full-runtime bound.

A separately reviewed Mac workflow with the exact source/model/build pins and external timeout may execute this 256 MiB scope. For an explicitly authorized exploratory run, other idle or active runners may coexist: record runner concurrency (or unavailable observations), keep all host/ledger/swap guards, and classify the results as shared-host diagnostic only. Exclusive execution remains required for comparative or qualification evidence. The private ledger does not account for other jobs' future reservations. The previous 8 MiB workflow is not authorization. This is a host payload experiment, not full-model/Metal allocation or inference. Do not silently substitute it for Gate B.

Receipt failures now distinguish missing shards, stale stamps, manifest mismatch and registry-path disagreement. The diagnostic resolves only the known UD-Q4_K_M alias locally and reports counts, sizes and digests, never private paths. No implicit rehash, receipt rewrite, download or change of the expected manifest. A stale receipt requires a separate explicit local verification of existing files; a different content identity requires explicit comparison with the intended model before continuing.

## Explicit stale receipt repair

The owner-approved, separate `python -m local_llm_server.qwen4_receipt_refresh --confirm-local-rehash` operation streams the two existing local shards using canonical bundle verification (35,184,587,040 bytes total, 1 MiB hash chunks). It requires the exact existing registry/receipt path match, sizes and pinned manifest, then saves only if content identity still matches and the old receipt remains unchanged. This is not a memory probe; page cache may be affected. Use a separate bounded trusted Mac task, no concurrent receipt writers or model file changes. No download, model modification or load.

## Extended shared-host ramp (separate reviewed scope)

Physical run [47529590972](https://github.com/daniele21/local-runner-infra/actions/runs/47529590972) completed all four original stages after receipt refresh: 256 MiB held, measured process footprint 25,641,488 -> 297,321,312 bytes, available host estimate 9,056,534,528 -> 9,039,872,000 bytes, zero swap change, normal derived pressure, empty ledger. No other runner workers observed; four registrations active. Evidence is exploratory, not causality or runtime bounds.

The new explicit `static_ramp_2gib` component adds cumulative 512/1024/2048 MiB stages to the original 8/32/128/256 MiB sequence. Same canonical incremental admission, 8 MiB read cap per chunk, 60-second cooperative deadline, 90-second supervisor, guard/headroom and swap growth limits. Stop and retain partial evidence on refusal; report sampled extrema, not a physical bound. No model download, Metal or inference. Do not silently enlarge the original component's scope. A separately reviewed owner-only runner request must pin the extended component and cap. The test may refuse before 2 GiB and must not be forced past a reservation refusal.

Extended physical run [47533207082](https://github.com/daniele21/local-runner-infra/actions/runs/47533207082) completed all seven stages through 2 GiB with unchanged swap (zero), normal derived pressure, empty ledger. Available estimate 9,344,040,960 -> 8,894,676,992 bytes while held, 9,753,608,192 after release. Process footprint 25,788,944 -> 2,192,804,672 bytes peak, 472,269,760 after release. Compressor occupancy and file-backed page counts varied; no causal isolation. Exact receipt verified; four listeners, one worker observed. The next qualification gap is native Metal rather than another host-only extrapolation; aggregate static payload is below 4 GiB. No inference or full-model admission evidence.
