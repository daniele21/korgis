# Qwen4 lazy tensor pilot

Status: active
Last reviewed: 2026-12-04
Owner: GGUF artifact identity, llama-server adapter and resource admission
Read when: qualifying Qwen4 text-only lazy loading or multi-shard artifacts

## Outcome and boundaries

Allow the operator to qualify their already-local Qwen4 35B A3B text GGUF
without downloading it again, loading the projector, changing the default
runtime or bypassing admission. Separate serialized bytes, candidate lazy
tensors and actual RAM. Exact official v1.1.1 source
`1579b02545274244eb159d204218d8dfab37baf0` supports qwen4exp and
per-layer token embedding lazy reads. It is not the July experimental
expert-streaming fork. No combined mode or memory discount is qualified.

## Work graph

| ID | Outcome | Owner | Depends on | Parallel | State |
| --- | --- | --- | --- | --- | --- |
| Q4-1 | Exact official release, Metal install and explicit lazy policy | llama-server adapter / installer / CI | pinned source | yes | ACTIVE |
| Q4-2 | All-shard inventory, identity and conservative accounting | GGUF metadata / artifact owner | local artifact | yes | DONE |
| Q4-3 | Text-only bounded target-Mac qualification | device evidence / managed lifecycle | Q4-1, Q4-2 | no | BLOCKED |
| Q4-4 | Evidence-bound lazy resident envelope | memory_envelope / resource owner | Q4-3 | no | BLOCKED |
| Q4-5a | Exact shard ranges and isolated bounded positional reader | GGUF metadata / native prototype / fixtures | Q4-2 | yes | ACTIVE |
| Q4-5b | Port explicit I/O to v1.1.1 cache/graph, preserving PLE | native backend | Q4-5a | yes | ACTIVE |
| Q4-5c | Qualify bounded cache, staging and managed admission | native backend / resource owner | Q4-5b, Q4-4 | no | BLOCKED |
| Q4-5d | Overlap GPU/I/O, improve prefill and cache policy | native backend | Q4-5c | no | BLOCKED |

## Acceptance and checkpoint

PRODUCT_FEATURE / INTEGRATION candidate; selector owns validation profile.
Artifact [#299](https://github.com/daniele21/korgis/pull/299) integrated
at `65ee169`; backend [#298](https://github.com/daniele21/korgis/pull/298)
converges on that base. Operator metadata-only inventory: 912 tensors,
35,184,587,040 disk bytes, 11,520,258,048 PLE bytes,
20,703,084,544 routed bytes. Initial inventory was metadata-only; subsequent verified manifest and exploratory inference are recorded below. Exact-head
automated gates required; no release promotion. FULL currently blocked
by expired diskcache exception #286. Upstream lazy auto threshold is
strictly greater than 4 GiB; Korgis explicit v1.1.1 defaults to off,
requires mmap for on/auto and rejects native env overrides and explicit SSD
expert streaming. Native cache experiment conditions are below; v1.0.0 unchanged.
Text-only, explicit non-default registry entry; no projector or old fork.
Real Mac: reviewed binary, verified all-shard receipt, public identity,
headroom, matched context, single runtime, pressure/swap/TTFT/decode and
cleanup. Safe refusal is valid. MCB owns external evaluation.


## Native allocation estimate before real inference

Official `llama-fit-params --fit-print on` uses no_alloc metadata/context. The installer hashes the tool; the probe requires verified shards, binary and normal pressure. Fixed all-layer estimates are not RAM peaks. Compare context 1024 then 8192 only with headroom; never discount serving admission.


## Operator evidence and next placement diagnostic

Representative operator results for the same verified manifest and fit binary:
32 GiB Apple Silicon; official v1.1.1; 1024 context: Metal weights 21657 MiB,
Host weights 11320 MiB, context 88 MiB, compute 138 MiB; 8192 context:
identical weights, context 263 MiB, compute 138 MiB. Both are no_alloc
estimates only. Reclaimable pages before 8192 probe: 10.46 GiB; swap was
unavailable. Current standalone canonical admission still refuses this
model. No physical load evidence, and no inferred PLE resident discount.

Use the same installed diagnostic with `--expert-placement cpu` to compare
native `--cpu-moe` placement with default Metal placement at context 8192.
This moves routed expert weights to CPU buffer types; it is not a bounded
SSD cache and does not prove a smaller RAM working set. The diagnostic
includes a canonical standalone admission preview using full bundle bytes
plus native context/compute estimates, with other overhead unknown.
A preview never authorizes inference, even if not rejected.

Physical qualification must use managed admission and an isolated runtime,
with the exact installed server binary and verified bundle, baseline host
memory/swap, repeated bounded load/generate/unload, sampled backend RSS and
physical footprint, process pageins/disk read counters, native rates and
post-unload cleanup. Retain refusals as evidence. Stop at elevated pressure,
unexpected swap growth, missing critical observations or lifecycle failure.
The API now exports Darwin process physical footprint and cumulative disk
and page-in counters scoped to the owning process. These are not exclusive
Metal memory or physical SSD traffic; do not sum overlapping process scopes.
Calibrate peak load and steady-state separately before changing admission.


Serving now exposes the same CPU-expert placement as an explicitly
selected v1.1.1 runtime option, not the registry default. Both placement
variants remain subject to unchanged admission. MCB's initial Qwen4
configuration requires `auto`; CPU placement needs its own qualified
execution configuration and lineage.


## Native CPU-mapped experts with a GPU cache (diagnostic only)

Pinned upstream v1.1.1 `docs/moe-cache.md` explains that CPU experts
remain unpinned under mmap and that a native GPU cache serves small
decode batches. Large batches may still upload the experts they use.
The cache is a device cache of host experts, not a hard physical RAM
or SSD working-set cap. `src/llama-moe-cache.cpp` uses dummy allocation
buffers during no_alloc; the fit result is not cache occupancy evidence.

Run the same no-inference probe with CPU placement and cache 0, 1024 or
2048 MiB. Cache CPU-share is fixed at zero for the diagnostic. The
canonical standalone admission preview adds the entire cache request to
full shard bytes and native context/compute estimates; no serving
discount. The serving experiment requires ordinary CPU buffers (repack off).

Both fit runs used the verified manifest and exact fit binary.


## Operator CPU-placement observation and incomplete fit accounting

Operator reports at context 8192, same verified artifact and tool:
CPU placement at 0/1024/2048 MiB requested cache reports identical
Metal model 2,559,574,016 bytes, Host model 14,151,581,696 bytes,
KV/context 275,775,488 bytes, compute 193,986,560 bytes. Total reported
16.001 GiB, not physical RAM. Host swap now measured 16,638,279,680
bytes and unchanged across the observed endpoints. Available memory
7.19–7.49 GiB; all canonical previews rejected. No inference.

Pinned upstream `common/fit.cpp::common_get_device_memory_data_impl`
drops buffer types that are neither host nor associated with model devices;
`common_fit_measure` / `common_memory_breakdown_rows` instead include
remaining buffer types. This is a confirmed limitation of the aggregate
report, not proof which specific buffer explains the discrepancy. Both
paths force no_alloc and load mode NONE. The separate Korgis
`korgis-fit-buffers` tool uses the latter function, exact byte counts
and explicit row kinds, without patching native serving. The installer
builds and hashes it alongside the official tool. Use a fresh install
root (never overwrite previous installation) and `--full-buffers`.
Compare the serialized tensor payload with all reported buffers, and
record cache budget differences; a remaining gap can include lazy or
skipped tensors or allocation-layout differences, not a resident discount.
A requested but unchanged cache is not proof of cache activation.


Process telemetry correction: the macOS parent-death watchdog wraps the
backend in a child process. The previous observation addressed the
watchdog's PID, which was not a valid backend measurement. The managed
process owner now resolves exactly one direct child via libproc, and
resource observation fails closed if the child disappears or is ambiguous.
Do not compare earlier watchdog-attributed values with corrected samples.


## Small-model managed placement canary (deprioritized)

OLMoE canary remains in the independent MoE pilot; use `moe_placement_canary`
with verified artifact and binary. Preview by default, execute requires
canonical admission. Not Qwen4 qualification; no retry on unchanged headroom.

## Functional baseline and focused optimization

Operator-reported successful HTTP generation on 32 GiB Apple Silicon:
[PR #298 observation](https://github.com/daniele21/korgis/pull/298#issuecomment-7416072630).
Exact Korgis checkout fe197f1; native reported build-1@1579b02; mmap,
CPU experts, lazy on, ctx 1024, batch/ubatch 128, threads 8, auto GPU,
fit on, response cache disabled, native cache absent. Load 32.635 s,
30 prompt tokens at 9.487 t/s, 64 generated tokens at 9.388 t/s.
Point RSS 5.18 GiB, system swap 31.77 GiB (no immediate pre-load baseline).
The operator disabled host guard for this exploratory run. This proves
functional generation only. No cleanup, residency or safe admission proof.

CPU mmap requires ordinary CPU buffers (`--no-repack`). Compare cache 0/1024/2048 MiB with share 0; unchanged admission. Do not retry forced runs on unchanged swap.

## DwarfStar convergence

[ds4 b3f5018](https://github.com/antirez/ds4/tree/b3f50180ec2c7324892be1f50bc83555ccb8d5e7): selected reads, bounded staging and overlap. Extend v1.1.1's existing shared cache banks; do not transplant the older fork's per-layer cache or global mmap disable. Preserve PLE lazy ranges, routing IDs/scales and reduction. Replace/reject large-batch host fallback and CPU-share before claiming a resident cap.
Q4-5a: reader, PLE and routed CPU GGML PASS. Q4-5b: native loader offsets/FDs, LRU banks and synchronized upload. #298 tree af6e4d6 server/mmap/CLI PASS; distinct identity required. Strict: one device/sequence, no host fallback, bounded banks, cold routed ranges. `KORGIS_QWEN_ADAPTIVE_PREFILL=1` enables up to 32 tokens (default 8), limited by weakest bank before KV/graph allocation. File-only opt-in in the patched build (`KORGIS_QWEN_FILE_ONLY=1`) uses separate zero-sized expert buffers, skips payload loads, releases exclusive mapped page interiors and rejects original experts in graph ops. `KORGIS_QWEN_PLE_PREAD=1` gathers compact original-type PLE rows with existing scale; lazy mapping retained. Host staging/one graph input each <=32 MiB. no_alloc conservative. Opt-in `KORGIS_QWEN_IO_PIPELINE=1` coalesces contiguous selected IDs/slots, uses 1/2/4 readers (`KORGIS_QWEN_IO_WORKERS`), ordered uploads, <=64 MiB staging and cumulative I/O telemetry. Serial control retained. No page-cache bypass, discount or hardware proof. Hosted only. Wave CPU oracle PASS `a09fe9b`. Opt-in `KORGIS_QWEN_COMPACT_PREFILL=1` + adaptive: at most two waves, separate slot maps, same banks, sync before reuse, fail closed. Native graph qualification pending: hosted Metal lacks SIMD-group reduction; gather-only copy oracle separate. Real task requires reviewed-main.

## Candidate preflight

#298 artifact 15864065716, run 47378688156; build SHA `8c0a39a6ec5df9affd66f73556dd77a11a12a258`.

```bash
uv run --frozen python -m local_llm_server.qwen4_candidate_preflight \
  --model-path "$MODEL_PATH" --candidate-dir "$CANDIDATE_DIR" \
  --expected-source "$CANDIDATE_SOURCE_SHA" --cache-mib 1024
```

Verified shards; repeat at 2048 MiB. Residual-budget planner blocks on unknown costs. No binary execution, load authorization or admission discount. Retain refusals. Compare official lazy/cache and candidate modes; match workloads, separate cold/warm runs. Do not flush global caches. Real inference requires reviewed exact source and live admission.
