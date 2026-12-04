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
| Q4-5b | Port explicit I/O to v1.1.1 cache/graph, preserving PLE | native backend | Q4-5a | yes | READY |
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
Use text-only mode; projector separate. Real Mac evidence requires
reviewed exact binary and complete artifacts, host headroom, matched
context, one runtime, pressure/swap/TTFT/decode and lifecycle cleanup.
Qwen4 text-only registry entry is explicit, never the default. MCB owns
external evaluation; require a current all-shard receipt and public identity. Do not reuse the
older experimental backend or enable the projector. A safe refusal is valid.
Do not equate metadata arithmetic or hosted
CLI build with physical RAM availability. An exploratory operator-run generation is recorded below; managed physical qualification remains blocked.


## Native allocation estimate before real inference

Official v1.1.1 `llama-fit-params --fit-print on` uses no_alloc model
metadata and a diagnostic context (upstream common/fit.cpp). The same
versioned installer now includes and hashes the tool. A read-only probe
requires an all-shard receipt, normal derived pressure and verified
tool digest. It does not apply returned fit settings or launch a server.
The fixed all-layer estimate reports host and device model/context/compute
MiB converted to bytes; these are not physical peak/unified memory.
Do not discount the serving envelope from these numbers. First obtain a
1024-context estimate, then 8192 (canonical MCB) only if the host remains
safe. Real generation/reclamation and actual RAM calibration remain
blocked pending target-Mac evidence and canonical admission.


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
discount. The native fit probe does not qualify serving. A later opt-in serving
experiment requires ordinary CPU buffers (repack off), as described below.

Operator's current full bundle verification succeeded; both previously
reported fit runs used the same manifest and exact fit binary. No
representative generation evidence yet. A placement-only result can
inform a backend strategy, but cannot calibrate a memory guarantee.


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

The independent Ai2 OLMoE Q4_K_M candidate is registered as
`olmoe-1b-7b-0924-instruct-q4km-pilot`. Use the verified local artifact
with `python -m local_llm_server.moe_placement_canary --model-path LOCAL_FILE
--install-dir INSTALLATION_DIRECTORY --placement auto`. Default is preview;
`--execute` requires canonical admission. Full weights plus 2 GiB allowances,
16-token request, host/process checkpoints and managed cleanup; no continuous
load-peak measurement. This cannot qualify Qwen4 or justify a discount.
Do not retry on unchanged insufficient headroom.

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

Focus on Qwen4, not the small canary or dashboard. Pinned upstream
`llama-model-loader.cpp` CPU override considers extra buffer types;
`llama-model.cpp` only uses mmap buffers for supported default buffer
types. `--no-repack` disables extra CPU layouts, a plausible way to
avoid materialized weight copies. Cache eligibility requires actual
host weight buffers; verify native logs rather than assuming allocation.
First compare CPU mmap + lazy with repack off, then opt-in native
cache 1024/2048 MiB with share 0 initially, tuning CPU share only if
measured cache is active and resource headroom allows. The launcher
now exposes these options on exact v1.1.1; default behavior and canonical
admission unchanged. Do not repeat forced runs under unchanged swap
or extrapolate an admission discount. Explicit SSD expert streaming
remains a separate native backend task.

## DwarfStar convergence (2026-12-04)

Reference: [DwarfStar pinned b3f5018](https://github.com/antirez/ds4/tree/b3f50180ec2c7324892be1f50bc83555ccb8d5e7), Qwen selected reads, bounded staging and overlap. Official v1.1.1 already groups compatible expert tensors into shared cache banks; extend that owner rather than transplanting the older fork's per-layer slots wholesale. PR #25294 disables mmap globally; v1.1.1 PLE requires lazy mmap ranges. Preserve PLE while migrating routed weights to explicit reads, original expert IDs/scales and ordered reduction. Existing v1 cache large-batch host fallback and CPU-share prevent a hard resident cap: replace or explicitly reject those paths before claiming bounded streaming. Q4-5a adds diagnostic shard-relative absolute file offsets, strides and complete detected-group layout checks plus an isolated POSIX pread primitive with synthetic concurrent-read, bounds and failure tests. It is not linked into llama-server, not page-cache bypass, and never authorizes load. Use native loader offsets in serving; diagnostic metadata is only an independent oracle. Next: port file ownership and cache fill to exact v1.1.1, then verify Metal prefill/decode, short-read cancellation, GPU slot lifetime, cache/staging budgets and cleanup. No forced runs under unchanged swap; no changes to admission or stable binaries. Compare matched Qwen4 runs with cache-off/no-repack first; measure logical bytes/token, hit/miss, I/O stall, TTFT, decode and system pressure.
