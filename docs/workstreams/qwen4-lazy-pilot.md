# Qwen4 lazy tensor pilot

Status: active
Last reviewed: 2026-12-05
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
| Q4-5a | Exact shard ranges and isolated bounded positional reader | GGUF metadata / native prototype / fixtures | Q4-2 | yes | PHYSICAL PRIMITIVE PASS |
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

[ds4 b3f5018](https://github.com/antirez/ds4/tree/b3f50180ec2c7324892be1f50bc83555ccb8d5e7): selected reads, bounded staging and overlap. Extend v1.1.1's existing shared cache banks; do not transplant the older fork's per-layer cache or global mmap disable. Preserve PLE/routing/scales/reduction; reject host fallback/CPU-share.
Q4-5a: reader, PLE and CPU GGML PASS. Q4-5b: offsets/FDs, LRU banks, synced upload; distinct build identity. Strict: one device/sequence, no host fallback, bounded banks, cold routed ranges. `KORGIS_QWEN_ADAPTIVE_PREFILL=1` enables up to 32 tokens (default 8), limited by weakest bank before KV/graph allocation. `KORGIS_QWEN_FILE_ONLY=1`: metadata-only expert buffers, no payload load, unmap exclusive interiors, reject original graph weights. `KORGIS_QWEN_PLE_PREAD=1` gathers compact original-type PLE rows with existing scale; lazy mapping retained. Host staging/input each <=32 MiB. `KORGIS_QWEN_IO_PIPELINE=1`: coalesced reads, 1/2/4 workers (`KORGIS_QWEN_IO_WORKERS`), ordered uploads, <=64 MiB staging, I/O stats. Serial retained. No admission credit. Wave CPU oracle PASS. `KORGIS_QWEN_COMPACT_PREFILL=1` + adaptive: at most two waves, separate slot maps, same banks, sync before reuse, fail closed. Physical full graph pending. `KORGIS_QWEN_WAVE_LOOKAHEAD=1` + compact/pipeline: selected contiguous miss range, <=16 MiB within 64 MiB staging; pread during wave 0, join before upload, reuse bytes. no_alloc counts staging.

## Candidate preflight

[Physical smoke 47435956797](https://github.com/daniele21/local-runner-infra/actions/runs/47435956797): a5ee1a0 F32 routed PASS, CPU PLE PASS, cleanup PASS; full inference untested. Admission REJECT (33.77 GiB partial floor).

[Mac fit 47441054682](https://github.com/daniele21/local-runner-infra/actions/runs/47441054682): 795603c, 3 no_alloc runs PASS; 1024/4096 ctx KV 92,372,992/171,016,192 B, compute 9,496,640/14,999,584 B; 1/2 GiB cache+staging 1,073,307,648/2,145,714,176 B. Metal recommended 26,800,603,136 B; swap unchanged. No physical bounds or discount.

New opt-in `KORGIS_QWEN_PLE_FILE_ONLY=1` requires expert file-only + PLE pread; table metadata-only, original graph weights rejected. Candidate fit `--file-only` constructs compact graph without allocating payloads. Compare estimates on Mac; physical load still blocked.


## Physical checkpoint — 2026-12-05

Owner-approved shared-host experiments; model never downloaded again. Local receipt refresh [47531693014](https://github.com/daniele21/local-runner-infra/actions/runs/47531693014) streamed both existing shards and restored exact manifest `ec0f689348a300bad004fb50feccb67914a5ca1263111c33d544a2f2d82e250c`; stale file stamps only. Host ramp [47533207082](https://github.com/daniele21/local-runner-infra/actions/runs/47533207082) completed 2 GiB of real static payload, normal derived pressure, zero swap growth, ledger empty. See [host sampling](../qwen4-component-sampling.md).

Physical native suite [47534591059](https://github.com/daniele21/local-runner-infra/actions/runs/47534591059), `local-mac-mini-3`, non-paravirtual Metal, 32 GiB. Source `b2d3ea3e4f283c45b62dcbe1b4aee4f92a867a48`, hosted build run 47534093803, checkout `8888d614c7efd3f0dd70100c462c7a788cda8060`, tree `638e9fbf1dec3554d50973fd96385f12f55576ba`, artifact 15939175412, ZIP SHA256 `20e6b5195bbdd1a40c381b7a17879e5dd8876c6b6918f04ab933b10702eeb8eb`. Seven cases PASS under transient ResourceManager admission, original guard, sampled host pressure normal, swap 0 throughout, empty ledger and private cleanup. Four listeners and one worker observed at start/end (not exclusive host qualification).

| Physical native case | Requested payload / device storage | Observed outcome |
| --- | ---: | --- |
| Synthetic 8/32/128/256 MiB | 268,435,456 B maximum case | all copies verified, device available restored after each |
| Real static prefix | 8,388,608 B | native upload/readback exact |
| PLE first/last rows | 144 B, backend buffer 160 B | duplicate remap and readback exact; not full PLE graph |
| Two selected down experts | 1,441,792 B | native selected read pipeline + Metal slot roundtrip exact, staging 10,092,544 B |

256 MiB calibration: native process footprint 56,230,632 B before, 325,092,264 B touched, 56,509,160 B released; device available 26,800,144,384 -> 26,531,708,928 -> 26,800,144,384 B. Parent sampling can miss short-lived child peaks. Native phase observations, host estimates and device bytes overlap; none is a complete physical bound. No performance benchmark or full model load.

**Full model preview still REJECT**: canonical partial floor 36,258,328,864 B (full GGUF bundle + configured 1 GiB cache), context/backend overhead/safety margin unavailable; host growth and OS reserve refusal. No load authorization or residency discount. Q4-5a primitive evidence does not establish production cache correctness or numerical graph equivalence; Q4-3/Q4-4/Q4-5c/Q4-5d remain blocked until qualified component geometry, simultaneous peak and actual managed load are demonstrated. Next: measure actual model-shaped static, KV/recurrent, compute, PLE and expert-cache/staging allocations (not repeated byte-only extrapolations), then consider ordinary managed admission using a conservative complete qualified envelope. Full integration and release gates, including #286, unchanged.
