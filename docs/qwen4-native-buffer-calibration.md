# Native buffer calibration (experimental diagnostic)

The fixed 8/32/128/256 MiB synthetic tensor probe uses the pinned official v1.1.1 GGML CPU or Metal allocator, with the same GGML source revision as the Qwen4 candidate (its patches modify llama-side files). It verifies actual allocation size, writes and reads back every byte, and observes backend-reported device memory and macOS process footprint before, after allocation, after touch and after release. Linux process footprint remains unavailable. Hosted paravirtual Metal is not representative Apple Silicon evidence.

This tool does not read model data, build an inference graph, allocate actual model components, qualify a cache or authorize serving. Buffer size is not physical footprint, process footprint and device counters can overlap, and release samples do not establish reclamation. Fixed caps apply to requested tensor/staging only, not library startup overhead. The hosted workflow exercises synthetic calibration only; never run it on the shared physical Mac before independent scope and host admission are reviewed. Keep #304's native binary and #305's host sample artifact unchanged. Next: use this measurement approach in bounded model-shaped probes for static weights, PLE, cache, KV and compute; use exact component shape and physical evidence before an admission decision.

## Extended native calibration candidate

The isolated synthetic calibration accepts only 8/32/128/256 MiB, checks allocation geometry and round-trip data, and emits device and process observations. Hosted Linux and paravirtual Metal validation does not qualify the physical Mac. The hosted Mac job now retains a separate executable plus exact checkout/upstream/binary identity for a later reviewed owner-only physical lane. That lane must independently verify artifact digest and provenance, enforce ordinary admission and continuously observe host pressure, swap and process lifetime with bounded external timeout; the packaged binary is not authorization. No model weights, graph, inference or memory discount. Stop on any refusal. No serving behavior change.

## Selected local model payloads

The native candidate adds fixed static, PLE and expert byte-roundtrip modes. It inherits only one read-only verified shard descriptor from the supervisor, never resolves arbitrary paths. Exact selected PLE rows (first and last, duplicated last remap) and two complete selected experts (first and last) use the existing selected-row and expert pipeline primitives. Static uses one bounded prefix. Each stride is at most 8 MiB, total device bytes at most 16 MiB, pipeline staging at most 64 MiB. No quantized graph or model inference; verified byte equivalence is not numerical correctness of the full Qwen graph or a qualified expert cache. Hosted fixture tests cover CPU and Metal, and reject invalid geometry. Only a separate reviewed physical suite may pass real GGUF descriptors to the candidate.

Physical suite `qwen4_native_qualification --suite all` uses a single verified hosted artifact, ordinary transient ResourceManager reservations for each bounded case (requested bytes plus explicit 256 MiB allowance, not a proven bound), continuous sampled host/swap/child footprint checks, 30s per-child deadline and deterministic termination/release. Fixed synthetic cases precede exact local static/PLE/expert byte copies. The original manifest and receipt must match; no writes to the model. The suite also reports the conservative canonical full-artifact+1 GiB-cache admission preview, never grants full load or computes an admission discount. Shared host evidence is exploratory, not a production cache or complete model graph qualification. Native hosted fixture tests are distinct from the Mac run.

Target Mac suite now observed seven passing cases; exact physical results and limitations are maintained in the [physical checkpoint](#physical-checkpoint--2026-12-05). This does not qualify the serving graph, complete cache or model-shaped resident envelope.

## Physical checkpoint — 2026-12-05

Owner-approved shared-host experiments; model never downloaded again. Local receipt refresh [47531693014](https://github.com/daniele21/local-runner-infra/actions/runs/47531693014) streamed both existing shards and restored exact manifest `ec0f689348a300bad004fb50feccb67914a5ca1263111c33d544a2f2d82e250c`; stale file stamps only. Host ramp [47533207082](https://github.com/daniele21/local-runner-infra/actions/runs/47533207082) completed 2 GiB of real static payload, normal derived pressure, zero swap growth, ledger empty. See [host sampling](qwen4-component-sampling.md).

Physical native suite [47534591059](https://github.com/daniele21/local-runner-infra/actions/runs/47534591059), `local-mac-mini-3`, non-paravirtual Metal, 32 GiB. Source `b2d3ea3e4f283c45b62dcbe1b4aee4f92a867a48`, hosted build run 47534093803, checkout `8888d614c7efd3f0dd70100c462c7a788cda8060`, tree `638e9fbf1dec3554d50973fd96385f12f55576ba`, artifact 15939175412, ZIP SHA256 `20e6b5195bbdd1a40c381b7a17879e5dd8876c6b6918f04ab933b10702eeb8eb`. Seven cases PASS under transient ResourceManager admission, original guard, sampled host pressure normal, swap 0 throughout, empty ledger and private cleanup. Four listeners and one worker observed at start/end (not exclusive host qualification).

| Physical native case | Requested payload / device storage | Observed outcome |
| --- | ---: | --- |
| Synthetic 8/32/128/256 MiB | 268,435,456 B maximum case | all copies verified, device available restored after each |
| Real static prefix | 8,388,608 B | native upload/readback exact |
| PLE first/last rows | 144 B, backend buffer 160 B | duplicate remap and readback exact; not full PLE graph |
| Two selected down experts | 1,441,792 B | native selected read pipeline + Metal slot roundtrip exact, staging 10,092,544 B |

256 MiB calibration: native process footprint 56,230,632 B before, 325,092,264 B touched, 56,509,160 B released; device available 26,800,144,384 -> 26,531,708,928 -> 26,800,144,384 B. Parent sampling can miss short-lived child peaks. Native phase observations, host estimates and device bytes overlap; none is a complete physical bound. No performance benchmark or full model load.

**Full model preview still REJECT**: canonical partial floor 36,258,328,864 B (full GGUF bundle + configured 1 GiB cache), context/backend overhead/safety margin unavailable; host growth and OS reserve refusal. No load authorization or residency discount. Q4-5a primitive evidence does not establish production cache correctness or numerical graph equivalence; Q4-3/Q4-4/Q4-5c/Q4-5d remain blocked until qualified component geometry, simultaneous peak and actual managed load are demonstrated. Next: measure actual model-shaped static, KV/recurrent, compute, PLE and expert-cache/staging allocations (not repeated byte-only extrapolations), then consider ordinary managed admission using a conservative complete qualified envelope. Full integration and release gates, including #286, unchanged.

## Earlier fit and placement evidence

### Native allocation estimate before real inference

Official `llama-fit-params --fit-print on` uses no_alloc metadata/context. The installer hashes the tool; the probe requires verified shards, binary and normal pressure. Fixed all-layer estimates are not RAM peaks. Compare context 1024 then 8192 only with headroom; never discount serving admission.


### Operator evidence and next placement diagnostic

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


### Native CPU-mapped experts with a GPU cache (diagnostic only)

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


### Operator CPU-placement observation and incomplete fit accounting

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


### Small-model managed placement canary (deprioritized)

OLMoE canary remains in the independent MoE pilot; use `moe_placement_canary`
with verified artifact and binary. Preview by default, execute requires
canonical admission. Not Qwen4 qualification; no retry on unchanged headroom.

### Functional baseline and focused optimization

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


## Native co-resident allocation rehearsal (candidate)

The separate compiled `korgis-qwen4-allocation-replay` target reuses the actual patched file-only no_alloc model/context geometry (1024 context, 1 GiB cache, ubatch 8), without loading weights or activating the server. It replays every reported model, KV/recurrent, cache/staging and compute buffer-type row using the same native allocator and touches the allocated buffers; all admitted allocations remain live simultaneously. Fixed 256 MiB chunk cap, 5 GiB aggregate cap, per-chunk grant protocol, device headroom check and explicit release. Unlike independently allocated byte samples, this measures the coexistence of the estimated allocations with real graph metadata. It still does not exercise production tensor placement/mmap, actual cache fill, graph execution or prove physical bounds. The supervisor must reserve before each grant and enforce host/swap/footprint checks; no full load or discount. Hosted fixture tests validate grants and refusal, not model execution.

## First co-resident physical rehearsal — 2026-12-05

Run [47543495844](https://github.com/daniele21/local-runner-infra/actions/runs/47543495844) on local-mac-mini-1; source `e992673b5c7524f67fed29ea01c3adef8a5c9448`, hosted artifact 15939821144 from build 47536479063. Exact original receipt verified. Actual no_alloc rows sum 4,085,195,328 B: model host 349,634,560, Metal 2,560,365,056; KV 92,372,992; cache/staging host 901,120, Metal 1,072,406,528; compute host 719,552, Metal 8,795,520. Eleven allocations completed (2,230,303,424 B held); child sampled footprint peak 2,374,650,304 B. Host available estimate 8,306,540,544 B initially, minimum accepted sample 6,956,548,096 B; swap zero; guard stopped the next sample (`native_host_pressure_or_headroom`), ledger empty, post-release availability 7,595,966,464 B. Not full replay or inference PASS. The triggering sample was not retained because the old reporter checked before recording. Do not infer native pressure state from this refusal.

Read-only native pressure snapshots via XNU `kern.memorystatus_vm_pressure_level` (dispatch flags 1/2/4, unavailable on unsupported reads) now accompany derived pressure in the rehearsal. Capture the triggering sample before refusal and optional VM counters before/at stop/after. Native normal never overrides the current derived guard; observed warning/critical also stops the rehearsal. Source-only diagnostic change; same native artifact can be used after exact source validation and separately reviewed runner pin. No change to production admission or model bytes.

## Shadow admission window (no production policy change)

Physical replay [47543932655](https://github.com/daniele21/local-runner-infra/actions/runs/47543932655) refused before spawning the child: availability estimate 8,945,664,000 B, derived normal, native warning (2), swap 0, compressor 873,188 pages at 16,384 B/page. This proves disagreement on that observation, not that either normal/warning alone predicts a safe model load. The canonical macOS observer now retains independent native pressure and compressor/pageout/swapout counters from a single vm_stat read plus the kernel flag. `ResourceManager.preview_memory_window` evaluates a short observed window against the same ledger and existing admission calculation, selects at most a 256 MiB diagnostic recommendation, and never authorizes or reserves anything. Missing/reset counters, warning/critical, derived pressure, new paging/swap and growing compression defer the recommendation. Existing swap occupancy is not new paging or free memory. No runtime-size discount or change of production thresholds; child footprint remains separately guarded by the physical supervisor. Use a fixed read-only window before repeating the already-reviewed rehearsal; no artificial memory pressure, killing unrelated processes, purge, model re-download or automatic eviction. Source and hardware validation remain independent.

The physical replay now collects three fresh observations one second apart before allocating. It retains the full shadow comparison for 64/128/256 MiB. Only a stable, complete window whose canonical preview admits the already-reviewed 256 MiB step can proceed to ordinary metadata reservation and native replay. A smaller recommendation is a future design input, not a change to the fixed native grant protocol. A missing native pressure sample during replay also stops it. No model payload download or mutation; no new native artifact is needed.

## Owner-approved warning replay experiment

Repeated [v3 attempt 2](https://github.com/daniele21/local-runner-infra/actions/runs/47544912429/attempts/2) refused on stable native warning, no allocation, swap/pageout unchanged, compressor physical 14,116,339,712 B. Operator explicitly requested observing recovery under load rather than treating warning as a physical failure. Separate CLI `--warning-trial`, never selected by serving. Same exact native no_alloc replay executable and verified local manifest, 256 MiB maximum grants, 5 GiB native allocation cap and 768 MiB metadata allowance. Ordinary production preflight is retained in the report. Require three complete samples with no pre-existing paging episode and at most 512 MiB estimated availability contraction. A private transient-only ledger specializes the canonical host floor to 4 GiB (or higher configured headroom) and permits measured native normal/warning plus derived normal/elevated. Configured budget, pending 1.5x estimate, device reserve, footprint checks, timeouts and release remain. Critical/unknown pressure, below-floor availability, invalid/reset counters, >128 MiB swap/pageout/swapout growth or >512 MiB physical compressor growth from baseline stop the trial. These are experimental abort limits, not qualified safety bounds. Preserve actual measurements and refusal, no inferred reclaimable capacity, production threshold change, model download/full load/inference or automatic eviction. No attempt to force past native allocation failure. User-approved shared-host exploration, not release evidence.

## Stabilization-based warning experiment

[v4 physical run 47549858331](https://github.com/daniele21/local-runner-infra/actions/runs/47549858331) admitted metadata and 349,634,560 B of host buffers; peak sampled footprint 493,585,560 B. Native warning and derived normal throughout; available estimate 8,581,480,448 -> 8,282,030,080 B at stop -> 8,714,731,520 B after release, swap zero, pageouts +32,768 B. Compressor growth 560,300,032 B triggered the cumulative 512 MiB cap; no allocation failure. Ledger empty. The next explicit warning trial replaces that cumulative compressor cap with a bounded settling window after metadata and every committed buffer, retaining all other hard guards. Three one-second-spaced observations in a tail of at most six samples must show <=64 MiB compressor growth, <=128 MiB availability loss, <=1 MiB pageout/swapout or swap-occupancy growth; otherwise stop before the next grant. Preflight still refuses preexisting paging and fast contraction or compressor growth >128 MiB. No cap increase on native payload, per-grant size, device headroom, total paging, process footprint or elapsed time. The thresholds are experimental criteria, not validated safe bounds; no admission credit, model payload load, inference or production changes.

## Co-resident rehearsal PASS; actual loader next

[47551526945](https://github.com/daniele21/local-runner-infra/actions/runs/47551526945), local-mac-mini-3, source `c181a1f1afe4c89fdc62bd878bc699e447b7d539`, native artifact 15939821144: all 20 grants plus metadata stabilized, 4,085,195,328 B held, 4,204,187,368 B peak sampled child footprint, minimum available 5,751,898,112 B, zero swap growth, pageouts +81,920 B, native warning throughout, ledger empty and explicit release. Availability 8,263,712,768 B before and 6,606,536,704 B after; compression remained elevated after release. Single shared-host rehearsal, not proof of actual model load, cache activity or production admission.

The next separate executable instruments real GGML buffer allocation and mmap-buffer registration in the pinned file-only model loader, disables speculative mmap prefetch only in this diagnostic build and constructs the actual context (1024, batch32/ubatch8, one sequence, 1 GiB expert cache). The supervisor must grant actual allocation sizes, not pretend all native allocations can be split into 256 MiB. Maximum individual request 1,280 MiB, cumulative requests 5 GiB, maximum 512 requests, 768 MiB initial metadata allowance, phase/footprint checks, critical/paging/floor aborts. Existing mapped and host allocations outside instrumented calls require sampled guards; custom allocation paths refuse. Exact local model receipt and separately reviewed artifact, private transient-only reservations, no generation/server/download or production residency discount. No full-load execution until the native and supervisor protocols pass hosted validation and a dedicated reviewed physical request is accepted.

First actual-loader request [47562410708](https://github.com/daniele21/local-runner-infra/actions/runs/47562410708), source `faefdd3e5a5763324368bf558fe9da8c4f29b454`, artifact 15947391696: verified both existing shards; refused before preflight or child spawn (`live_host_guard_required`). Root cause in supervisor: boolean truthiness rejected the automatic `None` setting, although the canonical resource policy enables the host guard by default on Darwin. Correct the explicit-disable check to match the existing replay; retain live observer, warning trial limits and all actual-load gates. Regression covers unset/enabled/disabled policy. No actual model load, memory or inference evidence in this run. Same native executable; source-only correction requires exact supervisor tests and reviewed runner repin before reuse.

Second actual-loader request [47569698705](https://github.com/daniele21/local-runner-infra/actions/runs/47569698705) verified the local bundle and automatic host guard, then refused before spawn on preexisting paging: 458,752 B pageout increase in the first interval, no increase in the second, zero swap/swapout growth, native warning, estimated available 7,518,273,536 B at end. No physical load evidence. The revised shared experimental preflight retains the original baseline across 3–6 observations, allows up to 4 MiB total pageout/swapout counter growth and 1 MiB peak swap occupancy growth, requires <=1 MiB growth in the last three samples and no two consecutive growth intervals for either counter or swap. The same tail compressor/availability limits used in active stabilization apply. Only a settling refusal extends the observation; critical/unknown, counter resets, hard budget breaches or fast contraction do not. Active trial 128 MiB cumulative paging cap, 4 GiB floor, actual allocation/footprint/device/timeout limits unchanged; no production change or inference. These are exploratory thresholds, not representative safety qualification.

Third actual-loader request [47574928087](https://github.com/daniele21/local-runner-infra/actions/runs/47574928087) passed preflight, metadata and two real mappings (349,634,560 + 348,852,736 B), both stabilized, no paging/swap growth, minimum available 6,747,357,184 B, sampled peak footprint 135,414,600 B, ledger empty. Third allocation requested 1,671,168,000 B and was refused by the fixed 1,280 MiB per-request cap before native allocation; this is not physical allocation failure. Owner explicitly approved larger indivisible requests to observe the real loader. Increase only the native/supervisor per-request ceiling to 2 GiB (including existing bounded padding in the ledger), retain 5 GiB cumulative request limit, 768 MiB metadata allowance, pending 1.5x growth estimate, 4 GiB floor or higher configured reserve, device headroom, footprint, paging and stabilization guards. Large requests are still not guaranteed admission. Record pending requests on supervisor refusal; artifact schema binds both caps. Hosted native cap fixture requests the measured mapping and 2 GiB without allocating those sizes, and proves cumulative refusal. No production or inference authorization.
