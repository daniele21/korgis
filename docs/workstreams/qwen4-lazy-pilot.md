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


## Earlier evidence and policy

[Earlier official fit, placement and functional baseline](../qwen4-native-buffer-calibration.md#earlier-fit-and-placement-evidence) retains detailed evidence. Historical generation: 9.388 t/s, 64 tokens, 32.635 s load, host guard disabled, no swap baseline or valid peak. Functional only. No credit for lazy/mmap estimates. Use corrected backend child PID; do not compare watchdog-attributed values.

## DwarfStar convergence

[ds4 b3f5018](https://github.com/antirez/ds4/tree/b3f50180ec2c7324892be1f50bc83555ccb8d5e7): selected reads, bounded staging and overlap. Extend v1.1.1's existing shared cache banks; do not transplant the older fork's per-layer cache or global mmap disable. Preserve PLE/routing/scales/reduction; reject host fallback/CPU-share.
Q4-5a: reader, PLE and CPU GGML PASS. Q4-5b: offsets/FDs, LRU banks, synced upload; distinct build identity. Strict: one device/sequence, no host fallback, bounded banks, cold routed ranges. `KORGIS_QWEN_ADAPTIVE_PREFILL=1` enables up to 32 tokens (default 8), limited by weakest bank before KV/graph allocation. `KORGIS_QWEN_FILE_ONLY=1`: metadata-only expert buffers, no payload load, unmap exclusive interiors, reject original graph weights. `KORGIS_QWEN_PLE_PREAD=1` gathers compact original-type PLE rows with existing scale; lazy mapping retained. Host staging/input each <=32 MiB. `KORGIS_QWEN_IO_PIPELINE=1`: coalesced reads, 1/2/4 workers (`KORGIS_QWEN_IO_WORKERS`), ordered uploads, <=64 MiB staging, I/O stats. Serial retained. No admission credit. Wave CPU oracle PASS. `KORGIS_QWEN_COMPACT_PREFILL=1` + adaptive: at most two waves, separate slot maps, same banks, sync before reuse, fail closed. Physical full graph pending. `KORGIS_QWEN_WAVE_LOOKAHEAD=1` + compact/pipeline: selected contiguous miss range, <=16 MiB within 64 MiB staging; pread during wave 0, join before upload, reuse bytes. no_alloc counts staging.

## Candidate preflight

[Physical smoke 47435956797](https://github.com/daniele21/local-runner-infra/actions/runs/47435956797): a5ee1a0 F32 routed PASS, CPU PLE PASS, cleanup PASS; full inference untested. Admission REJECT (33.77 GiB partial floor).

[Mac fit 47441054682](https://github.com/daniele21/local-runner-infra/actions/runs/47441054682): 795603c, 3 no_alloc runs PASS; 1024/4096 ctx KV 92,372,992/171,016,192 B, compute 9,496,640/14,999,584 B; 1/2 GiB cache+staging 1,073,307,648/2,145,714,176 B. Metal recommended 26,800,603,136 B; swap unchanged. No physical bounds or discount.

New opt-in `KORGIS_QWEN_PLE_FILE_ONLY=1` requires expert file-only + PLE pread; table metadata-only, original graph weights rejected. Candidate fit `--file-only` constructs compact graph without allocating payloads. Compare estimates on Mac; physical load still blocked.


## Physical checkpoint — 2026-12-05

Host ramp [47533207082](https://github.com/daniele21/local-runner-infra/actions/runs/47533207082): 2 GiB real static bytes, normal derived pressure, zero swap growth. Native suite [47534591059](https://github.com/daniele21/local-runner-infra/actions/runs/47534591059): seven PASS on physical Metal, including static, PLE and selected expert byte roundtrips. Full-model preview REJECT at 36,258,328,864 B partial floor. Exact identities, observations and limits are in [native calibration](../qwen4-native-buffer-calibration.md#physical-checkpoint--2026-12-05). No serving discount. Next: model-shaped simultaneous component allocations under ordinary incremental admission; then actual managed load if qualified. Q4-3/Q4-4/Q4-5c/Q4-5d blocked; #286 still blocks FULL.

## HTTP candidate checkpoint — 2026-12-07

The isolated server build now includes the zero-output graph correction
validated in Experiments. File-only causal microbatches preserve all final
layer state updates and skip the unused output head. The Korgis serving
candidate has its own patched source and binary identity.

On the M6 32 GiB Mac, the Metal build passed its synthetic checks. Both GGUF
shards matched the pinned manifest using a run-owned receipt. The empty
loopback router returned HTTP 200 on health and model listing, then released
its listener. That transport check loaded no model. The same candidate's
file-only no-allocation probe at context 4,096 and cache 1 GiB described the
compact graph. Canonical serving admission still refused its 33.77 GiB
partial floor. No Qwen4 HTTP completion or MCB result exists from this check.

The next discriminating test is allocation accounting on the actual HTTP
worker, using staged reservations for the file-only profile and continuous
host/swap observation through release. Use the resulting effective runtime
identity for a distinct MCB smoke profile.

## Supervised HTTP and MCB canary — 2026-12-07

An opt-in loopback worker with native grant hooks now exercises the
file-only profile at context 4,096, batch 32, microbatch 8, one sequence,
1 GiB expert cache and two I/O workers. The supervisor uses the ordinary
ResourceManager for transient grants, samples the host during the request
and releases the ledger after the worker exits. The normal serving
admission and resident envelope are unchanged.

Physical M6 32 GiB evidence used the already-local verified GGUF bundle
and the Metal build from `f34b172`. The fixed HTTP request returned the
expected JSON with HTTP 200 in 5.74 seconds. A separate MCB external
endpoint canary completed repository case `so2-flat-09`
(`ee47a76b-a367-4ebe-8e31-44a0feb35657`) in 17.38 seconds with exact
match and schema validity both 1.0, zero observed swap growth, clean
worker exit, occupied port released and empty reservation ledger.
The controlled one-case profile is distinct from the MCB smoke tier.
Managed product activation and the full structured-output smoke remain open.

## Bounded interactive loopback session

The supervised HTTP probe also accepts `--listen-seconds`, `--port` and
`--curl-config`. Use the same verified candidate and GGUF receipt as the
one-request probe. A session binds to loopback with one slot and the same
native allocation grants and host guard. The default port is 1236;
the session can last at most 1,800 seconds. The owner-only curl config
appears only after HTTP readiness and is removed after shutdown.
Ctrl-C asks the supervisor to stop the worker and release the ledger.
The one-request probe remains the default explicit confirmation mode.

The physical M6 smoke sent two authenticated completions with an idle
interval between them. The unauthenticated completion returned 401.
Both authenticated responses matched the expected answers. Ctrl-C closed
the listener, removed the credentials and emptied the reservation ledger.
No swap growth was observed. This is a local interactive diagnostic.
Managed product serving and the full MCB smoke are separate checkpoints.

## Supervised session through the Korgis CLI

Select the experimental session explicitly from `serve`. Korgis resolves the
model from its local registry and reuses a matching bundle receipt. A missing
or invalid receipt triggers an uncached verification of both local shards.

```bash
uv run --frozen local-llm serve \
  --model qwen4-35b-a3b-ud-q4km --no-download \
  --qwen4-supervised-candidate "$candidate" \
  --qwen4-build "$build_commit" "$build_tree" \
  --qwen4-listen-seconds 600 --port 1236
```

Use the commit and tree of the verified native build. After readiness, the CLI
prints the loopback URL and a curl command for `/v1/models`. Send
`qwen4-35b-a3b-ud-q4km` in the OpenAI request's `model` field.

If the initial host window detects compressor growth or paging, the CLI gives
the host up to 40 seconds to produce a quiet window before starting a worker.
Each window uses the existing admission criteria. The live guard still runs
throughout the session. Managed residency and the admin API remain separate
from this experimental CLI mode.


After the bounded interactive listener becomes ready, its derived-pressure
cutoff is 10% available memory. Startup and admission use the standard
policy. The session still refuses native pressure warnings, insufficient
configured headroom (at least 4 GiB), excessive swap growth and footprint
overruns. The report retains the standard derived pressure as telemetry
and lists the active cutoff in the session profile.
