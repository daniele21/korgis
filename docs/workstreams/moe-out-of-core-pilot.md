# MoE out-of-core pilot

Status: active
Last reviewed: 2026-12-02
Owner: Korgis runtime admission and llama-server adapter
Read when: preparing experimental MoE SSD streaming or a calibrated memory envelope

## Outcome and boundaries

Allow developers on constrained Apple Silicon to evaluate a larger MoE model
without weakening resource admission. Success is a measurable RAM benefit,
acceptable latency for the target workload and safe lifecycle, or a documented
decision not to enable the capability. User chooses a model; no silent model
substitution or inference engine rewrite. Dense/diffusion generalization is
out of scope. Native kernels/cache/prefetch belong to the backend; external
endpoint comparisons belong to Experiments, not Korgis.

Existing #254/#256 and [issue #255](https://github.com/daniele21/korgis/issues/255)
establish the experimental contract. Upstream llama.cpp #25294 is open;
the reviewed binary/source and exact single-file GGUF must be pinned.
Upstream Metal evidence is for a fitting OLMoE; >RAM evidence is CUDA, not Mac.

## Work graph

| ID | Outcome | Owns/writes | Depends on | Parallel | State |
| --- | --- | --- | --- | --- | --- |
| MOE-1 | Exact-identity, conservative budgeted preflight | moe_stream_preflight, tests, configuration reference | #254/#256 | yes | DONE |
| MOE-2 | Reviewed experimental binary and fitting MoE artifact | compatibility, hosted CLI build, pilot inputs and runner evidence | explicit provenance | yes | ACTIVE |
| MOE-3 | Bounded real Mac mmap vs streaming A/B and lifecycle | device evidence / runner | MOE-1, MOE-2 | no | BLOCKED |
| MOE-4a | Metadata-only OLMoE tensor inventory and cache scenarios | moe_gguf_inventory and tests | pinned source | yes | DONE |
| MOE-4 | Evidence-bound resident component budget and admission | memory_envelope, runtime/resource tests and identity | MOE-3, MOE-4a | no | BLOCKED |
| MOE-5 | Larger model and multi-runtime validation | real device evidence / release | MOE-4 | no | BLOCKED |

## Current executable slice

MOE-1 integrated in [PR #294](https://github.com/daniele21/korgis/pull/294),
validated at `2a1e7f1` with STRONG CI, merged as `15e3cce` on dev.
It uses the existing ResourceManager preview on a standalone frozen host
snapshot; separate disk size and configured cache/overheads in the report.
No disk discount, model loading, downloads or native memory safety claim.
Test binary/model mismatch, partial budget, canonical headroom and configured
limit refusal, privacy and non-authorization. Existing ordinary admission
and default mode remain unchanged.

MOE-2: source inspection found that the pinned fork exposes --mmap/--no-mmap
and --no-direct-io but not --load-mode. The explicit experimental compatibility
profile maps those exact native flags and checks the actual CLI. The initial hosted
[Metal build and CLI smoke](https://github.com/daniele21/korgis/actions/runs/46991733842)
passed at `517fecd`, without model execution. This is historical tooling
proof; changed candidates require applicable exact-head checks. Verify the
local model and binary digests before running. Neither artifact has been acquired on the Mac. No upstream checkout/build
or unreviewed code execution on the shared Mac through the main-only route.

MOE-4a integrated via [#297](https://github.com/daniele21/korgis/pull/297),
STRONG at `32b27ef`, merged on dev as `981d422`. Metadata-only
serialized tensor and cache slot arithmetic, OLMoE v3 single-file only.
No verified artifact digest, KV/compute estimate or reduction in admission.
Central read-only inventory proposal [local-runner-infra #340](https://github.com/daniele21/local-runner-infra/pull/340)
requires separate owner review and main request; no fork execution.

## First pilot candidate (public identity, not local verification)

- Backend candidate: [llama.cpp PR #25294](https://github.com/ggml-org/llama.cpp/pull/25294),
  head `1248fd8fa8cfebaece5ea992e4d951c1e18bb9d5`, fork
  `freedomljc/llama.cpp`. Review source and attest the actual build digest;
  do not execute an unreviewed fork on the shared runner.
- Model: official Ai2 [OLMoE-1B-7B-0924-Instruct GGUF](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF),
  Apache-2.0, revision `02ab6ea6894a8418eb14f6d8ee1bfb08bd298080`,
  file `olmoe-1b-7b-0924-instruct-q4_k_m.gguf` (~4.21 GB).
  Published SHA-256 `8c310f1435a1222338fd2d3d974975be9cd908180b644bab0c2a94da1ac32f3f`.
  This is the chosen candidate for the pilot, not proof of local availability,
  exact upstream test-artifact parity or Mac fit.

## Integration and release

PRODUCT_FEATURE; ITERATION until candidate validation; STRONG expected for
resource/native changes (repository selector is authoritative); deterministic
gates REMOTE_AUTOMATED when local execution unavailable. REAL_ENVIRONMENT
required for streaming memory calibration. Start with one context, one
runtime, no direct I/O on macOS, fixed context/ubatch/thread/GPU settings,
prompt cache and fit adjustments disabled, fixed seed/prompt. Compare
mmap with 1 GiB and 2 GiB cache test points (not capacity guarantees);
repeat matched cold/warm conditions without OS-wide purges. Stop on
refusal, elevated pressure, unexpected exit or failed cleanup. Record pressure, swap deltas, RSS, I/O/cache metrics where supported,
TTFT/prefill/decode and cleanup; missing native counters remain unavailable.
Safe refusal is valid. Only after empirical
evidence consider calibrated reduced resident accounting. No release without
FULL and applicable representative evidence. Preserve current main/dev
divergence; do not promote merely to run a pilot.

Resume: base dev 981d422; issue #255 is the device acceptance tracker.
Existing central CI has a deterministic local-test entrypoint but no
qualified MoE task; source-owned runner requires reviewed main ancestry.
No model or compatible experimental binary has been verified on the Mac.
