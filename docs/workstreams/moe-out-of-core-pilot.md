# MoE out-of-core pilot

Status: active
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
| MOE-1 | Exact-identity, conservative budgeted preflight | moe_stream_preflight, tests, configuration reference | #254/#256 | yes | ACTIVE |
| MOE-2 | Reviewed experimental binary and fitting MoE artifact | pilot inputs and runner evidence | explicit provenance | yes | READY |
| MOE-3 | Bounded real Mac mmap vs streaming A/B and lifecycle | device evidence / runner | MOE-1, MOE-2 | no | BLOCKED |
| MOE-4 | Evidence-bound resident component budget and admission | memory_envelope, runtime/resource tests and identity | MOE-3 | no | BLOCKED |
| MOE-5 | Larger model and multi-runtime validation | real device evidence / release | MOE-4 | no | BLOCKED |

## Current executable slice

MOE-1: use the existing ResourceManager preview on a standalone frozen host
snapshot; separate disk size and configured cache/overheads in the report.
No disk discount, model loading, downloads or native memory safety claim.
Test binary/model mismatch, partial budget, canonical headroom and configured
limit refusal, privacy and non-authorization. Existing ordinary admission
and default mode remain unchanged.

MOE-2: identify a reviewed source build supporting the exact streaming flags;
verify GGUF identity and choose a fitting single-file MoE (OLMoE Q4_K_M is a
candidate, not a selected or verified artifact). No upstream checkout/build
or unreviewed code execution on the shared Mac through the main-only route.

## Integration and release

PRODUCT_FEATURE; ITERATION until candidate validation; STRONG expected for
resource/native changes (repository selector is authoritative); deterministic
gates REMOTE_AUTOMATED when local execution unavailable. REAL_ENVIRONMENT
required for streaming memory calibration. Start with one context, one
runtime, no direct-I/O assumption on macOS, bounded tokens/cache, matched
settings; record pressure, swap deltas, RSS, I/O/cache metrics where supported,
TTFT/prefill/decode and cleanup. Safe refusal is valid. Only after empirical
evidence consider calibrated reduced resident accounting. No release without
FULL and applicable representative evidence. Preserve current main/dev
divergence; do not promote merely to run a pilot.

Resume: base dev 61f3a15; issue #255 is the device acceptance tracker.
Existing central CI has a deterministic local-test entrypoint but no
qualified MoE task; source-owned runner requires reviewed main ancestry.
No model or compatible experimental binary has been verified on the Mac.
