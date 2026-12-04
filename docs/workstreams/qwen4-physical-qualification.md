# Qwen4 out-of-core: physical qualification on the Mac runner

Status: physical model load blocked. This runbook does not grant admission, change a runner allowlist, or turn diagnostic estimates into a runtime memory discount.

## Evidence at the handoff

- [Candidate #304](https://github.com/daniele21/korgis/pull/304): `45e26d6cfe6f89d98b946ae6b02c774a487ba492`; pin the candidate, hosted build receipt and exact model shard manifest in every follow-up.
- [Physical Metal smoke](https://github.com/daniele21/local-runner-infra/actions/runs/47435956797): routed synthetic arithmetic passed. No full model or generation.
- [M4–M6](https://github.com/daniele21/local-runner-infra/actions/runs/47443078352): metadata-only model buffer fell from 34,579,694,080 to 2,909,999,616 bytes. The diagnostic reported `mandatory_bounds_unavailable` and `load_authorized: false`. These values are not RSS or physical memory bounds.
- The previous routing for this exact artifact permits metadata diagnostics only. A workflow with reviewed scope for physical component probes and, separately, a managed load is required. Do not edit the existing request to turn on payload loading or inference.

## Gate A: physical memory evidence, not a full-model attempt

1. Keep the runner exclusive for the measurement and take pre-run samples of available memory, pressure and swap. Keep the host and Metal guards enabled; stop on missing telemetry or non-normal pressure. Verify the exact candidate and shard identity before any allocation or model read.
2. In bounded, isolated, reviewed probes, measure static tensors, PLE working rows, KV/state, compute, host maps/scales, I/O staging, page-cache contribution and runtime overhead for the same configuration. Prefault only within each probe's explicit cap. Also track the configured limit for expert cache plus staging. Record which measurements overlap so they cannot be summed twice. Keep output diagnostic-only if any mandatory bound is missing or not conservative for that configuration.
3. Re-evaluate the ordinary Resource Manager admission with the qualified envelope and current host/Metal limits. Keep the report on refusal. A successful component probe alone does not permit loading.

## Gate B: one managed cold load, then a short generation

Only after a reviewed, exact-artifact workflow and ordinary managed admission permit it: use a single text sequence, 1,024-token context, at most 1 GiB expert cache, and verified existing shards. Keep the service isolated, no ingress, no model download, and no global cache flushing. Verify actual placement and capture the runtime's canary proof before interpreting results. Run a fixed prompt for no more than 64 generated tokens, then unload and verify child/process cleanup. Sample pressure, available memory, swap, backend physical footprint and I/O from before load through unload. Fail closed on elevated pressure, unavailable observations, exceeded budgets, or abnormal swap growth; keep the existing diagnostic guardrails of 2 GiB minimum headroom and 128 MiB maximum swap growth as additional initial stop conditions, not as permission to run.

## Gate C: baseline comparison

After a successful canary, compare baseline and candidate under normal admission on the same host, shards, prompt, context, token count and background load. Record cold and warm runs separately: effective placement, time to load, first-token latency, decode rate, sampled peak footprint, swap delta, read volume and post-unload health. The historical 9.39 token/s run is a functional reference only; it used different admission conditions and had no immediate pre-load swap baseline. Do not claim a memory or speed gain from that run alone.
