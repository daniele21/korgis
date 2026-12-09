# DwarfStar Qwen4 integration — candidate

Use the original MIT-licensed DwarfStar runtime, not a port or fork of its
Metal kernels. Pinned upstream: [807d81a](https://github.com/antirez/ds4/tree/807d81acad0eef16bf07fd2b15bc2c502b68e5e3).
Upstream [license](https://github.com/antirez/ds4/blob/807d81acad0eef16bf07fd2b15bc2c502b68e5e3/LICENSE)
and component notices remain with the upstream checkout.

Korgis owns process lifecycle, private loopback routing, admission, identity
and requests. DwarfStar owns model execution, native kernels, SSD cache,
PLE, chunked prefill and optional MTP. No default model/backend changes.
Initial adapter is single-session text only. No disk KV cache, trace, tools,
structured output, vision or remote media. No model download.

Read-only local check (before building or running):
```sh
python3 -m local_llm_server.dwarfstar_backend /absolute/path/to/first.gguf
```
The strict metadata screen accepts the documented 35B routed Q4_K/BF16
single-file layout or BF16 single/three-shard layout. It does not establish
all native loader requirements or quality. The existing Unsloth two-shard
UD-Q4_K_M file is outside this initial documented subset. Inspect actual
metadata before deciding whether upstream supports an extension; do not
requantize or download automatically.

Build from a fresh clean local upstream checkout at the exact revision:
```sh
bash scripts/build_dwarfstar_candidate.sh /absolute/path/to/ds4
```
Use an explicit external model registry entry with backend `dwarfstar`,
local path, one session, text-only modalities, and operator-verified
artifact receipt (existing verify-artifact command). Configure
`LOCAL_LLM_DWARFSTAR_ROOT`, `LOCAL_LLM_DWARFSTAR_BINARY_SHA256`,
optional `LOCAL_LLM_DWARFSTAR_CACHE_GIB`,
`LOCAL_LLM_DWARFSTAR_PREFILL_CHUNK`, `LOCAL_LLM_DWARFSTAR_MTP`
(default false). No inherited DS4 flags. Private port defaults to 8094.
No automatic activation. Require standard host-protected admission with
full artifact bytes plus explicitly configured positive backend/context/
safety components; reject replacement total estimates. Consequently
a 60.86 GiB artifact will not be admitted on the 32 GiB Mac today.
This is intentional, pending representative-device streaming memory
qualification. Do not disable the guard or reuse the disk-backed image
profile. The next step is a bounded physical native sizing/quality
campaign on an eligible local artifact, then reviewed memory accounting
and parity/throughput checks in Experiments. No release authorization.

## Workstream

| Slice | Status | Evidence/next action |
| --- | --- | --- |
| Original upstream adapter | ACTIVE | Draft PR and focused hosted checks |
| Existing GGUF metadata | READY | Inspect local artifact, no payload reads |
| Native upstream build | ACTIVE | Hosted Apple Silicon compile, no model |
| Physical SSD streaming and MTP | BLOCKED | Eligible artifact and reviewed capacity evidence |
| Product release | BLOCKED | Full native/API integration and device qualification |
