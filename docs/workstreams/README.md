# Active workstreams

This directory contains only substantial active work that needs explicit dependency, ownership and state coordination.

Use the `repo-template-sw` lifecycle:

- one workstream file owns both plan and progress;
- use only `READY`, `ACTIVE`, `BLOCKED`, `DONE` for executable slices;
- parallel work must have explicit non-conflicting write boundaries or a defined integration point;
- durable behavior belongs in owning docs/tests, not permanently in workstream plans;
- when acceptance is satisfied, transfer durable truth, update `docs/current-state.md`, and delete the completed workstream by default.

Do not create separate plan/progress/status files for the same workstream. Git history owns implementation history.

## Active

- [Qwen Image 2.1 Local Generation](qwen-image-2-1.md) — first-class local image-generation capability, Diffusers runtime, API integration and validation.
- [Qwen Image 2.1 Turbo GGUF](qwen-image-2-1-turbo.md) — pinned Turbo bundle, exact native sigma schedule, Korgis E2E validation.
- [llama.cpp v1.0.0 Integration](llama-cpp-v1-integration.md) — verified managed llama-server upgrade, optional FP8/MoE capabilities, lifecycle and Apple Silicon evidence.

- [MoE Out-of-Core Pilot](moe-out-of-core-pilot.md) — pinned experimental MoE expert streaming, conservative capacity preview and real-device calibration.

- [Qwen4 Lazy Tensor Pilot](qwen4-lazy-pilot.md) — official backend, multi-shard GGUF and evidence-bound lazy memory accounting.

- [DwarfStar Qwen4 Backend](dwarfstar-qwen4-backend.md) — pinned original specialist runtime, artifact compatibility, controlled resource admission and physical qualification.
