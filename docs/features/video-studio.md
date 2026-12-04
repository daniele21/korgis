# Video Studio (initial external-runtime integration)

Open /video in Korgis. This experimental surface uses a dedicated local sd-server
rather than the Korgis resident image engine. Start sd-server with the LTX-2.5
Distilled Q4, matching Gemma4-with-projection and both VAEs, then set
KORGIS_VIDEO_STUDIO_PORT=8095 in the Korgis process environment.

Recommended initial runtime flags: --backend metal --offload-to-cpu
--params-backend diffusion=disk,te=disk,vae=cpu --max-vram 22
--disable-prefetch --vae-tiling --temporal-tiling --listen-ip 127.0.0.1
--listen-port 8095. Do not run competing heavyweight models. The adapter
does not manage runtime admission or verify the actual loaded checkpoint,
memory strategy or audio stream. Use a dedicated, trusted localhost server.

The UI offers text/image-to-video, aligned frame counts, constrained
resolution/duration, fixed distilled schedule, seed, native async queue and
cancellation, elapsed time, optional native sampling counters and system
observations. The native job owns execution; leaving the page does not cancel it.
On polling a completed job, Korgis saves its WebM and metadata to
~/.local-llm/video-studio (override KORGIS_VIDEO_STUDIO_DIR).
This is private local history including starting image data. Completed artifacts
are available after refresh or restart. Until observed, a native result may
expire or be lost if the native server restarts; continuous collection is not
implemented yet. No fake ETA, GPU metrics or SSD reads are displayed.

Keep the Korgis server loopback-only when enabling this experimental adapter.
Native cancellation is asynchronous. Settings reuse for image-conditioned jobs
requires selecting the starting frame again. The initial limits are deliberately
conservative, not benchmark-derived. Audio and model-specific compatibility
must be validated on the actual native build.

Next: managed runtime and shared admission, durable background reconciliation,
job-scoped resource telemetry, model registry integration, A/B comparison and
native hardware qualification.

## Adaptive startup and VAE tuning

Start the dedicated Apple Silicon runtime with `uv run python -m local_llm_server.video_runtime --profile automatic --sd-server-bin "$SD_BIN"`. Set LOCAL_LLM_SD_SERVER_BIN if the binary is not on PATH. The launcher checks all four local artifacts, reads host memory, chooses up to 22 GiB minus observed headroom, and delegates automatic placement to native auto-fit without explicit params or CPU-offload flags. Explicit profiles are performance (Metal diffusion/VAE, disk TE) and low-memory (disk diffusion/TE, CPU VAE weights). Use --print-command for inspection. Stop the existing sd-server before launch; the launcher refuses an explicit budget exceeding observed available memory minus headroom. It does not silently restart jobs or claim to own external processes.

Video Studio exposes the next-startup plan and a copyable launch command. Per-job decoder controls are applied to native JSON immediately: baseline spatial+temporal, temporal-only, full decode, or custom size/overlap. Native OOM fallback can override requested tiling. The actual effective placement and peak memory must be checked in native logs. No history-based optimization or dynamic between-phase eviction policy is implemented by Korgis itself yet.

## Managed runtime controls

Opt in with KORGIS_VIDEO_STUDIO_MANAGED=1 and LOCAL_LLM_SD_SERVER_BIN pointing to the existing native executable. Start Korgis on loopback with no resident heavy models, unload any models via Models & Runtimes before clicking Start runtime. Managed mode defaults to port 8095, overridden by KORGIS_VIDEO_STUDIO_PORT. The controls only launch a dedicated localhost process using the validated local model bundle; KORGIS_VIDEO_MODEL_DIR may override the bundle root. They never kill an external process or change a running profile. Stop is refused while tracked jobs are active. Do not send jobs directly to the owned native port; the queue guard covers Korgis-tracked jobs only. On normal Korgis shutdown the owned child is terminated. A hard crash can leave an external process to stop manually. Local logs and persisted artifacts stay in the video history directory. An app-lifespan collector polls jobs independently of the visible page. Native result expiry or abrupt interruption can still lose an unfinished artifact. The dedicated video process is not yet a registered shared resource reservation, so avoid loading other large models while it runs.

For video-only usage, the dedicated cold launcher avoids loading an LLM on startup: `uv run python -m local_llm_server.video_studio_server --port 1235 --native-port 8095`. It binds Korgis and sd-server to loopback, and enables managed video control. Set LOCAL_LLM_SD_SERVER_BIN once before launch. The recovery button marks unfinished jobs lost only while the managed runtime is stopped and no process is listening on its port; completed files are retained.

The macOS observer now reports compressor physical occupancy, logical uncompressed data and current swap occupancy. Available memory remains a conservative estimate from vm_stat (free/inactive/speculative), and already-realized compression savings must never be added to it. The startup plan includes these observations and warnings; no extra capacity is granted based on compression or swap. The npm inspector displays the counters separately, with unavailable values instead of zeros when unsupported.

Both Studio surfaces now offer **Start anyway**, requiring explicit confirmation. It bypasses only the normal observed-available-memory startup gate, fixes the plan to low-memory (disk diffusion/text encoder, CPU-backed VAE weights), an adaptive default up to 8 GiB (or an explicit UI-selected budget up to 22 GiB, still bounded by physical memory minus headroom) and disabled prefetch, and records the override in the startup plan. Minimum observed physical memory, exclusive runtime ownership, active-job and loopback protections remain. This is a best-effort attempt, not an OOM guarantee: save other work before using it. The regular Start runtime button retains normal admission.

A forced budget of 4 GiB was observed to fail LTX diffusion segment weight preparation despite reported Metal device availability. Forced mode now permits explicit workspace tuning while retaining disk weight placement. Start with 8 GiB and increase only if needed; native allocation success is not guaranteed.

## Shutdown ownership

The npm launcher uses uv only to resolve/prepare the environment, then starts the Python interpreter directly in a private POSIX process group. Native sd-server inherits that group. Ctrl+C/SIGTERM first requests graceful shutdown of the Python owner, which closes its native child before joining the job collector, then falls back to terminating the owned group if needed. No external runtime is terminated. On shutdown, active jobs may be interrupted; completed persisted artifacts remain. Abrupt termination of the entire supervisor (SIGKILL, power loss) is not covered by graceful shutdown.

## Performance Lab (npm)

Open Performance Lab, stop the managed runtime, choose a completed fixed-seed source job and configure up to twelve sequential trials. The initial matrix varies 8/12/16/22 GiB with identical tiling and prefetch off. Each trial starts a fresh native runtime, but OS file caches are not flushed. The collector persists suites, captures exclusive native log slices, records per-phase timings and sampled host available/compressed/swap memory and native RSS every ~5s. It stops on the first failure; manual generation/runtime mutations are blocked during a suite. Cancellation requests native cancellation and stops the suite. A process restart marks a suite interrupted rather than resuming it. Older jobs without telemetry remain selectable; comparisons against them have no native speedup unless the original report exists. JSON and attributed log downloads are available; physical SSD I/O, GPU utilization, energy, exact peaks and phase-aware residency are not inferred. Do not send jobs directly to sd-server while using this managed benchmark.

GPU utilization is optionally sampled from the AGXAccelerator IORegistry driver PerformanceStatistics / Device Utilization % field. This is an experimental system-wide counter; unsupported or ambiguous results stay unavailable. Swap in/out deltas and sample-to-sample rates come from cumulative vm_stat counters multiplied by the reported page size. They are host-wide VM activity, not total physical disk reads/writes. The JSON report includes the raw sample timeline; the table shows sampled mean GPU and swap-out delta.

Completed/failed job records can be exported as a ZIP with job.json, video.webm and the attributed runtime.log when available. Starting images may be included in the private job.json, so inspect the ZIP before sharing. For a previous completed job with a separately saved matching native log, stop Studio and run `uv run python -m local_llm_server.video_performance --import-job JOB_ID --log /path/to/runtime.log`. Import requires one completed generation, matching dimensions and duration consistent with native start/end timestamps. This is operator-confirmed attribution, not proof of identity. Historical resource samples remain unavailable.

## Task-first Studio UX

The npm workspace separates Create and Library; Performance Lab opens a focused dialog with preset experiments and an optional editable matrix. Runtime settings, explicit low-memory override, diagnostics and decoder settings are progressively disclosed. Output presets hide custom dimensions until selected. Settings distinguish next startup from the applied plan; memory profile preferences persist in this browser. Live job phases are inferred only from newly read, exclusive native log markers; if attribution is unavailable the UI explicitly reports that, and never shows an invented ETA. The legacy Python `/video` route redirects to the npm workspace when the npm launcher supplies its loopback UI port; standalone Python remains compatible. Existing jobs and artifacts are not migrated or deleted.

## Metal-first trials

The existing Prioritize speed profile requests Metal-resident diffusion/VAE with disk-backed text encoder. Use normal admission (not Start anyway, which switches to streaming). At 22 GiB, the standard planner requires 26 GiB estimated available memory. Two independent opt-in kernel controls are available under Advanced memory controls: extended Flash Attention (`--flash-attn auto,diffusion=on`) and direct VAE convolution (`--conv-direct auto,vae=on`). The default `--flash-attn off,diffusion=on` is equivalent to the previous legacy `--diffusion-fa`. Both options are persisted in the startup/job plan and benchmark cases. Native kernel support and quality/speed on Metal are not guaranteed. Performance Lab includes placement and kernel comparisons; forced admission is disabled for these presets. The pinned b43af40 native backend documents these flags. No change to native phase eviction is claimed.

The npm Start anyway confirmation now forwards the selected experimental kernel options while still forcing disk-backed diffusion/encoder, CPU-backed VAE weights and prefetch off. Requested kernel settings are visible in the runtime summary and stored with every job. This does not imply actual kernel support or bypass any additional physical-memory limit.

## Out-of-core convergence: first diagnostic slice

Video Studio reuses the existing `MemoryEnvelope`/`MemoryComponent` contract, not a second ResourceManager. `tensor_inventory.py` generalizes the bounded GGUF header-reader technique from `dev@981d422` to GGUF v3 and SafeTensors; it reads metadata, not model payloads. MoE routing remains backend-specific and the MoE branch is unchanged. The Video Studio memory plan and persisted startup plan now contain disk sizes, serialized tensor payloads, requested placement, per-phase partial envelopes and explicit unavailable runtime estimates. The configured backend budget is never added to serialized weights as if it were an allocation, and no resident discount or load authorization is granted. Runtime admission remains unchanged. The Calculate plan UI exposes weight inventory by phase. New jobs tag resource samples with the last observed exclusive native log phase and report per-phase sample extrema, not exact residency or physical peaks. Historical jobs are not retroactively tagged. The Performance Lab adds an 18/20/22 GiB threshold preset with temporal-only decoding. Native phase release, kernel profiling and canonical ResourceManager admission integration are subsequent work; do not infer them from these diagnostics. Unknown tensor types, absent files and invalid metadata remain unavailable. No artifact digest verification is claimed.

### Native residency trace

The pinned stable-diffusion.cpp `b43af40` `GGMLRunner::runner_end()` already releases its workspace, clears prefetched parameters, evicts compute-backend parameters and clears backend buffer caches. Do not duplicate those native operations in Python. To inspect actual release behavior, opt into `Native residency trace (debug)` under Runtime settings → Advanced memory controls (or standalone `--residency-trace`). This requests the documented `--log-level debug`; it leaves placement and memory admission unchanged. Job reports aggregate observed `model manager released compute params` and `released params backend buffers` log events. The backend prints MiB with the label MB. Values are cumulative released buffer sizes by latest observed phase marker, not net memory reclaimed or precise component residency. Missing events remain unavailable. Debug logs may contain sensitive generation details, grow beyond the existing capture limit and perturb timing; only enable for targeted profiling and do not compare traced runs directly with ordinary runs. Benchmark presets retain the normal log level.

### Startup isolation

Tensor inventory is available only through the explicit Calculate plan diagnostic; the runtime startup no longer reads tensor metadata or embeds an inventory in every job. The startup plan still records requested placement/budget/kernel settings, and new jobs still capture phase telemetry. This avoids diagnostic latency or parser failures blocking native process launch, including forced streaming. Start anyway continues to bypass only the available-memory gate, not ownership, unfinished jobs, physical RAM, artifact validation or active benchmark protections. The UI explains disabled startup controls and distinguishes timeouts and non-JSON backend errors. On a timeout, inspect runtime status before retrying because the request may have been accepted.

### Explicit orphan recovery

Managed starts record a private `runtime-owner.json` receipt with PID, uid, start timestamp, original parent and command identity. If the owner exits abnormally, an external listener is eligible for **Stop previous runtime** only when the recorded identity still matches, the child has been reparented to PID 1, and it is the sole listener on the configured port. The local API revalidates the identity, refuses with unfinished jobs or a benchmark, and sends SIGTERM only after operator confirmation. It does not adopt arbitrary listeners or use SIGKILL. Existing orphans without a receipt still require manual cleanup. Process identity checks are best effort (not atomic pidfd signaling on macOS), and direct native jobs outside Studio are not tracked; verify they are idle. Normal shutdown continues to terminate its own child and clear the receipt.

## High-impact LTX experiments

The 20 GiB full-decode benchmark completed in 256.18 s (37.55 s encoder, 54.48 s diffusion, 161.49 s video VAE). Prioritize encoder compression and output-workload scaling instead of fine-grained budget tuning. The pinned [native LTX docs](https://github.com/leejet/stable-diffusion.cpp/blob/b43af40461cc64c89cac3b621019f8914f50dd9c/docs/ltx2.md) document converting the exact local BF16 encoder with `sd-cli -M convert -m SOURCE --type q8_0 -o DESTINATION`. Stop Studio and free RAM/disk before conversion; retain BF16. The destination inside the configured model root is `text_encoders/gemma4-12b-with-proj-ltx-2.5-Q8_0.gguf`. Only select it after successful conversion. Runtime settings explicitly choose BF16 or Q8_0, check GGUF magic, never silently substitute, and persist the variant in the startup plan. No verified digest or quality claim.

Performance Lab adds Encoder compression (two matched BF16/Q8_0 cold runs, 20 GiB, full decode, no prefetch) and Workload frontier (Q8_0 at 20 GiB, full decode: 384x256x17, 512x288x65, 768x448x33). Frontier requires text-to-video reference; retains prompt, seed and FPS. All derived payloads are validated before launch. The suite stops on first failure; compare VAE megapixels/s, memory and quality, not raw speedup across different sizes. Same-size speedup is restricted to matched dimensions, frame count and FPS. No new native kernels, relaxed admission, or automatic memory discount. The alternative diffusion VAE is not supported by this native build. Native VAE profiling remains separate work.

### Cold runtime restart

The loopback port preflight uses TCP `SO_REUSEADDR` (not `SO_REUSEPORT`) so a completed trial can restart while old connections remain in TIME_WAIT. Live listeners are still rejected, and an unavailable port fails with an actionable diagnostic. The native process still owns its actual bind. If a suite failed after a completed trial, select the completed job as reference and remove already completed cases from a custom trial matrix; existing outputs are retained.
