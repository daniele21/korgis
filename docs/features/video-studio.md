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
