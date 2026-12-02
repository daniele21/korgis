# Korgis Video Studio · npm workspace

The dedicated frontend is an npm-managed, dependency-free ES module application.
The existing Python /video route remains a compatibility surface; new creative
UX work should target this directory. The frontend consumes the existing Korgis
API and uses canonical Korgis design-system tokens and brand assets.

From the repository root:

    npm ci
    export LOCAL_LLM_SD_SERVER_BIN=/path/to/sd-server
    npm run dev:video

Open http://127.0.0.1:5173. The npm launcher starts the cold Python control plane
on 1235 and reserves 8095 for the runtime started in the UI. Stop any previous
instances first. No additional ML dependencies are installed by npm; uv manages
Python as before. The node server proxies only the video and resource endpoints
over loopback, with same-origin checks. Override the three ports using
KORGIS_VIDEO_UI_PORT, KORGIS_VIDEO_API_PORT and KORGIS_VIDEO_NATIVE_PORT.
For an already-running compatible backend, set KORGIS_VIDEO_UI_EXTERNAL_BACKEND=1.

    npm run test:video
    npm run build:video
    KORGIS_VIDEO_UI_DIST=1 npm run start:video

The build produces dist/video-studio. No CDN, build-time downloads, or new npm
runtime dependencies. Actual runtime validation requires Apple Silicon and the
local LTX bundle. System memory is not job-attributed; native sampling counters
are displayed only when available. Starting/stopping is protected by the backend.

Run the isolated, mocked browser journeys with `npm run test:video:e2e` after `npx playwright install chromium`. They cover desktop workflow, the exact 512×320 / 33-frame baseline, decoder payload, stop protection, logs, theme and mobile overflow. They are also wired into CI. This is not a native GPU qualification.
