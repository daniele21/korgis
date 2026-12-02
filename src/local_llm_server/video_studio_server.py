"""Launch Korgis cold, with only the local Video Studio runtime enabled."""
from __future__ import annotations

import argparse
import os

from .product_composition import install_product_http_stack
from .product_runtime_manager import ProductRuntimeManager
from .resource_policy import ResourcePolicySettings, build_resource_manager
from .server import ServerSettings, create_app


def create_video_app():
    policy = ResourcePolicySettings.from_environment()
    manager = ProductRuntimeManager(resource_manager=build_resource_manager(policy))
    app = create_app(settings=ServerSettings(enable_admin_api=True))
    app.state.runtime_manager = manager
    app.state.resource_policy_settings = policy
    app.state.llm = None
    app.state.cfg = None
    return install_product_http_stack(app)


def main():
    import uvicorn

    from .policy_server import _run_until_stopped, _shutdown_aware_server
    from .server import begin_app_shutdown

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=1235)
    parser.add_argument("--native-port", type=int, default=8095)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.native_port <= 65535 or args.port == args.native_port:
        parser.error("Choose distinct valid HTTP and native ports.")
    os.environ["KORGIS_VIDEO_STUDIO_MANAGED"] = "1"
    os.environ["KORGIS_VIDEO_STUDIO_PORT"] = str(args.native_port)
    app = create_video_app()
    print(f"Video Studio: http://127.0.0.1:{args.port}/video", flush=True)
    try:
        config = uvicorn.Config(app, host="127.0.0.1", port=args.port, timeout_graceful_shutdown=10)
        _run_until_stopped(_shutdown_aware_server(uvicorn, config, app))
    finally:
        begin_app_shutdown(app)
        try:
            app.state.video_runtime_control.shutdown()
        finally:
            app.state.runtime_manager.shutdown()


if __name__ == "__main__":
    main()
