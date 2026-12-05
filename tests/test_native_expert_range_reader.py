"""Compile and exercise the isolated native reader on synthetic shards."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="POSIX reader")
def test_native_expert_range_reader():
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, str(root / "scripts/native/run_expert_reader_smoke.py")],
        check=True, timeout=90, capture_output=True,
    )
