"""Compile and exercise the isolated native reader on synthetic shards."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="POSIX reader")
def test_native_expert_range_reader(tmp_path):
    root = Path(__file__).resolve().parents[1]
    binary = tmp_path / "expert-reader-test"
    subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
         "-I", str(root / "scripts/native"),
         str(root / "tests/native/expert_range_reader_test.cpp"), "-o", str(binary)],
        check=True, timeout=60, capture_output=True,
    )
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_bytes(b"headaaaabbbb")
    second.write_bytes(b"headccccdddd")
    subprocess.run([str(binary), str(first), str(second)], check=True, timeout=10)
