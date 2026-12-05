"""Compile/run the native reader, planner and staging tests without Python deps."""
from pathlib import Path
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix="korgis-expert-reader-") as directory:
        tmp = Path(directory)
        binary = tmp / "expert-reader-test"
        subprocess.run(
            ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-pthread",
             "-I", str(root / "scripts/native"),
             str(root / "tests/native/expert_range_reader_test.cpp"), "-o", str(binary)],
            check=True, timeout=60,
        )
        first, second = tmp / "first", tmp / "second"
        first.write_bytes(b"headaaaabbbb")
        second.write_bytes(b"headccccdddd")
        subprocess.run([str(binary), str(first), str(second)], check=True, timeout=15)
    print("PASS: native positional reader, routing planner, bounded staging and worker lifecycle")


if __name__ == "__main__":
    main()
