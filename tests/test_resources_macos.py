from __future__ import annotations

import os

from local_llm_server.resources import ResourceValueSource
from local_llm_server.resources_macos import MacOSResourceObserver


def test_macos_observer_reads_total_reclaimable_and_process_memory_without_fake_vram():
    outputs = {
        ("sysctl", "-n", "hw.memsize"): "17179869184\n",
        ("sysctl", "-n", "vm.swapusage"): "total = 2048.00M used = 512.00M free = 1536.00M (encrypted)",
        ("vm_stat",): """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               100.
Pages active:                             500.
Pages inactive:                           200.
Pages speculative:                         50.
Pages wired down:                         300.
Pages stored in compressor:               400.
Pages occupied by compressor:             150.
""",
        ("ps", "-o", "rss=", "-p", str(os.getpid())): "12345\n",
    }

    observer = MacOSResourceObserver(
        run_command=lambda command: outputs[command],
        clock=lambda: 42.0,
    )
    snapshot = observer.snapshot()

    assert snapshot.captured_at_monotonic == 42.0
    assert snapshot.total_memory_bytes.value == 17179869184
    assert snapshot.total_memory_bytes.source is ResourceValueSource.MEASURED
    assert snapshot.available_memory_bytes.value == (100 + 200 + 50) * 16384
    assert snapshot.available_memory_bytes.source is ResourceValueSource.ESTIMATED
    assert snapshot.compressed_logical_bytes.value == 400 * 16384
    assert snapshot.compressed_physical_bytes.value == 150 * 16384
    assert snapshot.swap_used_bytes.value == 512 * 1024**2
    assert snapshot.swap_used_bytes.source is ResourceValueSource.ESTIMATED
    assert snapshot.process_rss_bytes.value == 12345 * 1024
    assert snapshot.process_rss_bytes.source is ResourceValueSource.MEASURED
    assert snapshot.accelerator_memory_bytes.value is None
    assert snapshot.accelerator_memory_bytes.source is ResourceValueSource.UNAVAILABLE


def test_macos_observer_fails_closed_when_vm_stat_is_incomplete():
    def run(command):
        if command[0] == "sysctl":
            return "8589934592\n"
        if command[0] == "ps":
            return "2048\n"
        return "Mach Virtual Memory Statistics: (page size of 4096 bytes)\nPages free: 10.\n"

    snapshot = MacOSResourceObserver(run_command=run).snapshot()

    assert snapshot.total_memory_bytes.value == 8589934592
    assert snapshot.available_memory_bytes.value is None
    assert snapshot.process_rss_bytes.value == 2048 * 1024


def test_macos_observer_fails_closed_when_commands_fail():
    def run(_command):
        raise OSError("unavailable")

    snapshot = MacOSResourceObserver(run_command=run).snapshot()

    assert snapshot.total_memory_bytes.value is None
    assert snapshot.available_memory_bytes.value is None
    assert snapshot.process_rss_bytes.value is None


def test_macos_observer_does_not_turn_invalid_rss_into_zero():
    def run(command):
        if command[0] == "sysctl":
            return "8589934592\n"
        if command[0] == "vm_stat":
            return """Mach Virtual Memory Statistics: (page size of 4096 bytes)
Pages free: 10.
Pages inactive: 20.
Pages speculative: 5.
"""
        return "not-a-number\n"

    snapshot = MacOSResourceObserver(run_command=run).snapshot()

    assert snapshot.process_rss_bytes.value is None
    assert snapshot.process_rss_bytes.source is ResourceValueSource.UNAVAILABLE


def test_new_compressor_labels_and_missing_swap():
    def run(command):
        if command == ("vm_stat",):
            return """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 10.
Pages inactive: 20.
Pages speculative: 5.
Uncompressed pages: 400.
Pages used by VM compressor: 100.
"""
        if command == ("sysctl", "-n", "hw.memsize"):
            return "34359738368"
        if command[0] == "ps":
            return "1024"
        raise OSError("unavailable")

    snapshot = MacOSResourceObserver(run_command=run).snapshot()
    assert snapshot.available_memory_bytes.value == 35 * 16384
    assert snapshot.compressed_logical_bytes.value == 400 * 16384
    assert snapshot.compressed_physical_bytes.value == 100 * 16384
    assert snapshot.swap_used_bytes.value is None


def test_swap_usage_requires_complete_unit_and_accepts_modern_macos_labels():
    from local_llm_server.resources_macos import _read_swap_usage

    for raw, expected in (
        ("total = 20480.00 MiB used = 10647.50 MiB free = 9832.50 MiB", int(10647.5 * 1024**2)),
        ("used = 22.8 GiB", int(22.8 * 1024**3)),
        ("used = 512.00M", 512 * 1024**2),
        ("used = 0B", 0),
        ("used = 10647.50 unknown", None),
        ("used = 10647.50MiBX", None),
        ("used = 10647.50", None),
    ):
        assert _read_swap_usage(lambda _: raw).value == expected
