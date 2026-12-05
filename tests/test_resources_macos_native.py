from __future__ import annotations

import ctypes

from local_llm_server.resources import ResourceValueSource
from local_llm_server.resources_macos_native import (
    _RusageInfoV2, _SwapUsage, _process_from_rusage, _swap_from_sysctl,
    read_native_process_counters,
)


def test_native_swap_counter_uses_kernel_bytes_not_localized_text():
    def read(name, data, length, new, newlen):
        assert name == b"vm.swapusage"
        assert new is None and newlen == 0
        usage = ctypes.cast(data, ctypes.POINTER(_SwapUsage)).contents
        usage.total = 10000
        usage.used = 1234
        return 0

    value = _swap_from_sysctl(read)
    assert value.value == 1234
    assert value.source is ResourceValueSource.MEASURED


def test_native_swap_rejects_bad_size_and_syscall_failure():
    def invalid(_name, _data, length, _new, _newlen):
        ctypes.cast(length, ctypes.POINTER(ctypes.c_size_t)).contents.value = 1
        return 0

    assert _swap_from_sysctl(invalid).value is None
    assert _swap_from_sysctl(lambda *_: -1).value is None


def test_process_counters_separate_footprint_and_disk_bytes():
    def read(pid, flavor, data):
        assert pid == 42 and flavor == 2
        usage = ctypes.cast(data, ctypes.POINTER(_RusageInfoV2)).contents
        usage.phys_footprint = 8000
        usage.proc_start_abstime = 12345
        usage.resident_size = 10000
        usage.pageins = 3
        usage.diskio_bytesread = 2048
        return 0

    values = _process_from_rusage(read, 42)
    assert values["process_physical_footprint_bytes"].value == 8000
    assert values["process_pageins"].value == 3
    assert values["process_counter_epoch"].value == 12345
    assert values["process_disk_read_bytes"].value == 2048
    assert values["process_disk_write_bytes"].value == 0
    assert "pid" not in repr(values)
    assert all(v.value is None for v in _process_from_rusage(lambda *_: -1, 42).values())
    assert all(v.value is None for v in read_native_process_counters(True).values())


def test_native_child_resolution_requires_one_direct_child():
    from local_llm_server.resources_macos_native import _single_child_from_libproc

    def one(parent, data, size):
        assert parent == 42 and size >= ctypes.sizeof(ctypes.c_int)
        ctypes.cast(data, ctypes.POINTER(ctypes.c_int))[0] = 43
        return 1

    assert _single_child_from_libproc(one, 42) == 43
    assert _single_child_from_libproc(lambda *_: 0, 42) is None
    assert _single_child_from_libproc(lambda *_: 2, 42) is None


def test_native_pressure_returns_only_known_dispatch_flags():
    from local_llm_server.resources_macos_native import _pressure_from_sysctl

    def fake(level, *, size=4):
        def read(name, data, length, new, newlen):
            assert name == b"kern.memorystatus_vm_pressure_level"
            assert new is None and newlen == 0
            ctypes.cast(data, ctypes.POINTER(ctypes.c_uint32)).contents.value = level
            ctypes.cast(length, ctypes.POINTER(ctypes.c_size_t)).contents.value = size
            return 0
        return read

    for level in (1, 2, 4):
        assert _pressure_from_sysctl(fake(level)).value == level
    for level in (0, 3, 5, 8):
        assert _pressure_from_sysctl(fake(level)).value is None
    assert _pressure_from_sysctl(fake(1, size=1)).value is None
    assert _pressure_from_sysctl(lambda *_: -1).value is None
