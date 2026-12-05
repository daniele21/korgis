"""Darwin read-only counters, isolated from policy and text command parsing.

ABI layouts: Apple XNU bsd/sys/sysctl.h (xsw_usage) and
bsd/sys/resource.h (rusage_info_v2). No paths, UUIDs or PIDs are returned.
"""
from __future__ import annotations

import ctypes
import platform

from .resources import ResourceValue, ResourceValueSource


class _SwapUsage(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
        ("used", ctypes.c_uint64), ("page_size", ctypes.c_uint32),
        ("encrypted", ctypes.c_int32),
    ]


class _RusageInfoV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
            "pageins", "wired_size", "resident_size", "phys_footprint",
            "proc_start_abstime", "proc_exit_abstime", "child_user_time",
            "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups",
            "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
            "diskio_byteswritten",
        )
    ]


def _swap_from_sysctl(call) -> ResourceValue:
    data = _SwapUsage()
    length = ctypes.c_size_t(ctypes.sizeof(data))
    try:
        rc = call(b"vm.swapusage", ctypes.byref(data), ctypes.byref(length), None, 0)
    except (OSError, ValueError, ctypes.ArgumentError):
        return ResourceValue.unavailable("bytes")
    if rc != 0 or length.value != ctypes.sizeof(data) or data.used > data.total:
        return ResourceValue.unavailable("bytes")
    return ResourceValue(int(data.used), ResourceValueSource.MEASURED, "bytes")


def _pressure_from_sysctl(call) -> ResourceValue:
    """Read dispatch-level flags, not XNU's internal ordinal pressure enum."""
    data = ctypes.c_uint32()
    length = ctypes.c_size_t(ctypes.sizeof(data))
    try:
        rc = call(b"kern.memorystatus_vm_pressure_level", ctypes.byref(data),
                  ctypes.byref(length), None, 0)
    except (OSError, ValueError, ctypes.ArgumentError):
        return ResourceValue.unavailable("level")
    if rc != 0 or length.value != ctypes.sizeof(data) or data.value not in (1, 2, 4):
        return ResourceValue.unavailable("level")
    return ResourceValue(int(data.value), ResourceValueSource.MEASURED, "level")


def read_native_pressure_level() -> ResourceValue:
    """Read-only diagnostic snapshot; 1 normal, 2 warning, 4 critical.

    XNU kern_memorystatus_notify.c exports the dispatch-level conversion.
    This is not a replacement for the existing conservative admission guard.
    """
    if platform.system() != "Darwin":
        return ResourceValue.unavailable("level")
    try:
        call = ctypes.CDLL(None, use_errno=True).sysctlbyname
        call.argtypes = [ctypes.c_char_p, ctypes.c_void_p,
                         ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
        call.restype = ctypes.c_int
        return _pressure_from_sysctl(call)
    except (OSError, AttributeError):
        return ResourceValue.unavailable("level")


def read_native_swap_used() -> ResourceValue:
    if platform.system() != "Darwin":
        return ResourceValue.unavailable("bytes")
    try:
        call = ctypes.CDLL(None, use_errno=True).sysctlbyname
        call.argtypes = [ctypes.c_char_p, ctypes.c_void_p,
                         ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
        call.restype = ctypes.c_int
        return _swap_from_sysctl(call)
    except (OSError, AttributeError):
        return ResourceValue.unavailable("bytes")


_PROCESS_FIELDS = {
    "process_physical_footprint_bytes": ("phys_footprint", "bytes"),
    "process_counter_epoch": ("proc_start_abstime", "mach_ticks"),
    "process_pageins": ("pageins", "count"),
    "process_disk_read_bytes": ("diskio_bytesread", "bytes"),
    "process_disk_write_bytes": ("diskio_byteswritten", "bytes"),
}


def unavailable_process_counters() -> dict[str, ResourceValue]:
    return {key: ResourceValue.unavailable(unit) for key, (_, unit) in _PROCESS_FIELDS.items()}


def _process_from_rusage(call, pid: int) -> dict[str, ResourceValue]:
    data = _RusageInfoV2()
    try:
        rc = call(pid, 2, ctypes.byref(data))
    except (OSError, ValueError, ctypes.ArgumentError):
        return unavailable_process_counters()
    if rc != 0:
        return unavailable_process_counters()
    values = {key: ResourceValue(int(getattr(data, field)), ResourceValueSource.MEASURED, unit)
              for key, (field, unit) in _PROCESS_FIELDS.items()}
    if data.proc_start_abstime == 0:
        values["process_counter_epoch"] = ResourceValue.unavailable("mach_ticks")
    return values


def read_native_process_counters(pid: int) -> dict[str, ResourceValue]:
    """Cumulative OS process counters, not Metal allocations or raw SSD traffic."""
    if platform.system() != "Darwin" or type(pid) is not int or not 0 < pid < 2**31:
        return unavailable_process_counters()
    try:
        call = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
        call.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        call.restype = ctypes.c_int
        return _process_from_rusage(call, pid)
    except (OSError, AttributeError):
        return unavailable_process_counters()


def _single_child_from_libproc(call, parent_pid: int) -> int | None:
    # proc_listchildpids returns the number of pid_t entries, not bytes.
    # Require exactly one direct child; never guess among multiple processes.
    children = (ctypes.c_int * 8)()
    try:
        count = call(parent_pid, ctypes.byref(children), ctypes.sizeof(children))
    except (OSError, ValueError, ctypes.ArgumentError):
        return None
    if count != 1 or children[0] <= 0 or children[0] == parent_pid:
        return None
    return int(children[0])


def read_single_direct_child(parent_pid: int) -> int | None:
    """Resolve the backend of our one-child watchdog without scanning processes."""
    if platform.system() != "Darwin" or type(parent_pid) is not int or not 0 < parent_pid < 2**31:
        return None
    try:
        call = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_listchildpids
        call.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        call.restype = ctypes.c_int
        return _single_child_from_libproc(call, parent_pid)
    except (OSError, AttributeError):
        return None
