"""Private identity receipt for explicit recovery of a previously owned child.

Never adopts a process or signals an unrecorded listener. macOS process identity
checks are best effort; there is no pidfd-style atomic signal on this platform.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path


def process_identity(pid: int) -> dict | None:
    if type(pid) is not int or pid <= 1:
        return None
    try:
        raw = subprocess.check_output(
            ("/bin/ps", "-ww", "-p", str(pid), "-o", "uid=", "-o", "ppid=",
             "-o", "lstart=", "-o", "command="),
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).strip()
        fields = raw.split(maxsplit=7)
        if len(fields) != 8:
            return None
        return {"pid": pid, "uid": int(fields[0]), "ppid": int(fields[1]),
                "started": " ".join(fields[2:7]), "command": fields[7]}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def listener_pids(port: int) -> set[int] | None:
    try:
        raw = subprocess.check_output(
            ("/usr/sbin/lsof", "-nP", "-a", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fp"),
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        )
        return {int(line[1:]) for line in raw.splitlines() if line.startswith("p")}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class RuntimeReceipt:
    def __init__(self, path: Path, port: int):
        self.path = path
        self.port = port

    def record(self, pid: int) -> bool:
        identity = process_identity(pid)
        if (identity is None or identity["uid"] != os.getuid()
                or identity["ppid"] != os.getpid()):
            return False
        temp = None
        try:
            fd, temp = tempfile.mkstemp(prefix=".runtime-owner-", dir=self.path.parent)
            with os.fdopen(fd, "w") as stream:
                json.dump({"schema": 1, "port": self.port, "identity": identity}, stream)
            os.replace(temp, self.path)
            return True
        except OSError:
            return False
        finally:
            if temp is not None:
                try:
                    os.unlink(temp)
                except OSError:
                    pass

    def _read(self) -> dict | None:
        try:
            info = self.path.stat()
            if info.st_uid != os.getuid() or info.st_mode & 0o077 or info.st_size > 65536:
                return None
            receipt = json.loads(self.path.read_text())
            if not isinstance(receipt, dict) or receipt.get("schema") != 1 or receipt.get("port") != self.port:
                return None
            identity = receipt.get("identity")
            if not isinstance(identity, dict) or identity.get("uid") != os.getuid():
                return None
            return identity
        except (OSError, ValueError):
            return None

    def clear(self, pid: int) -> None:
        identity = self._read()
        if identity and identity.get("pid") == pid:
            try:
                self.path.unlink()
            except OSError:
                pass

    def orphan_pid(self) -> int | None:
        recorded = self._read()
        if not recorded:
            return None
        pid = recorded.get("pid")
        current = process_identity(pid)
        if not current or current.get("ppid") != 1:
            return None
        # The old child must have been reparented to launchd, not merely be a
        # second live Studio's native process. Match start time and full argv.
        if any(current.get(key) != recorded.get(key) for key in ("pid", "uid", "started", "command")):
            return None
        if listener_pids(self.port) != {pid}:
            return None
        return pid

    def stop_orphan(self, expected_pid: int) -> None:
        if self.orphan_pid() != expected_pid:
            raise ValueError("Orphan identity changed or could not be verified; no signal sent.")
        try:
            os.kill(expected_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError as exc:
            raise ValueError("Could not terminate the verified orphan.") from exc
        until = time.monotonic() + 5
        while time.monotonic() < until:
            if process_identity(expected_pid) is None:
                self.clear(expected_pid)
                return
            time.sleep(.1)
        raise ValueError("Orphan did not exit after SIGTERM. Inspect it manually; no forced kill was sent.")
