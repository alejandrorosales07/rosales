"""Private process-group control for a Slicer-launched pipeline and its workers."""

from pathlib import Path
import argparse, json, os, signal, subprocess, sys
from desktop_workflow import atomic_json as json_write


def proc_info(pid):
    """Resolve procfs's PID even when procfs belongs to an outer PID namespace."""
    fd = None
    try:
        if hasattr(os, "pidfd_open"):
            fd = os.pidfd_open(pid)
            info = (Path("/proc/self/fdinfo") / str(fd)).read_text()
            kernel_pid = int(
                next(
                    line.split(":", 1)[1]
                    for line in info.splitlines()
                    if line.startswith("Pid:")
                )
            )
            if kernel_pid < 1:
                raise ProcessLookupError(pid)
            path = Path("/proc") / str(kernel_pid)
        elif pid == os.getpid():
            path = Path("/proc/self")
        else:
            own_pid = int(Path("/proc/self/stat").read_text().split(" ", 1)[0])
            if own_pid != os.getpid():
                raise RuntimeError(
                    "Private cancellation in a nested PID namespace requires pidfd support"
                )
            path = Path("/proc") / str(pid)
        stat = (path / "stat").read_text()
        fields = stat.rsplit(")", 1)[1].split()
        return dict(
            pid=int(stat.split(" ", 1)[0]),
            pgrp=int(fields[2]),
            state=fields[0],
            identity=fields[19],
        )
    finally:
        if fd is not None:
            os.close(fd)


def process_identity(pid):
    if os.name == "posix":
        return proc_info(pid)["identity"]
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        *([ctypes.POINTER(wintypes.FILETIME)] * 4),
    ]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        raise ProcessLookupError(pid)
    creation = wintypes.FILETIME()
    exit_time = wintypes.FILETIME()
    kernel_time = wintypes.FILETIME()
    user = wintypes.FILETIME()
    try:
        if not kernel.GetProcessTimes(
            handle,
            ctypes.byref(creation),
            ctypes.byref(exit_time),
            ctypes.byref(kernel_time),
            ctypes.byref(user),
        ):
            raise ProcessLookupError(pid)
        return str((creation.dwHighDateTime << 32) | creation.dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


def start(control, token, callback):
    control = Path(control)
    if len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
        raise ValueError("Private job token required")
    control.parent.mkdir(parents=True, exist_ok=True)
    with control.open("x") as f:
        f.write("{}\n")
    if os.name == "posix" and os.getsid(0) != os.getpid():
        os.setsid()
    os.environ["AUTO_UNIFORM_JOB_TOKEN"] = token
    record = dict(
        status="running",
        token=token,
        pid=os.getpid(),
        identity=process_identity(os.getpid()),
        pgid=os.getpgrp() if os.name == "posix" else None,
        proc_pgid=proc_info(os.getpid())["pgrp"] if os.name == "posix" else None,
    )
    json_write(control, record)
    try:
        return callback()
    finally:
        record["status"] = "finished"
        json_write(control, record)


def cancel(control, token, force=False):
    r = json.loads(Path(control).read_text())
    if r.get("token") != token:
        raise ValueError("Job token differs; no process was stopped")
    if r.get("status") != "running":
        return False
    pid = int(r["pid"])
    if os.name == "posix":
        pgid = int(r["pgid"])
        if pid != pgid or pgid <= 1 or pgid == os.getpgrp():
            raise ValueError("Unsafe job process group")
        try:
            if process_identity(pid) != r["identity"]:
                raise ValueError("Process ID was reused; no process was stopped")
        except (FileNotFoundError, ProcessLookupError):
            pass
        marker = b"AUTO_UNIFORM_JOB_TOKEN=" + token.encode() + b"\0"
        members = []
        # Check inherited token on workers, including after an interrupted parent.
        for p in Path("/proc").iterdir():
            if not p.name.isdigit():
                continue
            try:
                member = int(p.name)
                stat = (p / "stat").read_text().rsplit(")", 1)[1].split()
                if (
                    int(stat[2]) == r["proc_pgid"]
                    and marker in (p / "environ").read_bytes()
                ):
                    members.append(member)
            except (OSError, ProcessLookupError):
                continue
        # Python's own environ update is not always exposed through /proc for the
        # leader, but its descendants inherit it on process creation.
        try:
            leader_ok = (
                process_identity(pid) == r["identity"] and os.getpgid(pid) == pgid
            )
        except (OSError, ProcessLookupError):
            leader_ok = False
        if not members and not leader_ok:
            return False
        os.killpg(pgid, signal.SIGKILL if force else signal.SIGTERM)
        return True
    if process_identity(pid) != r["identity"]:
        raise ValueError("Process ID was reused")
    result = subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True
    )
    return result.returncode == 0


def run_external(command, required_workbench_version=None):
    """Reject an old/missing runtime before passing it newer CLI arguments."""
    if required_workbench_version:
        if command[1:3] != ["-m", "uniform_tissue_workbench"]:
            raise ValueError(
                "Workbench version checks require a workbench module command"
            )
        installed = origin = reason = None
        try:
            import uniform_tissue_workbench as package

            installed = getattr(package, "__version__", None)
            origin = getattr(package, "__file__", None)
        except Exception as error:
            reason = type(error).__name__ + ": " + str(error)
        if installed != required_workbench_version:
            details = dict(
                expected=required_workbench_version,
                actual=installed,
                python=sys.executable,
                package=origin,
                reason=reason,
            )
            print(
                "AUTO_UNIFORM_RUNTIME_MISMATCH_V1 " + json.dumps(details),
                file=sys.stderr,
                flush=True,
            )
            print(
                "Rosales processing tools need an update. Open Setup, select your task and run its preparation action. Existing models can be reused.",
                file=sys.stderr,
                flush=True,
            )
            return 78
    return subprocess.run(command, check=False).returncode


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    for name in ["start-external", "cancel"]:
        q = sub.add_parser(name)
        q.add_argument("--control", required=True)
        q.add_argument("--token", required=True)
        if name == "start-external":
            q.add_argument("--workbench-version")
        if name == "cancel":
            q.add_argument("--force", action="store_true")
    a, command = p.parse_known_args(argv)
    if a.action == "cancel":
        cancel(a.control, a.token, a.force)
        return 0
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise ValueError("A worker argument vector is required")
    return start(a.control, a.token, lambda: run_external(command, a.workbench_version))


if __name__ == "__main__":
    raise SystemExit(main())
