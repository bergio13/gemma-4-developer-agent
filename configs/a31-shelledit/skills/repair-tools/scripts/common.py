"""Sandbox-only utilities. No host harness imports."""

import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import threading
import time


def windows_job(process):
    """Own a Windows process tree without relying on taskkill permissions."""
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                    ("flags", wintypes.DWORD), ("min_ws", ctypes.c_size_t),
                    ("max_ws", ctypes.c_size_t), ("active", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io", ctypes.c_uint64 * 6),
                    ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                    ("peak_process_memory", ctypes.c_size_t), ("peak_job_memory", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not handle or not kernel.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not kernel.AssignProcessToJobObject(handle, int(process._handle))):
        error = ctypes.get_last_error()
        if handle:
            kernel.CloseHandle(handle)
        process.kill()
        process.wait()
        raise ctypes.WinError(error)
    # Popen closes the primary thread handle. Resume the suspended process only
    # after job assignment, so even immediately spawned children belong to it.
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    ntdll.NtResumeProcess.restype = ctypes.c_long
    if ntdll.NtResumeProcess(int(process._handle)) != 0:
        kernel.CloseHandle(handle)
        process.wait(timeout=5)
        raise OSError("Unable to resume verification subprocess")
    return lambda: kernel.CloseHandle(handle)


def workspace(root):
    path = Path(root).resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Workspace must be a directory")
    return path


def contained(root, relative):
    root = workspace(root)
    text = str(relative)
    normalized = PurePosixPath(text.replace("\\", "/"))
    if normalized.is_absolute() or ".." in normalized.parts or ":" in text or "\0" in text:
        raise ValueError(f"Expected a relative workspace path: {text!r}")
    path = root.joinpath(*normalized.parts)
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ValueError(f"Symlink is not permitted: {text}")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Path escapes workspace")
    return path


def run(args, root, timeout=30, max_output=4000, decode_errors="replace", merge_stderr=True):
    """Drain pipes with bounded retention; terminate descendants on timeout."""
    if not isinstance(args, (list, tuple)) or not args or not all(isinstance(arg, str) and "\0" not in arg for arg in args):
        raise ValueError("Command must be a nonempty string argument list")
    if not math.isfinite(timeout) or not 0 < timeout <= 60:
        raise ValueError("Timeout must be in (0, 60]")
    started = time.monotonic()
    kwargs = {"start_new_session": True} if os.name != "nt" else {
        "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000004}  # CREATE_SUSPENDED
    process = subprocess.Popen(args, cwd=workspace(root), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT if merge_stderr else subprocess.PIPE, **kwargs)
    try:
        close_job = windows_job(process) if os.name == "nt" else None
    except BaseException:
        process.stdout.close()
        if process.stderr:
            process.stderr.close()
        raise
    retained = bytearray()
    errors = bytearray()
    totals = [0, 0]

    def drain(stream, buffer, index):
        while data := stream.read(4096):
            totals[index] += len(data)
            buffer.extend(data[:max(0, max_output - len(buffer))])

    readers = [threading.Thread(target=drain, args=(process.stdout, retained, 0), daemon=True)]
    if process.stderr:
        readers.append(threading.Thread(target=drain, args=(process.stderr, errors, 1), daemon=True))
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        process.wait(timeout=timeout)
        for reader in readers:
            reader.join(timeout=max(0.05, timeout - (time.monotonic() - started)))
        timed_out = any(reader.is_alive() for reader in readers)
    except subprocess.TimeoutExpired:
        timed_out = True
    except BaseException:
        timed_out = True
        raise
    finally:
        # Descendants can retain stdout after their parent exits. Kill the group
        # even if wait() has already returned when the reader is still active.
        if timed_out:
            if os.name == "nt":
                close_job()
                close_job = None
            else:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait(timeout=5)
            for reader in readers:
                reader.join(timeout=5)
        if not any(reader.is_alive() for reader in readers):
            process.stdout.close()
            if process.stderr:
                process.stderr.close()
        if close_job is not None:
            close_job()
    return {"exit_code": process.returncode, "timed_out": timed_out,
            "output": retained.decode("utf-8", errors=decode_errors),
            "stderr": errors.decode("utf-8", errors=decode_errors),
            "truncated": sum(totals) > len(retained) + len(errors), "duration_seconds": time.monotonic() - started}


def emit(result, limit=4800):
    encoded = json.dumps(result, ensure_ascii=True)
    if len(encoded) > limit:
        # A preview remains valid JSON and does not imply a partial result is complete.
        preview = encoded[:limit // 2]
        encoded = json.dumps({"truncated": True, "preview": preview})
        while len(encoded) > limit:
            preview = preview[:len(preview) // 2]
            encoded = json.dumps({"truncated": True, "preview": preview})
    print(encoded)
