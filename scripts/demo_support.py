"""Lightweight local-demo helpers. No ML dependencies or model allocation."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import time
import urllib.request
import webbrowser


def local_json(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as response:
        data = json.load(response)
    if not isinstance(data, dict):
        raise ValueError("The checker returned an invalid status response.")
    return data


def existing_checker(port):
    """Return False only when the port is free; never load models over another service."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            pass
    except OSError:
        return False
    try:
        info = local_json(port, "/")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Port {port} is busy but its service could not be identified. Use --port with another number.") from exc
    if not isinstance(info, dict) or info.get("service") != "deepfake video checker":
        raise RuntimeError(f"Port {port} belongs to another application. Use --port with another number.")
    return True


def wait_ready(port, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            state = local_json(port, "/api/health")
        except (OSError, ValueError):
            state = {}
        if state.get("status") == "ready":
            return state
        if state.get("status") == "error":
            raise RuntimeError(f"Checker could not load: {state.get('error') or 'see the server window'}")
        time.sleep(2)
    raise TimeoutError("The checker is still loading after five minutes. See the server window before retrying.")


def open_when_ready(port):
    try:
        wait_ready(port)
        url = f"http://127.0.0.1:{port}/demo/"
        print(f"Ready: {url}", flush=True)
        if not webbrowser.open(url):
            print("Open the address above in your browser.", flush=True)
        return True
    except (OSError, RuntimeError) as exc:
        print(str(exc), flush=True)
        return False


@contextmanager
def launcher_lock(port, folder=None):
    """One startup per user/port across worktrees; the OS releases the lock after exit/crash."""
    folder = Path(folder) if folder is not None else Path.home() / ".cache/dfd-fcg"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"launcher-{port}.lock").open("a+b") as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
