"""Run GPU checks in a separate process; bound execution after JIT preparation."""

import argparse
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--timeout", type=float, default=10.0)
p.add_argument("--setup-timeout", type=float, default=180.0)
p.add_argument("--min-available-gib", type=float, default=6.0)
p.add_argument("command", nargs=argparse.REMAINDER)
a = p.parse_args()
if not a.command:
    raise SystemExit("Missing child command")


def memory_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Cannot establish available memory")


if a.min_available_gib <= 0:
    raise SystemExit("A positive memory reserve is required")
memory_floor = a.min_available_gib * 1024**3
if memory_available() < memory_floor:
    raise SystemExit("Not enough host memory to start GPU check")
resume_viewer = None
if "--pause-pid" in a.command:
    pid = int(a.command[a.command.index("--pause-pid") + 1])
    command = Path(f"/proc/{pid}/cmdline").read_bytes()
    if b"scripts/simulate.py" not in command or b"--viser" not in command:
        raise SystemExit("Only the known viewer may be paused")
    resume_viewer = pid
child = subprocess.Popen(
    a.command,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    env=dict(os.environ, VERTEX_GPU_GUARD="1"),
    bufsize=0,
)
sel = selectors.DefaultSelector()
sel.register(child.stdout, selectors.EVENT_READ)
deadline = time.monotonic() + a.setup_timeout
buffer = b""
try:
    while True:
        if memory_available() < memory_floor:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise SystemExit(
                "GPU check killed to preserve host memory; no result accepted"
            )
        if time.monotonic() > deadline:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise SystemExit("GPU check killed by watchdog; no result accepted")
        for key, _ in sel.select(timeout=min(0.2, max(0, deadline - time.monotonic()))):
            chunk = os.read(key.fileobj.fileno(), 65536)
            if not chunk:
                child.wait()
                raise SystemExit(child.returncode)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                if line == b"VERTEX_GPU_EXECUTION_BEGIN":
                    deadline = time.monotonic() + a.timeout
                elif line == b"VERTEX_GPU_EXECUTION_END":
                    deadline = time.monotonic() + a.setup_timeout
finally:
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
    if resume_viewer is not None:
        try:
            os.kill(resume_viewer, signal.SIGCONT)
        except ProcessLookupError:
            pass
