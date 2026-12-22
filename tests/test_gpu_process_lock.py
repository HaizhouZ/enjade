"""Tests for per-GPU single-process ownership enforcement."""

import os
import subprocess
import sys

import pytest

from enjade.common import runtime as gpu


def _run_child(code: str, *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.pop("ENJADE_ALLOW_MULTI_PROCESS", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_same_process_reentrant_lock():
    first = gpu.acquire_gpu_process_lock()
    second = gpu.acquire_gpu_process_lock()
    assert first is not None
    assert first == second


def test_blocks_second_process_on_same_gpu():
    bus_id = gpu.acquire_gpu_process_lock()
    assert bus_id is not None

    blocked = _run_child("from enjade.common import runtime as gpu; gpu.acquire_gpu_process_lock()")
    assert blocked.returncode != 0
    assert bus_id in blocked.stderr
    assert "already in use by another EnJade process" in blocked.stderr

    override = _run_child(
        "from enjade.common import runtime as gpu; assert gpu.acquire_gpu_process_lock() is None",
        extra_env={"ENJADE_ALLOW_MULTI_PROCESS": "1"},
    )
    assert override.returncode == 0, override.stderr


def test_lock_released_after_holder_exits():
    # Release our own process's lock temporarily to verify subprocess handoff cleanly.
    with gpu._gpu_lock_mutex:
        saved = dict(gpu._gpu_process_locks)
        for handle in gpu._gpu_process_locks.values():
            gpu._release_lock_handle(handle)
        gpu._gpu_process_locks.clear()

    try:
        p1 = _run_child("from enjade.common import runtime as gpu; print(gpu.acquire_gpu_process_lock())")
        assert p1.returncode == 0, p1.stderr
        p2 = _run_child("from enjade.common import runtime as gpu; print(gpu.acquire_gpu_process_lock())")
        assert p2.returncode == 0, p2.stderr
        assert p1.stdout.strip() == p2.stdout.strip()
    finally:
        # Re-acquire for the remainder of the test session.
        if saved:
            gpu.acquire_gpu_process_lock()
