"""Tests for per-GPU single-process ownership enforcement."""

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from enjade.backend import runtime as gpu
from enjade.core.layout.cosserat import CosseratRod


def _run_child(
    code: str, *, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("ENJADE_ALLOW_MULTI_PROCESS", None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_same_process_reentrant_lock() -> None:
    first = gpu.acquire_gpu_process_lock()
    second = gpu.acquire_gpu_process_lock()
    assert first is not None
    assert first == second


def test_blocks_second_process_on_same_gpu() -> None:
    bus_id = gpu.acquire_gpu_process_lock()
    assert bus_id is not None

    blocked = _run_child(
        "from enjade.backend import runtime as gpu; gpu.acquire_gpu_process_lock()"
    )
    assert blocked.returncode != 0
    assert bus_id in blocked.stderr
    assert "already in use by another EnJade process" in blocked.stderr

    override = _run_child(
        "from enjade.backend import runtime as gpu; assert gpu.acquire_gpu_process_lock() is None",
        extra_env={"ENJADE_ALLOW_MULTI_PROCESS": "1"},
    )
    assert override.returncode == 0, override.stderr


def test_lock_released_after_holder_exits() -> None:
    # Use a distinct synthetic PCI identity so this test can run while the
    # test process retains its lock on the actual GPU.
    bus = "test-" + uuid.uuid4().hex
    setup = (
        "import os, sys\n"
        "from enjade.backend import runtime as gpu\n"
        "gpu.gpu_pci_bus_id = lambda device=None: os.environ['ENJADE_TEST_BUS']\n"
    )
    env = os.environ.copy()
    env.pop("ENJADE_ALLOW_MULTI_PROCESS", None)
    env["ENJADE_TEST_BUS"] = bus
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            setup
            + "print(gpu.acquire_gpu_process_lock(), flush=True); sys.stdin.readline()",
        ],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == bus
        attempt = setup + "print(gpu.acquire_gpu_process_lock())"
        blocked = _run_child(attempt, extra_env={"ENJADE_TEST_BUS": bus})
        assert blocked.returncode != 0
        assert bus in blocked.stderr and "already in use" in blocked.stderr
    finally:
        holder.communicate(input="release\n", timeout=30)
    assert holder.returncode == 0
    released = _run_child(attempt, extra_env={"ENJADE_TEST_BUS": bus})
    assert released.returncode == 0, released.stderr
    assert released.stdout.strip() == bus


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract socket")
@pytest.mark.parametrize("fallback", [False, True])
def test_lock_shared_across_tempdirs_and_permission_fallback(
    tmp_path: Path, fallback: bool
) -> None:
    bus = gpu.acquire_gpu_process_lock()
    assert bus is not None
    code = "from enjade.backend import runtime as gpu\n"
    if fallback:
        code += (
            "def denied(bus): raise PermissionError()\n"
            "gpu._acquire_file_lock = denied\n"
        )
    child = _run_child(
        code + "gpu.acquire_gpu_process_lock()", extra_env={"TMPDIR": str(tmp_path)}
    )
    assert child.returncode != 0, "two processes acquired the same physical device"
    assert bus in child.stderr and "already in use" in child.stderr


@pytest.mark.parametrize("path", ["graph", "rod", "stflip"])
def test_graph_owners_check_before_native_capture(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    import numpy as np

    from enjade import CosseratMaterial
    from enjade.api.fluid import STFLIP
    from enjade.api.rod import CudaRod
    from enjade.domains.fluid import stflip

    class Busy(Exception):
        pass

    def claim(device: str | gpu.Device | None = None) -> None:
        assert device in (None, "cuda", "cuda:0", gpu.Device())
        raise Busy

    def unexpected() -> None:
        pytest.fail("graph implementation reached before acquiring GPU ownership")

    monkeypatch.setattr(gpu, "acquire_gpu_process_lock", claim)
    monkeypatch.setattr(gpu, "_graph_library", unexpected)
    monkeypatch.setattr(stflip, "fluid_kernels", unexpected)
    monkeypatch.setattr(stflip, "fluid_solid_kernels", unexpected)
    with pytest.raises(Busy):
        if path == "graph":
            gpu.Graph()
        elif path == "rod":
            r = CosseratRod(
                np.linspace([0.1, 0.1, 0.1], [0.2, 0.1, 0.1], 5),
                material=CosseratMaterial(),
            )
            CudaRod(r, 0.001)
        else:
            settings = stflip.STFLIPSettings(
                (0.28, 0.28, 0.32), 0.004, 0.008, 0.004, 0.001
            )
            STFLIP([[0.1, 0.1, 0.1]], [[0, 0, 0]], settings)
