"""Stream ordering and capture ownership for a simulation and its world handles."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING
from weakref import ref

from enjade.common import runtime as gpu

if TYPE_CHECKING:
    from .runtime import Simulation


def topology_view(storage, name, shape, dtype=gpu.float32, *, sparse=False, undo=None):
    """Reuse reserved device storage and journal overwritten live entries at binding."""
    from math import prod
    from ._schedule.policy import MeshBudget

    size = prod(shape)
    pair = storage.get(name)
    if pair is None or pair[0].dtype != dtype or len(pair[0]) < size:
        base = gpu.empty(MeshBudget.topology_capacity(size), dtype=dtype, sparse=sparse)
    else:
        base, active = pair
        if undo is not None and min(size, active.numel()):
            live = base[:min(size, active.numel())]
            undo.append((live, live.clone()))
        if active.shape == shape:
            return active
    # Reuse the current view and its AOT descriptors until the layout changes.
    active = base[:size].view(shape)
    storage[name] = base, active
    return active


@contextmanager
def device_edit():
    """Undo writes to shared CUDA storage if binding or capture fails."""
    undo: list[tuple[gpu.Tensor, gpu.Tensor]] = []
    try:
        yield undo
    except BaseException:
        for live, saved in reversed(undo):
            live.copy_(saved)
        raise


class StreamOrder:
    """Serialize public access to shared device storage without a host barrier.

    A CUDA snapshot also counts as a user of the storage. A subsequent writer
    on another stream must wait for its copy to finish. The simulation's own
    multi-stream dispatch joins its workers on the caller before returning.
    """

    def __init__(self):
        self.stream = gpu.current_stream()
        self.failure: str | None = None

    def record_failure(self, operation: str, error: gpu.CudaExecutionError):
        # Keep only text. An exception traceback would retain the graph and
        # all affected worlds. A later API call can report an earlier fault.
        if self.failure is None:
            self.failure = f"{error} during {operation}"
            error.add_note(
                f"{operation} stopped. The reporting API may follow the failing "
                "kernel. Restart the CUDA worker before submitting more work."
            )

    def check(self):
        if self.failure is not None:
            raise RuntimeError(f"{self.failure}. Restart the CUDA worker")

    def wait(self):
        self.check()
        current = gpu.current_stream()
        if current is not self.stream:
            current.wait_stream(self.stream)
        return current

    def acquire(self):
        self.stream = self.wait()
        return self.stream


def ordered(method):
    """Enter a public host operation on a simulation or one of its worlds."""
    @wraps(method)
    def invoke(self, *args, **kwargs):
        try:
            self._access.acquire()
            return method(self, *args, **kwargs)
        except gpu.CudaExecutionError as error:
            self._access.record_failure(method.__qualname__, error)
            raise

    return invoke


@dataclass(frozen=True, slots=True)
class CaptureKey:
    """Storage identity controls readback. Replay also requires the recorded inputs."""

    generation: object
    revisions: tuple[int, ...]
    settings: tuple[int, int, str, bool, bool]

    @staticmethod
    def _settings(sim):
        return sim.sweeps, sim.pcg_options.inner, sim.batch_execution, sim._using_ccd, sim._coarse_enabled

    @classmethod
    def record(cls, sim: Simulation):
        return cls(sim._generation, sim._assembled_revisions, cls._settings(sim))

    def current(self, sim: Simulation):
        return (self.generation is sim._generation and self.settings == self._settings(sim)
                and self.revisions == sim._material_revisions())


class OwnedGraph(gpu.Graph):
    """A saved CUDA graph must never launch after its owner replaced storage."""

    def __init__(self, owner):
        super().__init__()
        self._owner = ref(owner)

    def replay(self):
        # Retain the owner through submission, even when replay is called
        # directly on a saved handle. Native graph arguments are raw pointers.
        owner = self._owner()
        if owner is None or owner.graph is not self:
            raise RuntimeError("CUDA graph invalidated by a change of owner or bindings")
        try:
            self._acquire(owner)
            super().replay()
        except gpu.CudaExecutionError as error:
            owner._access.record_failure(type(self).__name__ + ".replay", error)
            raise

    def _acquire(self, owner):
        raise NotImplementedError


class StepGraph(OwnedGraph):
    """Keep the identity on the graph even when a caller temporarily detaches it."""

    def __init__(self, sim: Simulation, *, sections=False):
        super().__init__(sim)
        self.sections = sections
        self.span = 1
        self.key = CaptureKey.record(sim)

    def _acquire(self, sim):
        if not self.key.current(sim):
            raise RuntimeError("Step graph invalidated: bindings changed. Call enable_graph() again")
        sim._check_ready(sections=self.sections)
        sim._access.acquire()
