"""Stream ordering and capture ownership for a simulation and its world handles."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Concatenate, Protocol
from weakref import ref

from enjade.backend import runtime as gpu


class StreamOwner(Protocol):
    @property
    def stream_order(self) -> StreamOrder: ...


class GraphOwner(StreamOwner, Protocol):
    @property
    def graph(self) -> gpu.Graph | None: ...


class CaptureOwner(GraphOwner, Protocol):
    @property
    def capture_settings(self) -> tuple[int, int, str, bool, bool]: ...
    def check_ready(self, *, sections: bool = False) -> None: ...

    @property
    def capture_generation(self) -> object: ...
    @property
    def assembled_revisions(self) -> tuple[int, ...]: ...
    def material_revisions(self) -> tuple[int, ...]: ...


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
        self.stream: gpu.Stream = gpu.current_stream()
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

    def wait(self) -> gpu.Stream:
        self.check()
        current = gpu.current_stream()
        if current is not self.stream:
            current.wait_stream(self.stream)
        return current

    def acquire(self) -> gpu.Stream:
        self.stream = self.wait()
        return self.stream


def ordered[Owner: StreamOwner, **P, R](
    method: Callable[Concatenate[Owner, P], R],
) -> Callable[Concatenate[Owner, P], R]:
    """Enter a public host operation on a simulation or one of its worlds."""

    @wraps(method)
    def invoke(self: Owner, /, *args: P.args, **kwargs: P.kwargs) -> R:
        try:
            self.stream_order.acquire()
            return method(self, *args, **kwargs)
        except gpu.CudaExecutionError as error:
            self.stream_order.record_failure(method.__qualname__, error)
            raise

    return invoke


@dataclass(frozen=True, slots=True)
class CaptureKey:
    """Storage identity controls readback. Replay also requires the recorded inputs."""

    generation: object
    revisions: tuple[int, ...]
    settings: tuple[int, int, str, bool, bool]

    @classmethod
    def record(cls, sim: CaptureOwner):
        return cls(
            sim.capture_generation, sim.assembled_revisions, sim.capture_settings
        )

    def current(self, sim: CaptureOwner):
        return (
            self.generation is sim.capture_generation
            and self.settings == sim.capture_settings
            and self.revisions == sim.material_revisions()
        )


class OwnedGraph[Owner: GraphOwner](gpu.Graph):
    """A saved CUDA graph must never launch after its owner replaced storage."""

    def __init__(self, owner: Owner) -> None:
        super().__init__()
        self._owner = ref(owner)

    def replay(self):
        # Retain the owner through submission, even when replay is called
        # directly on a saved handle. Native graph arguments are raw pointers.
        owner = self._owner()
        if owner is None or owner.graph is not self:
            raise RuntimeError(
                "CUDA graph invalidated by a change of owner or bindings"
            )
        try:
            self._acquire(owner)
            super().replay()
        except gpu.CudaExecutionError as error:
            owner.stream_order.record_failure(type(self).__name__ + ".replay", error)
            raise

    def _acquire(self, owner: Owner, /) -> None:
        raise NotImplementedError


class StepGraph(OwnedGraph[CaptureOwner]):
    """Keep the identity on the graph even when a caller temporarily detaches it."""

    def __init__(self, sim: CaptureOwner, *, sections: bool = False) -> None:
        super().__init__(sim)
        self.sections = sections
        self.span = 1
        self.key = CaptureKey.record(sim)

    def _acquire(self, sim: CaptureOwner) -> None:
        if not self.key.current(sim):
            raise RuntimeError(
                "Step graph invalidated: bindings changed. Call enable_graph() again"
            )
        sim.check_ready(sections=self.sections)
        sim.stream_order.acquire()
