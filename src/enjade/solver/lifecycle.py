"""Stream ordering and capture ownership for a simulation and its world handles."""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING

from enjade.common import runtime as gpu

if TYPE_CHECKING:
    from .runtime import Simulation


class StreamOrder:
    """Serialize public access to shared device storage without a host barrier.

    A CUDA snapshot also counts as a user of the storage. A subsequent writer
    on another stream must wait for its copy to finish. The simulation's own
    multi-stream dispatch joins its workers on the caller before returning.
    """

    def __init__(self):
        self.stream = gpu.current_stream()

    def wait(self):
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
        self._access.acquire()
        return method(self, *args, **kwargs)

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


class StepGraph(gpu.Graph):
    """Keep the identity on the graph even when a caller temporarily detaches it."""

    def __init__(self, sim: Simulation):
        super().__init__()
        self.key = CaptureKey.record(sim)
