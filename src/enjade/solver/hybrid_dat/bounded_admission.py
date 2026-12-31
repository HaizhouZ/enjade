from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum

from kCuteDSL.core import allow_host_comm

from enjade.backend import runtime as gpu


class Admission(IntEnum):
    WORKING_SET = 0
    FULL_BATCH = 1
    CERTIFIED = 2
    MEASURE_GROUPS = 3
    NATIVE_DIRECT = 4
    SCREEN_ROWS = 5


@dataclass(slots=True, eq=False)
class AdmissionGraph:
    """Own the LP bindings and allocate a standalone graph only on demand."""

    enqueue_admission: Callable[[], None]
    admission_state: gpu.Tensor
    stats: gpu.Tensor
    direct_counts: gpu.Tensor
    buffers: list[gpu.Tensor]
    _graph: gpu.Graph | None = field(default=None, init=False)

    @property
    def counters(self) -> tuple[gpu.Tensor, gpu.Tensor, gpu.Tensor]:
        return self.admission_state, self.stats, self.direct_counts

    @property
    def ready(self) -> bool:
        return self._graph is not None

    def solve(self) -> None:
        if gpu.is_current_stream_capturing():
            self.enqueue_admission()
            return
        if self._graph is None:
            graph = gpu.Graph()
            graph.capture(self.enqueue_admission)
            self._graph = graph
        self._graph.replay()


def direct_passes(admission: AdmissionGraph) -> dict[str, int]:
    """Cumulative solve attempts by mode, read only for explicit diagnostics."""
    with allow_host_comm(reason="Compute host report of direct admission passes"):
        _, subset, expand, fallback, full = admission.direct_counts.numpy().tolist()
    return {"subset": subset, "expand": expand, "fallback": fallback, "full": full}
