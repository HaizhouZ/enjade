"""Optional live contact reduction over mesh stencils and plane vertices."""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import contact_kernels


class ContactWrench:
    """Keep native arrays alive for one run and a fixed body assignment."""

    def __init__(
        self,
        check_current: Callable[[], None],
        bodies: int,
        inputs: Sequence[tuple[dict[str, gpu.Tensor], gpu.Tensor, gpu.Tensor]],
        assignment: ArrayLike,
    ):
        self.check_current = check_current
        self.bodies = bodies
        self.worlds = len(inputs)
        if not self.bodies:
            raise ValueError("Contact reduction requires rigid bodies")
        ids = np.asarray(assignment)
        if (
            ids.shape != (self.bodies,)
            or ids.dtype.kind not in "iu"
            or ids.min() < -1
            or ids.max() >= self.bodies
        ):
            raise ValueError("Expected one destination body ID or -1 per rigid body")
        self.assignment = gpu.tensor(ids.astype(np.int32))
        shape = (self.worlds, self.bodies)
        self.origins = gpu.empty((*shape, 3))
        self.wrench = gpu.empty((*shape, 6))
        self.count = gpu.empty(shape, dtype=gpu.int32)
        self.position = gpu.empty((*shape, 3))
        kernel = contact_kernels().wrench_reduce.kernel.reduce_contacts
        calls: list[gpu.BoundLaunch] = []
        for i, (views, vertex_body, positions) in enumerate(inputs):
            tensors = (
                views["rows"],
                views["control"],
                views["ids"],
                views["weights"],
                views["state"],
                vertex_body,
                positions,
                views["plane_active"],
                views["plane_state"],
                views["planes"],
                self.assignment,
                self.origins[i],
                self.wrench[i],
                self.count[i],
                self.position[i],
            )
            calls.append(gpu.BoundLaunch(kernel, *(x.as_cute() for x in tensors)))
        self.graph = gpu.Graph()

        def record_commands():
            for call in calls:
                call()

        self.graph.capture(record_commands)

    def refresh(self, *, stream: int | None = None):
        """After result(), provide link origins and order access on the consumer stream."""
        self.check_current()
        if stream is None:
            self.graph.replay()
        else:
            with gpu.stream(gpu.Stream(handle=stream)):
                self.graph.replay()
