"""Optional live contact reduction over mesh stencils and plane vertices."""

import numpy as np

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu


class ContactWrench:
    """Keep native arrays alive for one run and a fixed body assignment."""

    def __init__(self, run, assignment):
        self.run = run
        sim = run.simulation
        self.bodies = len(sim.worlds[0].model.bodies)
        self.worlds = sim.num_envs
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
        kernel = programs().contact.wrench.reduce_contacts
        calls = []
        for i, w in enumerate(sim.worlds):
            if (
                len(w.model.bodies) != self.bodies
                or w.model.contact.reference_area
                or w.model.analytic_collision
                or w.contact_sites is not None
            ):
                raise ValueError(
                    "Contact reduction requires matching uncompressed mesh bodies"
                )
            views = w.contact_snapshot(device="cuda", forces_only=True)
            tensors = (
                views["rows"],
                views["control"],
                views["ids"],
                views["weights"],
                views["state"],
                w.model.data.vertex_body,
                w.position_data,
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
        with self.graph.capture():
            for call in calls:
                call()

    def refresh(self, *, stream=None):
        """After result(), provide link origins and order access on the consumer stream."""
        self.run._check_current()
        if stream is None:
            self.graph.replay()
        else:
            with gpu.stream(gpu.Stream(handle=stream)):
                self.graph.replay()
