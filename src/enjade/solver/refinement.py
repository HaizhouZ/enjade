"""Device-resident state reused between mesh geometry refreshes."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import solver_kernels
from enjade.core.layout.data import TransitionPhase

if TYPE_CHECKING:
    from enjade.core.capabilities import ContactStages, RigidStages
    from enjade.core.data import IntegrationData
    from enjade.solver.assembly.bsr.step import AssemblyAlgo
    from enjade.solver.assembly.local_step import PlaneStoreAlgo

    class _RefinementSolver(Protocol):
        integration: IntegrationData[gpu.Tensor]
        assembly: AssemblyAlgo
        contact: ContactStages
        plane: PlaneStoreAlgo
        body_transition: RigidStages | None
        states: dict[TransitionPhase, tuple[gpu.BoundLaunch, ...]]

        def refresh_outer(self, first: int) -> None: ...
        def assemble_outer(self, first: int) -> None: ...


class Refinement:
    period = 4

    def __init__(self, solver: _RefinementSolver) -> None:
        self.solver = solver
        self.reuse = False
        g = solver.integration
        a = solver.assembly
        h = solver.contact.history
        # Everything overwritten during numeric assembly or acceptance that the
        # next numeric assembly needs in exactly its post-refresh layout.
        inputs = [solver.plane.data.active, g.status[:, 1:2]]
        if solver.contact.mesh_contacts:
            assert a.cursor is not None and a.vertex_degrees is not None
            inputs += [
                a.cursor,
                a.data.degrees,
                h.numeric_counts,
                h.corner_masks,
                h.rows,
                h.control,
                a.vertex_degrees,
            ]
        self.topology = [(x, x.clone()) for x in inputs]
        self.rigid_diagonal: gpu.Tensor | None = None
        self.load: Callable[[], None] | None = None
        body = solver.body_transition
        if body is not None:
            r = body.data
            self.rigid_diagonal = r.diagonal.clone()
            self.load = gpu.BoundLaunch(
                solver_kernels().refinement_ops.kernel.refinement_body_load,
                r.trial.as_cute(2),
                r.inertia.as_cute(2),
                r.parameters.as_cute(2),
                r.basis.as_cute(3),
                r.mode.as_cute(0),
                r.rhs.as_cute(2),
                1.0 / a.initial_dt**2,
            )
        self.bind_force()

    def bind_force(self) -> None:
        a, g = self.solver.assembly, self.solver.integration
        self.force: Callable[[], None] | None = None
        if a.data.nt:
            self.force = gpu.BoundLaunch(
                solver_kernels().assembly.element_material.kernel.refinement_forces(
                    a.material.reinforced
                ),
                a.data.forces.as_cute(1),
                a.local.plan.elements.as_cute(1),
                g.aligned.as_cute(2),
                a.local.prior0.as_cute(2),
                a.local.prior1.as_cute(2),
                g.integers.as_cute(1),
                g.scalars.as_cute(1),
                a.local.plan.tri_count,
                a.tetrahedral,
            )

    def prepare(self, outer: int, first: int) -> None:
        s = self.solver
        self.reuse = outer % self.period != 0
        if self.reuse:
            for tensor, saved in self.topology:
                tensor.copy_(saved)
            for launch in s.states[TransitionPhase.TRIAL_BIND]:
                launch()
        else:
            s.refresh_outer(first)
            for tensor, saved in self.topology:
                saved.copy_(tensor)
        s.assemble_outer(first)

    def bulk(self) -> None:
        s = self.solver
        a = s.assembly
        if self.reuse:
            if self.force is not None:
                self.force()
            if self.load is not None:
                assert s.body_transition is not None and self.rigid_diagonal is not None
                s.body_transition.data.diagonal.copy_(self.rigid_diagonal)
                self.load()
        else:
            a.prepare_bulk()
            if s.body_transition is not None:
                assert self.rigid_diagonal is not None
                s.body_transition.call_bulk()
                self.rigid_diagonal.copy_(s.body_transition.data.diagonal)

    def restart_trial(self) -> None:
        s = self.solver
        s.integration.trial.copy_(s.integration.anchor)
        if s.body_transition is not None:
            r = s.body_transition.data
            r.trial.copy_(r.anchor)
