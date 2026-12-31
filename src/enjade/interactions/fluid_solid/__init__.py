"""Bind staggered boundary impulses to their solid recipients once per generation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import fluid_solid_kernels
from enjade.core.contracts import Interaction

if TYPE_CHECKING:
    from enjade.core.budget import MeshBudget
    from enjade.core.capabilities import CouplingBoundary, CouplingWorld


class FluidCoupling(Interaction):
    @property
    def history(self) -> gpu.Tensor | None:
        return self._history

    channels = frozenset(("fluid", "body", "fem", "rod", "mpm", "plane"))

    def __init__(
        self, world: CouplingWorld, boundary: CouplingBoundary, budget: MeshBudget
    ) -> None:
        receivers = {key for d in world.domains for key in d.fields}
        if world.model.bodies:
            receivers.add("body")
        if len(world.model.planes):
            receivers.add("plane")
        if world.rod is not None:
            receivers.add("rod")
        super().__init__(frozenset(receivers | {"fluid"}))
        self._history = boundary.prev
        self.responses = {
            force: tuple(self._bind_feedback(world, boundary, budget, force))
            for force in (boundary.impulse, boundary.guess, boundary.residual)
            if force is not None
        }
        boundary.responses = self.responses

    def _bind_feedback(
        self,
        world: CouplingWorld,
        boundary: CouplingBoundary,
        budget: MeshBudget,
        force: gpu.Tensor,
    ) -> Iterator[gpu.BoundLaunch]:
        kernels = fluid_solid_kernels().coupling_ops.kernel
        from enjade.core.fields.spec import Field

        assert world is not None and boundary.now is not None
        if world.rod is not None:
            yield world.rod.bind_feedback(force)
        nv = boundary.boundary_vertices
        workers = budget.workers(nv)
        m = world.model.mpm
        if m is not None and boundary.shell_count:
            count = boundary.shell_count
            yield gpu.BoundLaunch(
                kernels.particle_feedback,
                force.cute_flat,
                m.v.cute_flat,
                m.mass.cute_flat,
                boundary.owner.cute_flat,
                boundary.now.cute_flat,
                m.x.cute_flat,
                m.G.cute_flat,
                m.settings.nodes,
                m.settings.spacing,
                nv - 6 * count,
                count,
                budget.workers(count),
            )
        fem = world.model.material_slice("fem")
        assert fem.start is not None and fem.stop is not None
        if fem.stop > fem.start:
            # Bind the same live mass and mobility rows used by the solid solve.
            w = world
            mass = w.scalars[int(w.header[Field.particle_mass]) :][: w.n]
            flags = w.integers[int(w.header[Field.particle_flags]) :][: w.n]
            yield gpu.BoundLaunch(
                kernels.feedback,
                force.cute_flat,
                w.velocity.cute_flat,
                mass.cute_flat,
                flags.cute_flat,
                fem.start,
                fem.stop,
                budget.workers(fem.stop - fem.start),
            )
        if boundary.affine is not None:
            assert isinstance(boundary.owner, gpu.Tensor)
            args = (
                force.cute_flat,
                world.body_velocity.cute_flat,
                boundary.owner.cute_flat,
                boundary.affine.cute_flat,
            )
            if world.body_dofs == 12:
                yield gpu.BoundLaunch(kernels.affine, *args, nv, workers)
            else:
                assert boundary.inverse_inertia is not None
                yield gpu.BoundLaunch(
                    kernels.rigid,
                    *args,
                    world.body_pose.cute_flat,
                    world.body_rotation_rate.cute_flat,
                    boundary.inverse_inertia.cute_flat,
                    nv,
                    workers,
                )
