"""Runtime rigid-body algorithms and device state ownership."""

from __future__ import annotations

from collections.abc import Callable, Sequence, Sized
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import affine_kernels, rigid_kernels
from enjade.core.layout.body_model import BodyMode
from enjade.core.layout.data import BodyPhase, SurfacePhase
from enjade.core.layout.mesh import gather, tensor
from enjade.core.layout.rigid_data import RigidBodyStateData

if TYPE_CHECKING:
    from numpy.typing import DTypeLike

    from enjade.core.data import AssemblyData, IntegrationData
    from enjade.core.layout.assembly_data import PlaneStateData
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.contact_data import ContactHistoryData, ContactSites
    from enjade.core.layout.joint_data import JointData

    type RigidGeometryCache = dict[
        int | None,
        list[tuple[tuple[npt.NDArray[np.generic], ...], gpu.Tensor, gpu.Tensor]],
    ]

    class RigidGeometry(Protocol):
        @property
        def bodies(self) -> Sequence[BodyModel]: ...
        @property
        def soft_vertex_count(self) -> int: ...
        @property
        def rest(self) -> Sized: ...
        @property
        def planes(self) -> Sized: ...
        @property
        def analytic_collision(self) -> bool: ...

    class RigidWorld(Protocol):
        body_dofs: int
        body_attached: bool
        body_pose: gpu.Tensor
        body_prior: gpu.Tensor
        body_trial: gpu.Tensor
        body_anchor: gpu.Tensor
        body_force: gpu.Tensor
        body_velocity: gpu.Tensor
        body_rotation_rate: gpu.Tensor

        @property
        def input_key(self) -> int | None: ...
        @property
        def contact_sites(self) -> ContactSites | None: ...
        @property
        def model(self) -> RigidGeometry: ...
        def scratch(
            self,
            name: str,
            shape: gpu.Shape,
            dtype: DTypeLike = gpu.float32,
            *,
            sparse: bool = False,
            preserve: bool = False,
        ) -> gpu.Tensor: ...
        def bind_body_target(self, target: gpu.Tensor) -> None: ...

    class RigidBatch(Protocol):
        @property
        def integration(self) -> IntegrationData[gpu.Tensor]: ...
        @property
        def contact_history(self) -> ContactHistoryData[gpu.Tensor]: ...
        @property
        def contact_inputs(self) -> gpu.Tensor: ...
        @property
        def plane_data(self) -> PlaneStateData[gpu.Tensor]: ...
        @property
        def worlds(self) -> Sequence[RigidWorld]: ...
        @property
        def size(self) -> int: ...
        @property
        def rigid_geometry_cache(self) -> RigidGeometryCache: ...


class RigidBodySystemAlgo:
    body_dofs: int
    data: RigidBodyStateData[gpu.Tensor]
    joint_data: JointData[gpu.Tensor] | None

    def initialize_batch(self, batch: RigidBatch) -> None:
        self.call_bulk: Callable[[], None]
        self.reduce: Callable[[], object]
        self.integration = batch.integration
        self.history = batch.contact_history
        self.contact_inputs = batch.contact_inputs
        self.plane_data = batch.plane_data
        self.world = batch.worlds[0]
        self.rigid_geometry_cache = batch.rigid_geometry_cache
        model = batch.worlds[0].model
        self.worlds, self.count = batch.size, len(model.bodies)
        self.soft_n, self.geometry_n = model.soft_vertex_count, len(model.rest)
        self.planes = len(model.planes)
        self.analytic = model.analytic_collision
        mode_ids: dict[str, int] = {
            BodyMode.DYNAMIC: 0,
            BodyMode.KINEMATIC: 1,
            BodyMode.STATIC: 2,
        }
        self.data.mode = gpu.tensor(
            [mode_ids[body.mode] for body in model.bodies], dtype=gpu.int32
        )
        self.data.force = self.world.body_force.view(1, self.count, 3)
        self.allocate_surface()
        del self.rigid_geometry_cache

    def initial_poses(self) -> gpu.Tensor:
        bodies = self.world.model.bodies
        return gpu.tensor(
            [[np.r_[body.translation, body.quaternion] for body in bodies]],
            dtype=gpu.float32,
        )

    def allocate_surface(self) -> None:
        model = self.world.model
        points = tuple(body.solver_coordinates for body in model.bodies)
        key = self.world.input_key
        cached = None
        if key in self.rigid_geometry_cache:
            for saved, device_points, device_ranges in self.rigid_geometry_cache[key]:
                if len(saved) == len(points) and all(
                    a.shape == b.shape
                    and a.dtype == b.dtype
                    and a.tobytes() == b.tobytes()
                    for a, b in zip(saved, points)
                ):
                    cached = device_points, device_ranges
                    break
        if cached is None:
            device_points = gpu.tensor(
                np.concatenate(points)[..., None], dtype=gpu.float32
            )
            ranges = [0]
            for body in model.bodies:
                ranges.append(ranges[-1] + body.slot_count)
            device_ranges = gpu.tensor(ranges, dtype="int32")
            cached = device_points, device_ranges
            self.rigid_geometry_cache.setdefault(key, []).append(
                (tuple(p.copy() for p in points), device_points, device_ranges)
            )
        self.data.points, self.data.ranges = cached
        chunks = self.geometry_n - self.soft_n
        self.data.chunks = gpu.empty((chunks, 2), dtype="int32")
        allocate = gpu.zeros if self.body_dofs == 6 else gpu.empty
        # Body kernels only write rigid vertices; soft vertices need zero curvature.
        shape = (self.worlds, self.geometry_n, 5)
        self.data.curve = self.world.scratch("body_curve", shape).zero_()
        self.data.plane_tangent = gpu.zeros(
            (
                self.worlds,
                chunks if self.planes else 1,
                6 * max(1, self.planes) if model.analytic_collision else 6,
            )
        )
        self.data.inverse = allocate(
            (self.count, self.body_dofs, self.body_dofs, self.worlds)
        )

    def attach(self) -> None:
        world = self.world
        del self.world
        sites = world.contact_sites
        if sites is not None:
            self.data.chunks = gather(self.data.chunks, sites.slots)
        # Affine systems reduce directly by contact slot. The six-DOF
        # matrix assembly reads partials by the original geometry index.
        if self.body_dofs == 12:
            self.contact_ranges = self.data.ranges if sites is None else sites.ranges
            self.data.partial = gpu.empty((self.worlds, len(self.data.chunks), 90))
        else:
            self.data.partial = gpu.zeros(
                (self.worlds, self.geometry_n - self.soft_n, 27)
            )
        self.joint_data = None
        if world.body_attached and world.body_dofs == self.body_dofs:
            # A material edit only shifts the rigid geometry offset. Bind the
            # original state after initializing the new chunk descriptors.
            for key, field in (
                ("committed", "pose"),
                ("prior", "prior"),
                ("trial", "trial"),
                ("anchor", "anchor"),
                ("target", "target"),
                ("velocity", "velocity"),
            ):
                value = getattr(world, "body_" + field)
                setattr(self.data, key, value.view(1, *value.shape))
            if self.body_dofs == 6:
                self.data.rdot = world.body_rotation_rate.view(1, self.count, 3, 3)
            return
        world.body_dofs = self.body_dofs
        world.body_pose = self.data.committed[0]
        world.body_prior = self.data.prior[0]
        world.bind_body_target(self.data.target[0])
        world.body_trial = self.data.trial[0]
        world.body_anchor = self.data.anchor[0]
        world.body_force = self.data.force[0]
        world.body_velocity = self.data.velocity[0]
        world.body_attached = True
        if self.body_dofs == 6:
            world.body_rotation_rate = self.data.rdot[0]

    def bind_assembly(self, assembly: AssemblyData[gpu.Tensor]) -> None:
        self.assembly = assembly
        native = rigid_kernels()
        d, state = self.data, self.integration
        rigid = self.body_dofs == 6
        kernel = native.body.kernel.body_state if rigid else native.affine.kernel.state

        def arguments():
            assert d.prior is not None
            if rigid:
                body = (
                    d.inertia.as_cute(2),
                    d.velocity.as_cute(2),
                    d.force.as_cute(2),
                    d.params.as_cute(2),
                    d.rdot.as_cute(3),
                    d.mode.as_cute(0),
                )
            else:
                body = (
                    d.velocity.as_cute(2),
                    d.inertia.as_cute(2),
                    d.force.as_cute(2),
                    d.parameters.as_cute(2),
                    d.mode.as_cute(0),
                    d.basis.as_cute(3),
                )
            return (
                d.committed.as_cute(2),
                d.prior.as_cute(2),
                d.anchor.as_cute(2),
                d.trial.as_cute(2),
                d.target.as_cute(2),
                *body,
                d.factor.as_cute(1),
                d.motion.as_cute(2),
                state.integers.as_cute(1),
                state.scalars.as_cute(1),
                state.status.as_cute(1),
                state.gravity.as_cute(1),
                assembly.displacement.as_cute(2),
                assembly.diagnostic.as_cute(1),
            )

        self.states = {
            phase.value: gpu.BoundLaunch.from_arguments(kernel(phase.value), arguments)
            for phase in BodyPhase
            if rigid or phase != BodyPhase.BEGIN
        }

    def initialize(self) -> None:
        if len(self.data.chunks):
            self.assemble_contact()
        self.reduce()

    def bind_surfaces(self) -> None:
        native = rigid_kernels()
        data = self.data
        integration = self.integration
        history = self.history
        plane_data = self.plane_data
        contact_inputs = self.contact_inputs
        assembly = self.assembly
        analytic = self.analytic
        body_dofs = self.body_dofs

        def contact_args():
            d, state, plane = data, integration, plane_data
            assert d.prior is not None and d.points is not None
            assert plane.compliance is not None and plane.tangent_compliance is not None
            return (
                history.ids.as_cute(2),
                history.weights.as_cute(2),
                history.data.as_cute(2),
                contact_inputs.as_cute(2),
                assembly.contact_sources.as_cute(1),
                state.integers.as_cute(1),
                state.positions.as_cute(2),
                d.trial.as_cute(2),
                d.points.as_cute(2),
                state.scalars.as_cute(1),
                d.plane_tangent.as_cute(2),
                d.prior.as_cute(2),
                plane.table.as_cute(2),
                plane.active.as_cute(2),
                plane.state.as_cute(3),
                plane.compliance.as_cute(2),
                plane.tangent_compliance.as_cute(3),
                d.chunks.as_cute(1),
                assembly.contact_ends.as_cute(1),
                d.partial.as_cute(2),
            )

        self.assemble_contact = gpu.BoundLaunch.from_arguments(
            native.body.kernel.body_chunks(analytic, body_dofs), contact_args
        )
        if self.geometry_n:

            def surface_call(phase: SurfacePhase) -> tuple[Callable[[], None], ...]:
                def arguments():
                    assert data.points is not None
                    pose = data.trial if phase == SurfacePhase.TRIAL else data.anchor
                    output = (
                        integration.trial
                        if phase == SurfacePhase.TRIAL
                        else integration.anchor
                    )
                    return (
                        data.points.as_cute(2),
                        pose.as_cute(2),
                        data.motion.as_cute(2),
                        data.curve.as_cute(2),
                        integration.integers.as_cute(1),
                        integration.positions.as_cute(2),
                        integration.displacement.as_cute(2),
                        integration.aligned.as_cute(2),
                        integration.scalars.as_cute(1),
                        output.as_cute(2),
                    )

                return (
                    gpu.BoundLaunch.from_arguments(
                        native.body.kernel.body_points(
                            2 if phase == SurfacePhase.CURVE else 0, body_dofs
                        ),
                        arguments,
                    ),
                )

            stages = [
                surface_call(phase)
                for phase in (
                    SurfacePhase.TRIAL,
                    SurfacePhase.ANCHOR,
                    SurfacePhase.CURVE,
                )
            ]
            self.trial_calls, self.anchor_calls, self.curve_calls = stages
        else:
            self.trial_calls = self.anchor_calls = self.curve_calls = ()


class RigidBody6DAlgo(RigidBodySystemAlgo):
    body_dofs: int = 6

    def __init__(self, batch: RigidBatch | None = None) -> None:
        self.data = RigidBodyStateData()
        if batch is None:
            return
        self.initialize_batch(batch)
        W, B = self.worlds, self.count
        self.data.mass_matrix = gpu.zeros((B, 10, W), device="cuda")

        bodies = batch.worlds[0].model.bodies
        self.data.committed = self.initial_poses()
        self.data.prior = self.data.committed.clone()
        self.data.trial = self.data.committed.clone()
        self.data.anchor = self.data.committed.clone()
        self.data.target = self.data.committed.clone()
        self.data.velocity = gpu.tensor(
            np.asarray([[body.velocity for body in bodies]])
        )
        self.data.rdot = gpu.empty((W, B, 3, 3))
        self.data.params = gpu.tensor(
            [[np.r_[body.mass, body.inertia.ravel()] for body in bodies]],
            dtype=gpu.float32,
        )
        self.data.inertia = gpu.zeros((W, B, 12), device="cuda")
        self.data.motion = gpu.zeros((W, B, 6), device="cuda")
        self.data.factor = gpu.ones((W, B), device="cuda")
        pose = tensor(self.data.committed, "float32")
        angular = gpu.tensor(np.asarray([[body.angular_velocity for body in bodies]]))
        rigid_kernels().body.kernel.initialize_6d(
            pose.as_cute(2),
            angular.as_cute(2),
            self.data.rdot.as_cute(3),
            self.data.ranges.as_cute(0),
            self.data.chunks.as_cute(1),
            gpu.current_stream().native_handle,
        )
        self.attach()

    def bind_assembly(self, assembly: AssemblyData[gpu.Tensor]) -> None:
        super().bind_assembly(assembly)
        native = rigid_kernels().body.kernel
        data = self.data
        integration = self.integration
        joint = self.joint_data

        def inertia_args():
            return (
                integration.scalars.as_cute(1),
                integration.integers.as_cute(1),
                data.trial.as_cute(2),
                data.params.as_cute(2),
                data.mass_matrix.as_cute(2),
                data.inertia.as_cute(2),
            )

        def joint_args():
            if joint is None:
                return None, None, None
            return (
                joint.offsets.as_cute(0),
                joint.partial.as_cute(2),
                joint.entries.as_cute(0),
            )

        def reduce_args():
            return (
                *inertia_args(),
                data.ranges.as_cute(0),
                data.partial.as_cute(2),
                *joint_args(),
                assembly.displacement.as_cute(2),
                data.mode.as_cute(0),
                data.inverse.as_cute(3),
                assembly.residual.as_cute(2),
                assembly.diagnostic.as_cute(1),
            )

        def bulk_args():
            return (
                data.mode.as_cute(0),
                *inertia_args(),
                *joint_args(),
                assembly.bulk_diagonal.as_cute(1),
                assembly.displacement.as_cute(2),
                assembly.diagnostic.as_cute(1),
            )

        self.reduce = gpu.BoundLaunch.from_arguments(
            native.body_reduce(joint is not None), reduce_args
        )
        self.call_bulk = gpu.BoundLaunch.from_arguments(
            native.body_bulk(joint is not None), bulk_args
        )


class AffineBodiesAlgo(RigidBodySystemAlgo):
    body_dofs: int = 12

    def __init__(self, batch: RigidBatch | None = None) -> None:
        self.data = RigidBodyStateData()
        if batch is None:
            return
        self.initialize_batch(batch)
        worlds, bodies = self.worlds, self.count
        self.data.committed = gpu.empty(
            (worlds, bodies, 12), dtype="float32", device="cuda"
        )
        self.data.prior = gpu.empty_like(self.data.committed)
        self.data.trial = gpu.empty_like(self.data.committed)
        self.data.anchor = gpu.empty_like(self.data.committed)
        self.data.target = gpu.empty_like(self.data.committed)
        self.data.velocity = gpu.empty_like(self.data.committed)
        self.data.inertia = gpu.empty_like(self.data.committed)
        self.data.motion = gpu.empty_like(self.data.committed)
        self.data.factor = gpu.empty((worlds, bodies), dtype="float32", device="cuda")
        self.data.basis = gpu.empty(
            (worlds, bodies, 12, 12), dtype="float32", device="cuda"
        )
        body_models = batch.worlds[0].model.bodies
        self.data.parameters = gpu.tensor(
            [
                [
                    np.r_[b.mass, b.inertia.ravel(), b.orthogonality_energy]
                    for b in body_models
                ]
            ],
            dtype="float32",
        )
        self.data.diagonal = gpu.empty((worlds, bodies, 4, 4, 3, 3))
        self.data.rhs = gpu.empty((worlds, bodies, 12))
        self.data.direction = gpu.zeros((worlds, bodies, 12))
        self.data.initial_pose = self.initial_poses()
        self.data.initial_twist = gpu.tensor(
            [[np.r_[b.velocity, b.angular_velocity] for b in body_models]],
            dtype="float32",
        )
        d = self.data
        assert d.prior is not None
        rigid_kernels().affine.kernel.initialize_affine(
            d.initial_pose.as_cute(2),
            d.initial_twist.as_cute(2),
            d.committed.as_cute(2),
            d.prior.as_cute(2),
            d.trial.as_cute(2),
            d.anchor.as_cute(2),
            d.target.as_cute(2),
            d.inertia.as_cute(2),
            d.motion.as_cute(2),
            d.velocity.as_cute(2),
            d.basis.as_cute(3),
            d.factor.as_cute(1),
            d.ranges.as_cute(0),
            d.chunks.as_cute(1),
            gpu.current_stream().native_handle,
        )
        self.attach()
        del self.data.initial_pose, self.data.initial_twist

    def bind_assembly(self, assembly: AssemblyData[gpu.Tensor]) -> None:
        super().bind_assembly(assembly)
        native = affine_kernels()
        data = self.data
        integration = self.integration
        joint_data = self.joint_data

        def complete_args():
            return (
                data.mode.as_cute(0),
                data.basis.as_cute(3),
                data.rhs.as_cute(2),
                data.diagonal.as_cute(5),
                data.inverse.as_cute(3),
                self.contact_ranges.as_cute(0),
                data.partial.as_cute(2),
                assembly.diagnostic.as_cute(1),
            )

        def assembly_args():
            return (
                data.trial.as_cute(2),
                data.parameters.as_cute(2),
                data.inertia.as_cute(2),
                data.mode.as_cute(0),
                data.basis.as_cute(3),
                data.rhs.as_cute(2),
                data.diagonal.as_cute(5),
                data.inverse.as_cute(3),
                self.contact_ranges.as_cute(0),
                data.partial.as_cute(2),
                integration.integers.as_cute(1),
                integration.scalars.as_cute(1),
                assembly.diagnostic.as_cute(1),
                assembly.displacement.as_cute(2),
                joint_data.offsets.as_cute(0) if joint_data is not None else None,
                joint_data.entries.as_cute(0) if joint_data is not None else None,
                joint_data.partial.as_cute(2) if joint_data is not None else None,
            )

        self.call_bulk = gpu.BoundLaunch.from_arguments(
            native.kernel.assembly_bsr_affine_bulk(joint_data is not None),
            lambda: (*assembly_args(), assembly.bulk_diagonal.as_cute(1)),
        )
        self.reduce = gpu.BoundLaunch.from_arguments(
            native.kernel.assembly_bsr_affine_complete, complete_args
        )
