"""CuTe Cosserat stepping and section-based Hybrid DAT contact."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol
from weakref import ref

import cutlass
import numpy as np
import numpy.typing as npt
from kCuteDSL.core import allow_host_comm
from typing_extensions import disjoint_base

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import fem_kernels
from enjade.core.budget import MeshBudget
from enjade.core.domain import Generation, MotionSamples
from enjade.core.layout.cosserat import CosseratRod, finite_vectors, ring_coordinates
from enjade.core.lifecycle import OwnedGraph, StreamOrder, ordered

if TYPE_CHECKING:
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.joints import JointModel

    class ParticleSettings(Protocol):
        @property
        def dt(self) -> float: ...
        @property
        def gravity(self) -> tuple[float, float, float]: ...

    class ParticleModel(Protocol):
        @property
        def settings(self) -> ParticleSettings: ...

    class PackedRodModel(Protocol):
        @property
        def rod_sections(self) -> tuple[int, int, gpu.Tensor, int] | None: ...

    type ModelBuilder[MeshT, ParticleT, ContactT] = Callable[
        [
            RodState,
            MeshT | None,
            ParticleT | None,
            Sequence[BodyModel],
            Sequence[JointModel],
            bool,
            npt.ArrayLike | gpu.Tensor,
            ContactT | None,
        ],
        object,
    ]


@dataclass(slots=True)
class Chain:
    longest: int
    mixed: bool
    cached: bool
    workers: int = 0
    assembly_workers: int = 0


def _properties(r: CosseratRod) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    m = r.material
    law = (
        *r.stiffness,
        m.yield_strain or 0,
        m.yield_curvature or 0,
        m.yield_twist or 0,
    )
    return np.column_stack(
        (
            r.mass,
            r.inertia,
            np.r_[r.length, 0.0],
            r.pinned,
            np.broadcast_to(law, (len(r.mass), len(law))),
        )
    )


def _surface(
    x: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    R: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
    ring: np.ndarray[tuple[int, ...], np.dtype[np.float64]],
) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
    return (x[:, None, :] + ring @ R.swapaxes(1, 2)).reshape(-1, 3)


class _RodGraph(OwnedGraph["RodState"]):
    def _acquire(self, rod: RodState) -> None:
        rod.check_bindings()
        rod.stream_order.acquire()


@disjoint_base
class RodState:
    """Section state and bound CuTe operations. No frame or graph owner."""

    gravity: npt.NDArray[np.float64]
    rods: tuple[CosseratRod, ...]
    graph: gpu.Graph
    stream_order: StreamOrder
    _contact_status: gpu.Tensor
    _triangles: gpu.Tensor
    _velocity: gpu.Tensor
    _q: gpu.Tensor

    def schedule_report(self) -> dict[str, object]:
        return {
            "strands": len(self.rods),
            "sections": self.n,
            "workers": self.chain.workers,
            "assembly_workers": self.chain.assembly_workers,
            "cached": bool(self.chain.cached),
        }

    def __init__[MeshT, ParticleT: ParticleModel, ContactT](
        self,
        rod: CosseratRod | list[CosseratRod] | tuple[CosseratRod, ...],
        dt: float,
        *,
        iterations: int | None = None,
        mixed_precision: bool = False,
        contact: bool = False,
        ground: bool = False,
        sides: int = 8,
        mesh: MeshT | None = None,
        mpm: ParticleT | None = None,
        mesh_gravity: npt.ArrayLike | None = None,
        obstacles: Sequence[BodyModel] = (),
        joints: Sequence[JointModel] = (),
        sweeps: int | None = None,
        inner: int | None = None,
        _compile: bool = False,
        _builder: ModelBuilder[MeshT, ParticleT, ContactT] | None = None,
        _packed: PackedRodModel | None = None,
        _planes: npt.ArrayLike | gpu.Tensor = (),
        _contact: ContactT | None = None,
    ) -> None:
        coupled = bool(
            contact
            or ground
            or mesh is not None
            or obstacles
            or mpm is not None
            or _packed
        )
        if coupled:
            if sweeps is not None and iterations is not None and sweeps != iterations:
                raise ValueError(
                    "Use one outer iteration budget for the coupled system"
                )
            sweeps = iterations if iterations is not None else sweeps
        elif inner is not None or sweeps is not None:
            raise ValueError("Standalone PCR uses iterations, without a PCG budget")
        iterations = 5 if iterations is None else iterations
        self.rods = tuple(rod) if isinstance(rod, (list, tuple)) else (rod,)
        if (
            not self.rods
            or not np.isfinite(dt)
            or dt <= 0
            or type(iterations) != int
            or iterations < 1
            or type(sides) != int
            or sides < 3
        ):
            raise ValueError("Invalid rod or integration settings")
        if joints and not obstacles:
            raise ValueError("Provide bodies for the articulated joints")
        if type(mixed_precision) is not bool:
            raise ValueError("mixed_precision must be boolean")
        if mesh_gravity is None:
            mesh_gravity = (0.0, 0.0, 0.0) if mpm is None else mpm.settings.gravity
        mesh_gravity = tuple(finite_vectors(mesh_gravity, (3,)))
        if mpm is not None and (
            dt != mpm.settings.dt
            or not np.allclose(mesh_gravity, mpm.settings.gravity, rtol=0, atol=1e-9)
        ):
            raise ValueError("Rod world and MPM must use the same dt and mesh gravity")
        self.iterations = iterations
        self.sides = sides
        self.mesh_gravity = mesh_gravity
        self.sweeps = sweeps
        self.dt = dt
        self.sizes = [r.section_count for r in self.rods]
        self.n = n = sum(self.sizes)
        self._generation: ref[Generation] | None = None
        self.offset = 0
        self.ring = None
        self.k = sides if coupled else 0
        if _packed is not None:
            assert _packed.rod_sections is not None
            _, self.k, self.ring, self.offset = _packed.rod_sections
        self.budget = MeshBudget.device(gpu.device_properties(), 1)
        self.props = gpu.tensor(np.vstack([_properties(r) for r in self.rods]))
        if _packed is None and self.k:
            assert _builder is not None
            self.model = _builder(
                self, mesh, mpm, obstacles, joints, ground, _planes, _contact
            )
        if _compile:
            return
        nodes = gpu.tensor(
            np.vstack(
                [
                    np.column_stack((r.x, r.R.reshape(-1, 9), r.v, r.omega))
                    for r in self.rods
                ]
            )
        )
        rest = gpu.tensor(
            np.vstack([np.vstack((r.rest, np.zeros(6))) for r in self.rods])
        )
        self.initial, self.original = nodes, rest
        self.nodes, self.rest = nodes.clone(), rest.clone()
        self.command_buffer = gpu.empty_like(rest)
        self.load = gpu.empty_like(rest)
        self.gravity_load = gpu.empty_like(rest)
        self.trial = gpu.empty_like(nodes)
        self.status = gpu.zeros(1, dtype="int32")
        self.matrix = gpu.empty((n, 6 * 19 + 7), dtype="float64")
        levels, cached = MeshBudget.section_storage(n, max(self.sizes), coupled)
        self.work = gpu.empty(
            (levels, n, 6, 19), dtype=gpu.float32 if mixed_precision else "float64"
        )
        self.lever = gpu.empty((n, self.k, 3), dtype="float64") if coupled else None
        self.chain = Chain(max(self.sizes), mixed_precision, cached)

    def bind(
        self,
        *,
        generation: Generation | None = None,
        budget: MeshBudget | None = None,
        status: gpu.Tensor | None = None,
        triangles: gpu.Tensor | None = None,
        q: gpu.Tensor | None = None,
        vel: gpu.Tensor | None = None,
        inertia: gpu.Tensor | None = None,
        gravity: gpu.Tensor | None = None,
        access: StreamOrder | None = None,
        rhs: gpu.Tensor | None = None,
        layout: gpu.Tensor | None = None,
    ) -> None:
        coupled = generation is not None
        device_status = self.status
        if generation is not None:
            assert status is not None and triangles is not None and vel is not None
            assert (
                q is not None
                and inertia is not None
                and gravity is not None
                and rhs is not None
            )
            device_status = status
            self._generation = ref(generation)
            self._contact_status = status
            self._triangles = triangles
            self._velocity = vel
            if hasattr(self, "model"):
                del self.model
        else:
            budget = MeshBudget.device(gpu.device_properties(), 1)
        assert budget is not None
        self.budget = budget
        self.chain.workers = budget.resident_workers(budget.warp_grid(self.n))
        self.chain.assembly_workers = budget.workers(self.n, 32, threads=64)
        kernels = fem_kernels().rod.kernel
        n, k = cutlass.Int32(self.n), cutlass.Int32(self.k)
        dt = cutlass.Float64(self.dt)
        workers = cutlass.Int32(min(self.chain.workers, (self.n + 63) // 64))
        self._commit = gpu.BoundLaunch(
            kernels.commit,
            self.props.cute_flat,
            self.nodes.cute_flat,
            self.trial.cute_flat,
            self.rest.cute_flat,
            device_status.cute_flat,
            cutlass.Boolean(coupled),
            dt,
            n,
            workers,
            self.status.cute_flat,
        )
        self._assembly = (
            self.matrix.cute_flat,
            self.props.cute_flat,
            self.nodes.cute_flat,
            self.trial.cute_flat,
            self.rest.cute_flat,
            self.load.cute_flat,
        )
        self._shape = dt, n, k, cutlass.Int32(self.chain.assembly_workers)
        if access is None:
            if coupled:
                raise ValueError("A coupled rod must share its world stream order")
            access = StreamOrder()
        self.stream_order = access
        if generation is not None:
            assert self.ring is not None and self.lever is not None and rhs is not None
            assert (
                q is not None
                and vel is not None
                and inertia is not None
                and gravity is not None
                and status is not None
            )
            self._q = q
            self._assemble = gpu.BoundLaunch(
                kernels.assemble(True),
                *self._assembly,
                self.ring.cute_flat,
                self.lever.cute_flat,
                q.cute_flat,
                inertia.cute_flat,
                rhs.cute_flat,
                (layout if layout is not None else self.status).cute_flat,
                cutlass.Boolean(layout is not None),
                *self._shape,
                self.status.cute_flat,
            )
            self._predict = gpu.BoundLaunch(
                kernels.predict,
                self.props.cute_flat,
                self.nodes.cute_flat,
                self.load.cute_flat,
                self.ring.cute_flat,
                q.cute_flat,
                vel.cute_flat,
                gravity.cute_flat,
                dt,
                n,
                k,
                cutlass.Int32(min(self.chain.workers, (self.n * self.k + 127) // 128)),
            )
            self._fit = gpu.BoundLaunch(
                kernels.fit,
                self.props.cute_flat,
                self.trial.cute_flat,
                self.ring.cute_flat,
                q.cute_flat,
                n,
                k,
                workers,
                self.status.cute_flat,
            )
            self._latch = gpu.BoundLaunch(
                kernels.latch, self.status.cute_flat, cutlass.Int32(1), status.cute_flat
            )
        else:
            longest = self.chain.longest
            # Standalone PCR alternates two banks. Retraction reads the
            # last level directly, without copying its six-vector.
            last = self.work[(longest - 1).bit_length() % 2]
            assemble = gpu.BoundLaunch(
                kernels.assemble(False),
                *self._assembly,
                None,
                None,
                None,
                None,
                None,
                None,
                cutlass.Boolean(False),
                *self._shape,
                self.status.cute_flat,
            )
            direct = gpu.BoundLaunch(
                fem_kernels().rod_direct.kernel.direct_float32
                if self.chain.mixed
                else fem_kernels().rod_direct.kernel.direct_float64,
                self.matrix.cute_flat,
                self.work.cute_flat,
                self.status.cute_flat,
                n,
                cutlass.Int32(longest),
                cutlass.Int32(self.chain.workers),
            )
            retract = gpu.BoundLaunch(
                kernels.retract(self.chain.mixed),
                self.props.cute_flat,
                self.trial.cute_flat,
                last.cute_flat,
                n,
                workers,
                self.status.cute_flat,
            )
            self.graph = _RodGraph(self)

            def record_commands():
                self.trial.copy_(self.nodes)
                for _ in range(self.iterations):
                    assemble()
                    direct()
                    retract()
                self._commit()

            self.graph.capture(record_commands)
        if not hasattr(self, "gravity"):
            self.set_load()
        self.frames = 0

    @property
    @ordered
    def faces(self) -> npt.NDArray[np.generic]:
        self.check_bindings()
        count = 2 * self.n * self.k - 4 * len(self.sizes)
        return gpu.host_array(self._triangles[:count]) - self.offset

    def surface(self) -> npt.NDArray[np.float64]:
        return np.vstack(
            [
                _surface(
                    r.x, r.R, ring_coordinates(self.sides, 0.98 * r.material.radius)
                )
                for r in self.rods
            ]
        )

    def set_ring_state(self, positions: gpu.Tensor, velocities: gpu.Tensor) -> None:
        """Recover the six section coordinates and their rates from rigid rings."""
        self.check_bindings()
        assert self._generation is not None and self.ring is not None
        span = slice(self.offset, self.offset + self.n * self.k)
        with allow_host_comm(
            reason="Reconstruct rod frames for an explicit user ring-state edit"
        ):
            q, v = (
                a[span].numpy().astype(float).reshape(self.n, self.k, 3)
                for a in (positions, velocities)
            )
        # Contact velocities are finite differences of FP32 chords. Preserve
        # the exact section state when editing other vertices in the world.
        with allow_host_comm(
            reason="Reconstruct rod frames for an explicit user ring-state edit"
        ):
            old_q, old_v = (
                a[: self.n * self.k].numpy().reshape(q.shape)
                for a in (self._q, self._velocity)
            )
        same_q = (old_q == q).all(axis=(1, 2))
        same_v = (old_v == v).all(axis=(1, 2))
        if same_q.all() and same_v.all():
            return
        with allow_host_comm(
            reason="Reconstruct rod frames for an explicit user ring-state edit"
        ):
            ring = self.ring.numpy(expected=np.float64).reshape(q.shape)
        x, velocity = q.mean(1), v.mean(1)
        # Fit the two in-plane directors and complete a proper rotation.
        u, _, vt = np.linalg.svd(
            (q - x[:, None]).transpose(0, 2, 1) @ ring[:, :, :2], full_matrices=False
        )
        axes = u @ vt
        rotation = np.dstack((axes, np.cross(axes[:, :, 0], axes[:, :, 1])))
        lever = ring @ rotation.transpose(0, 2, 1)
        spin = np.asarray(
            np.cross(lever, v - velocity[:, None]).sum(1), dtype=np.float64
        )
        inertia = np.asarray(
            np.eye(3) * (lever**2).sum((1, 2))[:, None, None]
            - lever.transpose(0, 2, 1) @ lever,
            dtype=np.float64,
        )
        omega = np.linalg.solve(inertia, spin[..., None])[..., 0]
        if not np.allclose(
            q, x[:, None] + lever, atol=1e-6, rtol=1e-6
        ) or not np.allclose(
            v[~same_v],
            (velocity[:, None] + np.cross(omega[:, None], lever))[~same_v],
            atol=1e-6,
            rtol=1e-6,
        ):
            raise ValueError("Rod rings require rigid section positions and velocities")
        nodes = np.column_stack((x, rotation.reshape(-1, 9), velocity, omega))
        with allow_host_comm(
            reason="Reconstruct rod frames for an explicit user ring-state edit"
        ):
            previous = self.nodes.numpy()
        nodes[same_q, :12] = previous[same_q, :12]
        nodes[same_v, 12:] = previous[same_v, 12:]
        pins = np.concatenate([r.pinned for r in self.rods])
        if pins.any():
            with allow_host_comm(
                reason="Reconstruct rod frames for an explicit user ring-state edit"
            ):
                fixed = self.initial.numpy()[pins]
            if not np.allclose(nodes[pins], fixed, atol=1e-5):
                raise ValueError("Cannot move a pinned rod section")
            nodes[pins] = fixed
        self.nodes.copy_(nodes)

    def assemble(self) -> None:
        self._fit()
        self._assemble()

    def run_stage(self, stage: int) -> None:
        if stage == 0:
            self.trial.copy_(self.nodes)
            self._predict()
        else:
            self._fit()
            self._commit()
            self._latch()

    def bind_feedback(self, force: gpu.Tensor) -> gpu.BoundLaunch:
        return gpu.BoundLaunch(
            fem_kernels().rod.kernel.feedback,
            force[self.offset :].cute_flat,
            self.nodes.cute_flat,
            self._q.cute_flat,
            self.props.cute_flat,
            cutlass.Int32(self.n),
            cutlass.Int32(self.k),
            cutlass.Int32(min(self.chain.workers, (self.n + 127) // 128)),
        )

    def motion_samples(self) -> MotionSamples:
        return MotionSamples(
            self.nodes[:, :3], self.nodes[:, 12:15], self.initial[:, :3]
        )

    @property
    @ordered
    def mass(self) -> npt.NDArray[np.float64]:
        with allow_host_comm(reason="Export the requested rod nodal mass array"):
            return self.props.numpy(expected=np.float64)[:, 0]

    @property
    @ordered
    def forces(self) -> npt.NDArray[np.generic]:
        with allow_host_comm(reason="Export the requested rod force commands"):
            return self.command_buffer.numpy()[:, :3]

    @property
    @ordered
    def torques(self) -> npt.NDArray[np.generic]:
        with allow_host_comm(reason="Export the requested rod torque commands"):
            return self.command_buffer.numpy()[:, 3:]

    def _section_load(
        self, commands: gpu.Tensor, props: gpu.Tensor, load: gpu.Tensor
    ) -> None:
        gx, gy, gz = map(cutlass.Float64, self.gravity)
        fem_kernels().rod.kernel.section_load(
            commands.cute_flat,
            props.cute_flat,
            load.cute_flat,
            gx,
            gy,
            gz,
            self.budget.workers(len(load)),
            gpu.current_stream().native_handle,
        )

    def prepare_command(self, values: gpu.Tensor | npt.ArrayLike) -> gpu.Tensor:
        from enjade.core.layout.mesh import tensor, validate_array

        shape = self.n, 3
        if not isinstance(values, gpu.Tensor):
            return gpu.tensor(finite_vectors(values, shape))
        values = tensor(values.contiguous(), "float64")
        validate_array(values)
        if values.shape == shape:
            return values
        if len(values.shape) > 2 or np.broadcast_shapes(shape, values.shape) != shape:
            raise ValueError("Expected one force or torque vector per rod section")
        rows, cols = (1,) * (2 - values.ndim) + values.shape
        return values.strided_view(shape, (cols if rows > 1 else 0, int(cols > 1)))

    def set_forces(self, values: gpu.Tensor) -> None:
        self.command_buffer[:, :3].copy_(values)
        self._section_load(self.command_buffer, self.props, self.load)

    @ordered
    def set_load(
        self,
        *,
        forces: gpu.Tensor | npt.ArrayLike = 0.0,
        torques: gpu.Tensor | npt.ArrayLike = 0.0,
        gravity: npt.ArrayLike = (0.0, 0.0, -9.81),
    ) -> None:
        self.check_bindings()
        force, torque = self.prepare_command(forces), self.prepare_command(torques)
        gravity = finite_vectors(gravity, (3,))
        if not hasattr(self, "gravity") or not np.array_equal(self.gravity, gravity):
            self.gravity = gravity.copy()
            self._section_load(
                self.command_buffer.zero_(), self.props, self.gravity_load
            )
        self.command_buffer[:, 3:].copy_(torque)
        self.set_forces(force)

    def bound_to(self, generation: Generation) -> bool:
        """Whether this state belongs to the given published bindings."""
        return self._generation is not None and self._generation() is generation

    def check_bindings(self) -> None:
        if self._generation is not None and self._generation() is None:
            raise RuntimeError("Rod bindings changed. Reacquire the current world.")

    def status_value(self) -> gpu.Scalar:
        self.check_bindings()
        with allow_host_comm(
            reason="Check device rod status before returning to the host"
        ):
            error = self.status[:1].item()
        if error:
            raise RuntimeError(
                f"Invalid GPU rod state {error}, reset and refine the step"
            )
        with allow_host_comm(
            reason="Check device rod status before returning to the host"
        ):
            return self._contact_status[2].item() if self._generation is not None else 0

    @ordered
    def check(self) -> None:
        error = self.status_value()
        if error:
            raise RuntimeError(f"Rod contact world failed with status {error}")

    @ordered
    def download(self) -> tuple[CosseratRod, ...]:
        self.check()
        return self.download_state()

    def download_state(self) -> tuple[CosseratRod, ...]:
        with allow_host_comm(
            reason="Export rod nodes and rest state to the host snapshot"
        ):
            nodes = self.nodes.numpy(expected=np.float64)
            rest = self.rest.numpy(expected=np.float64)
        first = 0
        for r, n in zip(self.rods, self.sizes):
            y = nodes[first : first + n]
            r.x = y[:, :3].copy()
            r.R = y[:, 3:12].reshape(-1, 3, 3).copy()
            r.v = y[:, 12:15].copy()
            r.omega = y[:, 15:].copy()
            r.rest = rest[first : first + n - 1].copy()
            first += n
        if self._generation is not None:
            with allow_host_comm(
                reason="Export rod nodes and rest state to the host snapshot"
            ):
                self.vertices = self._q[: self.n * self.k].numpy().astype(float)
            self.fit_error = float(
                np.linalg.norm(self.surface() - self.vertices, axis=1).max()
            )
        return self.rods
