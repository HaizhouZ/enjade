"""GPU ST-FLIP with optional gas transport and iterative mesh coupling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass, fields
from functools import partial
from typing import TYPE_CHECKING, Never, Protocol, TypeVar
from weakref import ref

import numpy as np
import numpy.typing as npt
from kCuteDSL.core import allow_host_comm
from typing_extensions import disjoint_base

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import fluid_kernels, fluid_solid_kernels
from enjade.core.domain import MotionSamples
from enjade.core.lifecycle import StreamOrder
from enjade.core.particle_diagnostics import ENERGY_STAGES, components

if TYPE_CHECKING:
    from cutlass import cute

    from enjade.core.budget import MeshBudget
    from enjade.core.capabilities import FlowCheckpoint, FluidBoundary, FluidGeometry


@dataclass(frozen=True)
@disjoint_base
class STFLIPSettings:
    box: tuple[float, float, float]
    dt: float
    spacing: float
    particle_spacing: float
    radius: float
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    pressure_iterations: int = 40
    flip: float = 0.95
    jitter: float = 1.0
    seed: int = 2026
    phase_scale: float = 0.5
    shifts: int = 0
    link_capacity: int = 2097152
    viscosity: float = 0.0  # dynamic viscosity, Pa s
    viscosity_iterations: int = 8
    surface_tension: float = 0.0  # N/m
    contact_angle: float | None = None  # degrees through water
    hysteresis: float = 0.0  # half width in degrees
    wetting_speed: float = 0.01
    air_density: float = 0.0  # kg/m^3, zero selects atmospheric pressure
    coupling_iterations: int = 1
    relaxation: float = 0.5
    sparse: bool = True
    balanced: bool = True
    wall_slip: float | None = None  # Navier slip length, m. None = free slip.
    diagnostics: bool = False
    warm_start: bool = True
    cache_bins: bool = True
    sort_particles: bool = True
    pressure_tolerance: float = 1.0e-5
    polynomial_pcg: bool | None = None  # defaults on for gas
    coupling_tolerance: float = 0.0
    conservative: bool = False  # isolated fluid + mesh, no domain-wall impulse

    if TYPE_CHECKING:
        # The generated constructor accepts inputs normalized before first use.
        def __init__(
            self,
            box: tuple[float, float, float],
            dt: float,
            spacing: float,
            particle_spacing: float,
            radius: float,
            gravity: tuple[float, float, float] | list[float] = ...,
            pressure_iterations: int = ...,
            flip: float = ...,
            jitter: float = ...,
            seed: int = ...,
            phase_scale: float = ...,
            shifts: int = ...,
            link_capacity: int = ...,
            viscosity: float = ...,
            viscosity_iterations: int = ...,
            surface_tension: float = ...,
            contact_angle: float | None = ...,
            hysteresis: float = ...,
            wetting_speed: float = ...,
            air_density: float = ...,
            coupling_iterations: int = ...,
            relaxation: float = ...,
            sparse: bool = ...,
            balanced: bool = ...,
            wall_slip: float | None = ...,
            diagnostics: bool = ...,
            warm_start: bool = ...,
            cache_bins: bool = ...,
            sort_particles: bool = ...,
            pressure_tolerance: float = ...,
            polynomial_pcg: bool | None = ...,
            coupling_tolerance: float = ...,
            conservative: bool = ...,
        ) -> None: ...

    def __post_init__(self):
        # Native launch arguments require Python scalars, including optional settings.
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.generic):
                with allow_host_comm(
                    reason="Convert NumPy settings to Python scalars for the native ABI"
                ):
                    object.__setattr__(self, field.name, value.item())
        object.__setattr__(self, "box", tuple(map(float, self.box)))
        object.__setattr__(self, "gravity", tuple(map(float, self.gravity)))

    def validate(self, simulation: object | None) -> None:
        if (
            min(
                self.dt,
                self.spacing,
                self.particle_spacing,
                self.radius,
                self.phase_scale,
            )
            <= 0
            or not 0 <= self.flip <= 1
            or not 0 <= self.jitter <= 1
            or not 0 <= self.shifts <= 8
            or (self.shifts and self.particle_spacing > self.spacing)
            or self.link_capacity < 1
            or len(self.box) != 3
            or len(self.gravity) != 3
            or min(self.box) <= 2 * self.radius
            or not np.isfinite(
                [
                    *self.box,
                    *self.gravity,
                    self.dt,
                    self.spacing,
                    self.particle_spacing,
                    self.radius,
                    self.phase_scale,
                ]
            ).all()
        ):
            raise ValueError("Invalid ST-FLIP settings")
        theta = self.contact_angle
        if (
            not all(
                type(i) is int and i > 0
                for i in (
                    self.viscosity_iterations,
                    self.coupling_iterations,
                    self.pressure_iterations,
                )
            )
            or not np.isfinite(
                [
                    self.viscosity,
                    self.surface_tension,
                    self.air_density,
                    self.hysteresis,
                    self.wetting_speed,
                ]
            ).all()
            or min(
                self.viscosity, self.surface_tension, self.air_density, self.hysteresis
            )
            < 0
            or self.wetting_speed <= 0
            or self.air_density > 1000
            or (
                self.wall_slip is not None
                and (not np.isfinite(self.wall_slip) or self.wall_slip < 0)
            )
            or not 0 <= self.pressure_tolerance < 1
            or not 0 <= self.coupling_tolerance < 1
            or (self.conservative and (simulation is None or self.air_density))
            or not 0 < self.relaxation <= 1
            or (
                theta is not None
                and not self.hysteresis < theta < 180 - self.hysteresis
            )
            or (self.hysteresis and theta is None)
            or (theta is not None and not self.surface_tension)
            or (simulation is None and self.coupling_iterations > 1)
        ):
            raise ValueError("Invalid ST-FLIP transport, wetting or coupling options")


@dataclass(slots=True)
class FixedWall:
    points: gpu.Tensor
    owners: gpu.Tensor
    faces: gpu.Tensor
    weights: gpu.Tensor | None
    inverse: gpu.Tensor | None
    template: gpu.Tensor | None


@dataclass(slots=True)
class FlowArgs:
    n: int
    nx: int
    ny: int
    nz: int
    nt: int
    nv: int
    cap: int
    grid_workers: int
    pressure_workers: int
    poly_pcg: bool


class ResetWriter(Protocol):
    def write(
        self,
        dst: gpu.Tensor,
        src: gpu.Tensor | None = None,
        *,
        first: int = 0,
        increment: int = 0,
    ) -> None: ...


class SectionClock(Protocol):
    @property
    def frames(self) -> int: ...

    def check_bindings(self) -> None: ...
    def check(self) -> None: ...


Rod = TypeVar("Rod", bound=SectionClock)


def particle_shells(
    model: FluidGeometry,
    offset: int,
    budget: MeshBudget,
    template: gpu.Tensor,
    local: gpu.Tensor,
    owner: gpu.Tensor,
    faces: gpu.Tensor,
) -> None:
    """Build the octahedra directly from the live MPM contact radii."""
    m = model.mpm
    assert m is not None
    n = len(m.x)
    radius = model.data.collision_thickness[model.material_slice("mpm")]
    assert isinstance(radius, gpu.Tensor)
    fluid_solid_kernels().coupling_ops.kernel.shells(
        radius.cute_flat,
        template.cute_flat,
        local.cute_flat,
        owner.cute_flat,
        faces.cute_flat,
        offset,
        budget.workers(n),
        gpu.current_stream().native_handle,
    )


from enjade.core.geometry.surfaces import body_surfaces


def _fixed_wall(w: FluidBoundary, settings: STFLIPSettings) -> FixedWall:
    """Tessellate fixed local surfaces and upload inertia data once per flow."""
    model = w.model
    planes: list[npt.NDArray[np.float64]] = []
    center = np.asarray(settings.box) / 2
    extent = np.linalg.norm(center) + settings.spacing + settings.radius
    for plane in gpu.host_array(model.planes):
        n: npt.NDArray[np.float64] = plane[:3].astype(float)
        scale = float(np.linalg.norm(n))
        n /= scale
        u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        origin = center + n * (plane[3] / scale - center @ n)
        planes.append(origin + extent * np.array([-u - v, u - v, u + v, v - u]))
    local, added, surface = body_surfaces(model.bodies, settings.spacing, planes=planes)
    inverse = weights = None
    if any(b.mode == "dynamic" for b in model.bodies):
        native = len(model.rest) - model.soft_vertex_count
        body_weights = np.zeros((native + len(added), 4), np.float32)
        first = 0
        for i, body in enumerate(model.bodies):
            rows = np.arange(first, first + body.slot_count)
            first += body.slot_count
            if body.mode != "dynamic":
                continue
            moment = np.eye(3) * np.trace(body.inertia) * 0.5 - body.inertia
            coords = body.solver_coordinates
            if len(added):
                coords = np.vstack((coords, local[added == i]))
                rows = np.r_[rows, native + np.flatnonzero(added == i)]
            body_weights[rows, 0] = 1 / body.mass
            if w.body_dofs == 12:
                body_weights[rows, 1:] = coords @ np.linalg.inv(moment)
            else:
                body_weights[rows, 1:] = coords
        if w.body_dofs == 6:
            inverse = gpu.tensor(
                np.array(
                    [
                        np.linalg.inv(body.inertia)
                        if body.mode == "dynamic"
                        else np.zeros((3, 3))
                        for body in model.bodies
                    ],
                    np.float32,
                )
            )
        weights = gpu.tensor(body_weights)
    template = None
    if model.mpm is not None and model.mpm.settings.particle_radius_ratio:
        template = gpu.tensor(
            [
                [0, 1, 2],
                [1, 3, 2],
                [3, 4, 2],
                [4, 0, 2],
                [1, 0, 5],
                [3, 1, 5],
                [4, 3, 5],
                [0, 4, 5],
            ],
            dtype=gpu.int32,
        )
    return FixedWall(
        points=gpu.tensor(local),
        owners=gpu.tensor(added),
        faces=gpu.tensor(surface),
        weights=weights,
        inverse=inverse,
        template=template,
    )


def _boundary_mesh(
    w: FluidBoundary, fixed: FixedWall, particles: int
) -> tuple[gpu.Tensor, gpu.Tensor, gpu.Tensor, gpu.Tensor | None]:
    """Rebase fixed indices and append MPM shells in the active device views."""
    from enjade.core.layout.mesh import offset_indices, tensor

    model = w.model
    local, faces = fixed.points, fixed.faces
    start = w.n
    end = start + len(local)
    nv = end + 6 * particles
    owner = gpu.empty((nv,), dtype=gpu.int32)
    if model.bodies:
        assert model.data.vertex_body is not None
        owner[:start].copy_(tensor(model.data.vertex_body, gpu.int32))
    else:
        owner[:start].fill_(-1)
    owner[start:end].copy_(fixed.owners)
    affine = None
    if fixed.weights is not None:
        affine = gpu.zeros((nv, 4))
        affine[model.soft_vertex_count : end].copy_(fixed.weights)
    native = tensor(model.collision_triangles(), gpu.int32)
    if not len(faces) and not particles:
        return local, owner, native, affine
    k = len(native) + len(faces)
    tri = gpu.empty((k + 8 * particles, 3), dtype=gpu.int32)
    tri[: len(native)].copy_(native)
    if len(faces):
        tri[len(native) : k].copy_(offset_indices(faces, start))
    points = local
    if particles:
        assert w.mesh_budget is not None and fixed.template is not None
        points = gpu.empty((nv - start, 3))
        points[: len(local)].copy_(local)
        particle_shells(
            model,
            end,
            w.mesh_budget,
            fixed.template,
            points[len(local) :],
            owner[end:],
            tri[k:],
        )
    return points, owner, tri, affine


class FlowKernels[Rod: SectionClock](ABC):
    """Shared MAC grid storage and bound device operations."""

    _bound: bool
    storage: list[gpu.Tensor]
    solid_positions: gpu.Tensor | None

    @abstractmethod
    def is_current(self) -> bool: ...

    def schedule_report(self) -> dict[str, object]:
        return {
            "particles": len(self.x),
            "links": self.args.cap,
            "grid_workers": self.args.grid_workers,
            "pressure_workers": self.args.pressure_workers,
            "resident": True,
            "preconditioners": ("polynomial" if self.args.poly_pcg else "jacobi",),
            "parallel_preconditioning": False,
        }

    def __init__(
        self,
        x: npt.ArrayLike,
        v: npt.ArrayLike,
        settings: STFLIPSettings,
        world: FluidBoundary | None,
        rod: Rod | None,
    ) -> None:
        self.settings = s = settings
        self._iterations = 0
        self.rod: Rod | None = rod
        if rod is not None:
            self._rod_frame = rod.frames
        x, v = np.asarray(x, np.float32), np.asarray(v, np.float32)
        if (
            x.ndim != 2
            or x.shape[1] != 3
            or not len(x)
            or x.shape != v.shape
            or not np.isfinite(x).all()
            or not np.isfinite(v).all()
        ):
            raise ValueError("Expected finite, matching (N,3) initial states")
        s.validate(world if world is not None and world.has_solid else None)
        if (x < 0).any() or (x > s.box).any():
            raise ValueError("Initial particles outside grid")
        if world is None:
            gpu.acquire_gpu_process_lock("cuda")
        self.x = gpu.tensor(x)
        self.v = gpu.tensor(v)
        self.render = self.x.clone()
        self.lag = gpu.zeros(len(x))
        self.initial = (self.x.clone(), self.v.clone())
        self.stream_order = world.stream_order if world is not None else StreamOrder()
        self.stream_order.acquire()
        self.bind_solid(world)
        self.allocate_grid(world)
        self.responses: dict[gpu.Tensor, tuple[gpu.BoundLaunch, ...]] = {}
        self.checkpoint: FlowCheckpoint | None = None

    def bind_solid(self, w: FluidBoundary | None) -> None:
        self.solid = None
        self.solid_positions = None
        self._body_pose = w.body_pose if w is not None and w.model.bodies else None
        self.affine = None
        self.now = self.prev = self.impulse = self.tri = None
        self._boundary = None
        if w is None or (not w.has_solid and not len(w.model.planes)):
            return
        model = w.model
        m = model.mpm
        self.solid_positions = w.position_data
        self.now = w.position_data
        assert w.mesh_budget is not None
        start = len(self.now)
        self.shell_count = (
            len(m.x) if m is not None and m.settings.particle_radius_ratio else 0
        )
        fixed = _fixed_wall(w, self.settings)
        self.inverse_inertia = fixed.inverse
        if (
            model.analytic_collision
            or len(model.planes)
            or self.shell_count
            or fixed.weights is not None
        ):
            points, self.owner, self.tri, self.affine = _boundary_mesh(
                w, fixed, self.shell_count
            )
            if len(points):
                self.now = gpu.empty((len(self.owner), 3))
                self._boundary = gpu.BoundLaunch(
                    fluid_solid_kernels().coupling_ops.kernel.boundary,
                    self.now.cute_flat,
                    points.cute_flat,
                    self.owner.cute_flat,
                    (
                        self._body_pose if self._body_pose is not None else self.now
                    ).cute_flat,
                    (m.x if m is not None else self.now).cute_flat,
                    start,
                    len(self.owner),
                    w.body_pose.shape[1] if model.bodies else 0,
                    w.mesh_budget.workers(len(points)),
                )
                self.sync_boundary()
        else:
            from enjade.core.layout.mesh import tensor

            self.tri = tensor(model.collision_triangles(), gpu.int32)
        self.prev = self.now.clone()
        nv = len(self.now)
        if not len(self.tri) and not (m is not None and not self.shell_count):
            raise ValueError("No surface triangles")
        self.impulse = gpu.zeros((nv, 3))

    def sync_boundary(self) -> None:
        if self._boundary is not None:
            assert self.now is not None and self.solid_positions is not None
            if len(self.solid_positions):
                self.now[: len(self.solid_positions)].copy_(self.solid_positions)
            self._boundary()

    def allocate_grid(self, world: FluidBoundary | None) -> None:
        from enjade.core.budget import MeshBudget

        s = self.settings
        n = len(self.x)
        nv = len(self.now) if self.now is not None else 0
        nt = len(self.tri) if self.tri is not None else 0

        budget = (
            world.mesh_budget
            if world is not None
            else MeshBudget.device(gpu.device_properties(), 1)
        )
        assert budget is not None
        grid, count, links, tiles, order = budget.fluid_storage(s, n, nt)
        self.stats = gpu.zeros(9, dtype="int32")
        self.storage = [
            gpu.zeros((count, 27)),
            gpu.zeros((count, 6)),
            self.stats,
            gpu.empty(count + max(count, n), dtype="int32"),
            gpu.empty(count if nt else 1, dtype="int32"),
            gpu.empty((links, 2), dtype="int32"),
        ]
        self.air = gpu.zeros((count, 3)) if s.air_density else None
        self.tmp = gpu.empty((count, 3)) if s.viscosity else None
        self.normal = (
            gpu.zeros((count, 3)) if s.surface_tension or s.viscosity else None
        )
        self.color = gpu.zeros(count) if s.surface_tension else None
        self.curvature = gpu.zeros(count) if s.surface_tension else None
        self.tiles = gpu.zeros(tiles, dtype="int32") if tiles else None
        self.ledger = (
            gpu.zeros((len(ENERGY_STAGES), 8))
            if s.diagnostics or s.conservative
            else None
        )
        vertical = (
            s.balanced
            and not s.air_density
            and s.gravity[2] < 0
            and not any(s.gravity[:2])
        )
        self.moments = gpu.zeros(count) if vertical else None
        self.head_field = gpu.zeros((count, 4)) if vertical else None
        self.warm = gpu.zeros(count) if s.warm_start else None
        self.order = gpu.zeros(order, dtype="int32") if order else None
        self.multiplier = gpu.zeros(n) if s.shifts and s.balanced else None
        self.centroid = gpu.empty(3, dtype="float64") if s.conservative else None
        self.guess = gpu.zeros((nv, 3)) if s.coupling_iterations > 1 else None
        self.residual = gpu.zeros((nv, 3)) if self.guess is not None else None
        self.cached = gpu.zeros((nv, 3)) if nt and s.cache_bins else None
        self.dirty = gpu.ones(2, dtype="int32") if self.cached is not None else None
        self.iteration = None
        if s.coupling_tolerance and self.guess is not None:
            self.iteration = gpu.zeros(3, dtype="float64")
            self.previous = gpu.empty((nv, 3))
            self.iter_stream = gpu.conditional_stream()
        work, pressure = budget.fluid_grids(count, n, bool(s.air_density))
        self.boundary_vertices: int = nv
        self.args = FlowArgs(
            n=n,
            nx=grid[0],
            ny=grid[1],
            nz=grid[2],
            nt=nt,
            nv=nv,
            cap=links,
            grid_workers=work,
            pressure_workers=pressure,
            poly_pcg=bool(s.air_density)
            if s.polynomial_pcg is None
            else bool(s.polynomial_pcg),
        )
        self._tree: tuple[gpu.Tensor, list[gpu.Tensor]] | None = None
        if nt:
            assert world is not None and self.now is not None and self.tri is not None
            self._tree = world.preparation.tree(self.now, self.tri, 0)
        self._bind_stages(world, budget)
        self.handle = None

    def _bind_stages(self, world: FluidBoundary | None, budget: MeshBudget) -> None:
        self._stages = tuple(self._launches(world, budget))

    def _launches(
        self, world: FluidBoundary | None, budget: MeshBudget
    ) -> Iterator[Callable[[], object]]:
        """Bind once, including any mesh coupling inside a conditional graph."""
        import cutlass

        s, a = self.settings, self.args
        kernels = fluid_kernels()
        coupling = fluid_solid_kernels().coupling_ops.kernel
        transport_particles = kernels.transport_particles.kernel
        transport_wall = kernels.transport_wall.kernel
        transport_height = kernels.transport_height.kernel
        transport_phase = kernels.transport_phase.kernel
        transport_rhs = kernels.transport_rhs.kernel
        transport_components = kernels.transport_components.kernel
        transport_clear = kernels.transport_clear.kernel
        transport_deposit = kernels.transport_deposit.kernel
        transport_ledger = kernels.transport_ledger.kernel
        transport_base = kernels.transport_base.kernel
        faces, cells, counts, active, head, links = self.storage
        sums = counts.view("float32")
        work, pressure = a.grid_workers, a.pressure_workers
        particles, vertices = budget.workers(a.n), budget.workers(a.nv)

        # Only live stages read their optional buffers. Inactive fields borrow
        # existing descriptors of the same scalar type without allocating.
        def floats(buf: gpu.Tensor | None) -> cute.Tensor:
            return (self.x if buf is None else buf).cute_flat

        def integers(buf: gpu.Tensor | None) -> cute.Tensor:
            return (counts if buf is None else buf).cute_flat

        assert not self._bound or world is not None
        fields = (
            *(
                floats(buf)
                for buf in (
                    self.x,
                    self.v,
                    self.render,
                    self.lag,
                    self.prev,
                    self.now,
                    self.impulse,
                )
            ),
            integers(self.tri),
            faces.cute_flat,
            faces.view("int32").cute_flat,
            cells.cute_flat,
            counts.cute_flat,
            sums.cute_flat,
            active.cute_flat,
            head.cute_flat,
            links.cute_flat,
            *(
                floats(buf)
                for buf in (self.air, self.tmp, self.normal, self.color, self.curvature)
            ),
            integers(self.tiles),
            floats(self.ledger),
            floats(self.moments),
            floats(self.head_field),
            floats(self.warm),
            floats(self.cached),
            integers(self.dirty),
            integers(self.order),
            floats(self.multiplier),
            integers(world.count if self._bound and world is not None else None),
            a.n,
            a.nx,
            a.ny,
            a.nz,
            a.nt,
            a.nv,
            s.seed,
            int(self.tiles is not None),
            int(self.order is not None),
            int(self.moments is not None),
            int(s.balanced),
            int(self.cached is not None),
            int(self.warm is not None),
            s.dt,
            s.spacing,
            s.particle_spacing,
            s.radius,
            s.flip,
            s.jitter,
            s.phase_scale,
            *s.box,
            *s.gravity,
            s.viscosity / 1000,
            s.surface_tension,
            float(np.deg2rad(s.contact_angle or 0)),
            float(np.deg2rad(s.hysteresis)),
            s.wetting_speed,
            s.air_density / 1000,
            -1.0 if s.wall_slip is None else s.wall_slip,
        )

        def stage(
            kernel: gpu.NativeKernel, workers: int = work, k: int = 0
        ) -> gpu.BoundLaunch:
            return gpu.BoundLaunch(kernel, *fields, k, workers)

        yield stage(transport_base.begin, 1)
        if self.centroid is not None:
            yield gpu.BoundLaunch(
                coupling.centroid, self.x.cute_flat, self.centroid.cute_flat, a.n
            )
        if self.tiles is not None:
            yield stage(transport_clear.clear)
            yield self.tiles[: (len(self.tiles) + 1) // 2].zero_
        if self.ledger is not None:
            yield self.ledger.zero_
            yield stage(transport_ledger.particles_state, particles, 0)
        if self.tiles is None:
            if self.moments is not None:
                yield self.moments.zero_
                assert self.head_field is not None
                yield self.head_field.zero_
            yield faces.zero_
            yield cells.zero_
        if self.order is not None:
            yield self.order[:1024].zero_
            yield stage(transport_base.histogram, particles)
            yield stage(transport_base.prefix, 1)
            yield stage(transport_base.permute, particles)
        if a.nt:
            if self.cached is not None:
                yield stage(transport_base.changed, vertices)
                yield stage(transport_base.invalidate, max(work, vertices))
            else:
                yield partial(head.fill_, -1)
            assert self.impulse is not None
            yield self.impulse.zero_
            from enjade.core.search import cell_queries

            # Cover a particle substep, MAC half-face, and the cache displacement budget.
            margin = s.radius + s.spacing * (0.751 if self.cached is not None else 0.55)
            assert world is not None and self.tri is not None
            assert (
                self._tree is not None
                and self.prev is not None
                and self.now is not None
            )
            yield from cell_queries(
                budget,
                self._tree,
                self.tri,
                self.prev,
                self.now,
                self.dirty,
                head,
                links,
                counts,
                (a.nx, a.ny, a.nz),
                s.spacing,
                margin,
            )
            if self.cached is not None:
                yield stage(transport_base.remember, 1)
        if self.tiles is not None:
            yield stage(transport_base.mark, particles)
        yield stage(transport_deposit.deposit, budget.warp_grid(a.n))
        yield stage(transport_wall.normalize)
        if self.moments is not None:
            yield stage(transport_height.columns)
            yield stage(transport_height.surface_height)
            yield stage(transport_height.hydrostatic)
        if self.ledger is not None:
            yield stage(transport_ledger.grid_state, work, 1)
            yield stage(transport_ledger.grid_state, work, 2)
        if s.viscosity:
            for k in range(s.viscosity_iterations):
                yield stage(transport_wall.diffuse, work, k)
            yield stage(transport_wall.apply_velocity, work, s.viscosity_iterations)
        if self.ledger is not None:
            yield stage(transport_ledger.grid_state, work, 3)
        if s.surface_tension:
            yield stage(transport_phase.smooth_phase)
            yield stage(transport_wall.normals)
            yield stage(transport_phase.curvature)
            yield stage(transport_phase.tension)
        if self.ledger is not None:
            yield stage(transport_ledger.grid_state, work, 4)
        yield stage(transport_rhs.system_rhs)
        yield stage(transport_components.components, pressure)
        yield stage(transport_components.sum_sealed, pressure)
        yield stage(transport_components.gauge, pressure)
        yield gpu.BoundLaunch(
            kernels.pressure.kernel.pressure(a.poly_pcg, self.warm is not None),
            faces.cute_flat,
            cells.cute_flat,
            self.warm.cute_flat if self.warm is not None else None,
            active.cute_flat,
            counts.cute_flat,
            sums.cute_flat,
            a.nx,
            a.ny,
            s.pressure_iterations,
            s.pressure_tolerance,
            pressure,
        )
        yield stage(transport_wall.project)
        if self.ledger is not None:
            yield stage(transport_ledger.grid_state, work, 5)
        yield stage(transport_particles.advect, particles)
        if self.ledger is not None:
            yield stage(transport_ledger.particles_state, particles, 6)
        if self.guess is not None:
            assert self.impulse is not None and self.residual is not None
            yield gpu.BoundLaunch(
                coupling.relax,
                self.impulse.cute_flat,
                self.guess.cute_flat,
                self.residual.cute_flat,
                s.relaxation,
                a.nv,
                vertices,
            )
        for _ in range(s.shifts):
            yield partial(active[: len(cells)].fill_, -1)
            yield stage(transport_particles.bin_water, particles)
            if self.multiplier is not None:
                yield stage(transport_particles.solve, particles)
            yield stage(transport_particles.shift, particles)
            yield stage(transport_particles.move_samples, particles)
        if self.ledger is not None:
            yield stage(transport_ledger.particles_state, particles, 7)
            if a.nt:
                yield stage(transport_ledger.particles_state, vertices, 8)
        if self.centroid is not None:
            assert (
                self.impulse is not None
                and self.now is not None
                and self.ledger is not None
            )
            yield gpu.BoundLaunch(
                coupling.balance,
                self.impulse.cute_flat,
                self.now.cute_flat,
                self.centroid.cute_flat,
                self.ledger.cute_flat,
                floats(self.guess),
                floats(self.residual),
                int(self.guess is not None),
                s.relaxation,
                a.n,
                a.nv,
                s.particle_spacing,
                s.dt,
                *s.gravity,
            )
        yield stage(transport_particles.export_samples, particles)
        if self._bound:
            yield stage(transport_base.latch, 1)
        if self.iteration is not None:
            assert (
                self.residual is not None
                and self.impulse is not None
                and self.guess is not None
            )
            self.residual_handle = gpu.BoundLaunch(
                coupling.control,
                self.residual.cute_flat,
                self.impulse.cute_flat,
                self.guess.cute_flat,
                self.previous.cute_flat,
                self.iteration.cute_flat,
                a.nv,
                s.relaxation,
                s.coupling_iterations,
                cutlass.Float64(s.coupling_tolerance),
                cutlass.Int64(0),
            ).with_handle

    def acquire(self, *, resetting: bool = False) -> gpu.Stream:
        if self.solid_positions is not None:
            if not self.is_current():
                raise RuntimeError("Solid bindings changed. Rebind ST-FLIP before use.")
            if self.rod is not None and not resetting:
                self.rod.check_bindings()
                if self.rod.frames != self._rod_frame:
                    raise RuntimeError(
                        "Rod advanced independently. Reset or rebind ST-FLIP."
                    )
            elif self.solid is not None and not resetting:
                self.solid.check_current()
        return self.stream_order.acquire()

    def _reset_buffers(self) -> Iterator[tuple[gpu.Tensor, gpu.Tensor | None]]:
        """Use the same accepted initial state for direct and masked resets."""
        x, v = self.initial
        yield self.x, x
        yield self.render, x
        yield self.v, v
        yield self.lag, None
        if self.air is not None:
            yield self.air, None
        for buf in (
            self.stats,
            self.warm,
            self.ledger,
            self.impulse,
            self.guess,
            self.residual,
            self.iteration,
        ):
            if buf is not None:
                yield buf, None

    def reset_plan(self, plan: ResetWriter) -> None:
        for dst, src in self._reset_buffers():
            plan.write(dst, src)
        if self.dirty is not None:
            plan.write(self.dirty, first=1)

    def reset_fields(self) -> None:
        self._iterations = 0
        for dst, src in self._reset_buffers():
            if src is None:
                dst.zero_()
            else:
                dst.copy_(src)
        if self.dirty is not None:
            self.dirty.fill_(1)

    def note_rod_frame(self, frame: int) -> None:
        self._rod_frame = frame

    def note_iterations(self, count: int) -> None:
        self._iterations = count

    def publish_frame(self, frame: int) -> None:
        self._iterations = self.settings.coupling_iterations if frame else 0

    @property
    def last_iterations(self) -> int:
        if self.iteration is not None:
            with allow_host_comm(
                reason="Collect fluid solve metrics requested by the caller"
            ):
                return int(self.iteration.numpy()[0])
        return self._iterations

    @property
    def last_relative_residual(self) -> float | None:
        if self.iteration is None:
            return None
        with allow_host_comm(
            reason="Collect fluid solve metrics requested by the caller"
        ):
            step, residual, _ = self.iteration.numpy()
        return float(residual) if step else None

    def record_step(self) -> None:
        self.sync_boundary()
        for launch in self._stages:
            launch()

    def apply_feedback(self, force: gpu.Tensor) -> None:
        for launch in self.responses[force]:
            launch()

    def droplets(self):
        """Resolved connected components at a common sample time.

        Two particles are neighbours when the supports of radius dp
        overlap. Use labels (stable particle IDs) across frames to track
        break-up and coalescence. No new mass is emitted by this query.
        """
        self.acquire()
        dp = self.settings.particle_spacing
        with allow_host_comm(
            reason="Label disconnected components for the host droplet report"
        ):
            labels, counts = components(self.render.numpy(), 2 * dp)
        return labels, counts * dp**3

    def energy(self):
        """One accepted step. Particle K, gravitational U, linear/angular momenta in SI.

        Grid rows are face quadrature diagnostics. Their mass weights include
        temporal ST weights and should only be compared with other grid rows.
        """
        if self.ledger is None:
            raise RuntimeError("Enable diagnostics to sample energy")
        self.acquire()
        with allow_host_comm(reason="Return the requested fluid energy ledger"):
            return dict(zip(ENERGY_STAGES, self.ledger.numpy(), strict=True))

    def check(self) -> npt.NDArray[np.int32]:
        self.acquire()
        if self.rod is not None:
            self.rod.check()
        with allow_host_comm(
            reason="Report fluid device errors to the synchronous caller"
        ):
            data = self.stats.numpy(expected=np.int32)
        if self.solid:
            state = self.solid.result()
            if state["error"] or state["completed"] != data[3]:
                raise RuntimeError(f"Solid step failed {state}")
        if data[2] or not np.isfinite(data[4:].view(np.float32)).all():
            raise RuntimeError(
                f"ST-FLIP step {data[3]} failed, code {data[2]} (1 bins, 2 substeps, 4 nonfinite)"
            )
        return data


@disjoint_base
class FlowState(FlowKernels[Never]):
    """A managed grid binds only to the current world and its material data."""

    _bound = True
    solid: None = None

    def __init__(
        self,
        x: npt.ArrayLike,
        v: npt.ArrayLike,
        settings: STFLIPSettings,
        world: FluidBoundary,
    ) -> None:
        self._generation = ref(world.domain_generation)
        super().__init__(x, v, settings, world, None)

    def motion_samples(self) -> MotionSamples:
        return MotionSamples(self.render, self.v, self.initial[0])

    def is_current(self) -> bool:
        return self._generation() is not None

    def rebind(self, world: FluidBoundary) -> FlowState:
        staged = copy(self)
        staged._generation = ref(world.domain_generation)
        # Rigid layouts own both the boundary transform and its inverse mass map.
        # Capacity-only rebinds keep the pose allocation and the entire MAC grid.
        if world.model.bodies and self._body_pose is not world.body_pose:
            assert world.mesh_budget is not None
            staged.bind_solid(world)
            staged._bind_stages(world, world.mesh_budget)
        return staged
