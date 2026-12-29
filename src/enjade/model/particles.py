"""MPM particle state and runtime dispatch."""

from __future__ import annotations

from dataclasses import InitVar, dataclass
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Callable

import cuda.bindings.driver as cuda
from cutlass import cute
from typing_extensions import disjoint_base

from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu
from enjade.common.state import Lifetime, StateRecord

if TYPE_CHECKING:
    from enjade.solver._schedule.policy import MeshBudget
    from enjade.solver.mpm_grid import StableReturn


@dataclass(frozen=True)
class MPMMaterial:
    young: float = 2e4
    poisson: float = 0.25
    density: float = 500.0

    def __post_init__(self):
        if not all(isfinite(v) for v in (self.young, self.poisson, self.density)):
            raise ValueError("Material values must be finite")
        if self.young <= 0 or self.density <= 0 or not 0 < self.poisson < 0.5:
            raise ValueError("Require E,rho>0 and 0<nu<0.5")


@dataclass(frozen=True)
class MPMSand(MPMMaterial):
    """Experimental cohesionless frictional material; elastic predictor/relaxation."""

    young: float = 5e4
    poisson: float = 0.25
    density: float = 1600.0
    friction_angle: float = 32.0
    dilatancy: float = 0.0
    compression_limit: float | None = None
    hardening: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.dilatancy < 1 or not 0 <= self.hardening <= 60:
            raise ValueError("Invalid sand dilatancy or hardening")
        if self.compression_limit is not None and not 0 < self.compression_limit < 1:
            raise ValueError("Expected a positive compression cap below one")
        if not 0 < self.friction_angle < 60:
            raise ValueError("Require friction angle in (0,60) degrees")


@dataclass(frozen=True)
class MPMSnow(MPMMaterial):
    """Capped principal stretches, with permanent compaction recorded in Jp."""

    hardening: float = 0.0
    compression: float = 0.025
    tension: float = 0.0075

    def __post_init__(self):
        super().__post_init__()
        if not isfinite(self.hardening) or not 0 <= self.hardening <= 60:
            raise ValueError("Invalid snow hardening coefficient")
        if not 0 < self.compression < 1 or not 0 < self.tension < 1:
            raise ValueError("Snow requires positive stretch limits below one")


@dataclass(frozen=True)
class MPMClay(MPMMaterial):
    """Deviatoric Hencky return with optional confinement and hardening."""

    yield_strain: float = 0.04
    pressure_slope: float = 0.0
    work_hardening: float = 0.0
    tensile_limit: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if not all(
            isfinite(x) and x >= 0 for x in (self.pressure_slope, self.work_hardening)
        ):
            raise ValueError("Invalid pressure slope or hardening")
        if self.tensile_limit is not None and not 0 < self.tensile_limit < 1:
            raise ValueError("Expected a positive tensile log strain limit below one")
        if not isfinite(self.yield_strain) or self.yield_strain <= 0:
            raise ValueError("Clay requires a positive log strain limit")


PLASTIC_LAWS = (MPMSand, MPMSnow, MPMClay)


@dataclass(frozen=True)
class MPMSettings:
    nodes: int = 32
    spacing: float = 1 / 31
    dt: float = 1 / 240
    sweeps: int = 10
    boundary: int = 3
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    particle_radius_ratio: float = 0.5
    active_node_capacity: int | None = None
    #: Lift Hybrid DAT constraints to the individual grid nodes.
    local_dat: bool = True
    #: None reproduces affine motion for particle contacts and keeps face mapping for skins.
    continuous_embedding: bool | None = None
    _validate: InitVar[bool] = True

    def __post_init__(self, _validate):
        if not _validate:
            return
        if type(self.local_dat) is not bool:
            raise ValueError("Expected boolean MPM transfer options")
        if self.continuous_embedding is not None and type(self.continuous_embedding) is not bool:
            raise ValueError("Expected a boolean or automatic embedding mode")
        if self.active_node_capacity is not None and (
            type(self.active_node_capacity) is not int or self.active_node_capacity < 1
        ):
            raise ValueError("Expected a positive active node capacity")
        if not isfinite(self.particle_radius_ratio) or self.particle_radius_ratio < 0:
            raise ValueError("particle_radius_ratio must be finite and nonnegative")
        if not isinstance(self.nodes, int) or self.nodes < 8 or self.sweeps < 1:
            raise ValueError("Invalid grid resolution or sweep count")
        if (
            not isinstance(self.sweeps, int)
            or not isinstance(self.boundary, int)
            or not 1 <= self.boundary < self.nodes // 2
        ):
            raise ValueError("Invalid iteration count/boundary band")
        if (
            not all(isfinite(value) for value in (self.spacing, self.dt, *self.gravity))
            or self.spacing <= 0
            or self.dt <= 0
            or len(self.gravity) != 3
        ):
            raise ValueError("Invalid grid scale, time step or gravity")


def refine_surface(vertices, triangles, spacing, nodes):
    """Subdivide on the GPU and validate the resulting edge lengths."""
    from enjade.common import prepare as device
    from enjade.model.mesh import SurfaceTopologyAlgo

    metadata = gpu.tensor((0, 0, 0, nodes), dtype=gpu.int32)
    while True:
        metadata[:3].zero_()
        fields = SurfaceTopologyAlgo(
            positions=vertices,
            triangles=triangles,
            keys=gpu.empty((3 * len(triangles), 2), dtype=gpu.uint32),
            metadata=metadata,
            spacing=spacing,
        )
        programs().model.preparation.surface_keys(
            fields.triangles.as_cute(1),
            fields.keys.as_cute(1),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        fields.representatives, fields.inverse = device.unique(
            fields.keys, metadata, 0, require_pairs=True
        )
        programs().model.preparation.surface_inspect(
            fields.positions.as_cute(1),
            fields.metadata.as_cute(0),
            fields.representatives.as_cute(0),
            fields.keys.as_cute(1),
            spacing,
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        split, invalid = metadata[1:3].numpy()
        if invalid & 4:
            raise ValueError("Invalid model array: nonfinite or out of range")
        if invalid & 2:
            raise ValueError("Invalid collision surface indices")
        if invalid:
            raise ValueError("Require a closed manifold elastic collision surface")
        if not split:
            return vertices, triangles
        # Each triangle has three half-edges; each closed-manifold edge has two.
        edges = 3 * len(triangles) // 2
        fields.output_positions = gpu.empty((len(vertices) + edges, 3))
        fields.output_triangles = gpu.empty((4 * len(triangles), 3), dtype=gpu.int32)
        programs().model.preparation.surface_split(
            fields.output_positions.as_cute(1),
            fields.positions.as_cute(1),
            fields.representatives.as_cute(0),
            fields.keys.as_cute(1),
            fields.output_triangles.as_cute(1),
            fields.triangles.as_cute(1),
            fields.inverse.as_cute(0),
            cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        vertices, triangles = fields.output_positions, fields.output_triangles


class MPMEmbeddingAlgo(StateRecord, lifetime=Lifetime.WORLD):
    """Persistent surface-to-grid interpolation data."""

    settings: MPMSettings
    status: gpu.Tensor
    positions: gpu.Tensor
    ids: gpu.Tensor
    weights: gpu.Tensor

    def __init__(self, surface=None, settings=None, status=None):
        if surface is None:
            return
        if settings is None or status is None:
            raise ValueError("Surface embedding requires settings and status")
        self.ids = gpu.empty((surface, 4), dtype="int32")
        self.weights = gpu.empty((surface, 4), dtype="float32")
        self.settings = settings
        self.status = status


@disjoint_base
class MPMAlgo(
    StateRecord,
    lifetime=Lifetime.WORLD,
    conditional="plastic_volume initial_plastic_volume",
):
    """Particles in SI units; no standalone grid integrator.

    The joint BSR solver owns integration and contact. Device execution encloses
    particle transfers, material history and the complete coupled solve.
    """

    material: MPMMaterial
    regions: tuple
    coefficients: gpu.Tensor | None
    settings: MPMSettings
    parameters: gpu.Tensor
    x: gpu.Tensor
    v: gpu.Tensor
    F: gpu.Tensor
    G: gpu.Tensor
    volume: gpu.Tensor
    mass: gpu.Tensor
    centers: gpu.Tensor
    grid_ids: gpu.Tensor
    grid_map: gpu.Tensor
    grid_mass: gpu.Tensor
    target: gpu.Tensor
    grid_v: gpu.Tensor
    loaded: gpu.Tensor
    status: gpu.Tensor
    plastic_volume: gpu.Tensor
    is_plastic: bool
    determinant: gpu.Tensor
    relax: StableReturn
    budget: MeshBudget
    occupied_bins: int
    report: Callable
    embedding_state: MPMEmbeddingAlgo
    _point_ids: gpu.Tensor | None = None
    _sample_map: gpu.Tensor | None = None
    # Particle interval and original vertex count of each named proxy.
    # Refinement appends vertices without changing these ranges.
    _skin_ranges: gpu.Tensor | None = None
    particle_contacts: bool
    nodes: int
    surface: int
    skin_faces: int
    fem_count: int | cute.SymInt
    fem_offset: int
    surface_initial: gpu.Tensor
    initial_x: gpu.Tensor
    initial_v: gpu.Tensor
    initial_F: gpu.Tensor
    initial_G: gpu.Tensor
    initial_plastic_volume: gpu.Tensor
    accumulated: gpu.Tensor
    initial_accumulated: gpu.Tensor
    attached: bool
    steps: int

    def __init__(
        self,
        positions=None,
        rest_volumes=None,
        velocities=None,
        *,
        material=None,
        settings=None,
        regions=None,
    ):
        if positions is None:
            return
        self.material = material or MPMMaterial()
        self.settings = settings or MPMSettings()
        cfg = self.settings
        if not isinstance(self.material, MPMMaterial):
            raise ValueError("Expected a solid MPM material")
        from enjade.model.mesh import (
            broadcast,
            tensor,
        )

        x = tensor(positions, gpu.float32)
        v = gpu.zeros_like(x) if velocities is None else tensor(velocities, gpu.float32)
        vol = tensor(rest_volumes, gpu.float32)
        if vol.ndim == 0 or vol.numel() == 1:
            vol = broadcast(vol, len(x)).view(len(x))
        if x.ndim != 2 or x.shape[1] != 3 or not len(x) or v.shape != x.shape:
            raise ValueError("Require nonempty (N,3) positions/velocities")
        if vol.shape != (len(x),):
            raise ValueError("Expected one rest volume per particle")
        n = len(x)
        nn = cfg.nodes
        nc = nn - 1
        self.regions = tuple(regions or [(n, self.material)])
        if (sum(size for size, _ in self.regions) != n or
                any(size <= 0 or not isinstance(law, MPMMaterial) for size, law in self.regions)):
            raise ValueError("Material regions must partition the particles")
        self.is_plastic = any(isinstance(law, PLASTIC_LAWS) for _, law in self.regions)
        self.coefficients = None
        if len(self.regions) > 1:
            import numpy as np

            # Scale the three independent stable-NH moments before reducing
            # to a cell. The shared tangent then needs no material lookup.
            def factors(law):
                mu = law.young / (2 * (1 + law.poisson))
                bulk = mu / (1 - 2 * law.poisson)
                return np.array([mu, bulk + mu, bulk, 1.])
            base = factors(self.material)
            rows = []
            for size, law in self.regions:
                row = factors(law) / base
                row[3] = getattr(law, "hardening", 0)
                rows.append(np.broadcast_to(row, (size, 4)))
            self.coefficients = gpu.tensor(np.vstack(rows), dtype="float32")
        from enjade.solver._schedule.policy import MeshBudget

        self.budget = MeshBudget.device(gpu.device_properties(), 1)
        self.nodes = self.budget.grid_nodes(n, nn**3, cfg.active_node_capacity)
        self.allocate_particles(
            n, nc**3, nn**3
        )
        self.x = x.clone() if x is positions else x
        self.v = v.clone() if v is velocities else v
        self.volume = vol.clone() if vol is rest_volumes else vol
        self.determinant = gpu.empty(n)
        kernels = programs().model.mpm_solver

        def update_particles(report, plastic, span, law, params, status):
            return kernels.update_particles(plastic)(
                self.x[span].as_cute(1),
                self.v[span].as_cute(1),
                self.F[span].as_cute(1),
                self.G[span].as_cute(1),
                self.volume[span].as_cute(0),
                self.mass[span].as_cute(0),
                params.as_cute(0),
                law.young,
                law.poisson,
                law.density,
                law.friction_angle if isinstance(law, MPMSand) else 0.0,
                status.as_cute(0),
                self.plastic_volume[span].as_cute(0) if plastic else None,
                self.determinant[span].as_cute(0),
                report,
                cfg.nodes,
                cfg.spacing, self.budget.workers(len(self.x[span])),
                cuda.CUstream(gpu.current_stream().cuda_stream),
            )

        from enjade.solver.mpm_grid import StableReturn

        # Share one bitmap between regions and reuse the validation readback.
        validation = gpu.zeros(2 + (nc**3 + 31) // 32, dtype=gpu.int32)
        blocks = []
        start = 0
        for size, law in self.regions:
            span = slice(start, start + size)
            params = self.parameters if not start else gpu.empty(4, dtype="float32")
            update_particles(False, False, span, law, params, validation)
            blocks.append((span, law, params))
            start += size
        self.relax = StableReturn(self, blocks)
        error, occupied = validation[:2].numpy()
        self.occupied_bins = int(occupied)
        if error:
            raise ValueError("Invalid MPM particle position, velocity or rest volume")
        self.report = partial(update_particles, True, self.is_plastic, slice(None), self.material,
                              self.parameters, self.status)
        for key in self._reset_fields():
            setattr(self, "initial_" + key, getattr(self, key).clone())
        self.attached = False
        self.steps = 0

    @property
    def point_ids(self):
        """Explicit snapshot of visible particle IDs in contact order."""
        return None if self._point_ids is None else self._point_ids.numpy()

    @property
    def skin_ranges(self):
        if self._skin_ranges is None:
            return ()
        return tuple(map(tuple, self._skin_ranges.numpy().tolist()))

    @property
    def point_count(self):
        """Exposed particles occupy the prefix of the contact samples."""
        if self.particle_contacts:
            return len(self.x)
        return 0 if self._point_ids is None else len(self._point_ids)

    @property
    def skin_count(self):
        return self.surface - self.point_count

    def particle_sample_map(self):
        return self.status[:0] if self._sample_map is None else self._sample_map

    @property
    def continuous_embedding(self):
        option = self.settings.continuous_embedding
        return bool(self.point_count) if option is None else option

    def validate_samples(self, particle_contacts, surface):
        """Validate exposed samples independently of domain-wide plastic history."""
        ids, ranges = self._point_ids, self._skin_ranges
        if ids is not None and (particle_contacts or ids.ndim != 1 or not 0 < len(ids) < surface or ranges is None):
            raise ValueError("Invalid MPM particle sample IDs")
        if ranges is not None:
            if particle_contacts or ranges.shape != (len(ranges), 3) or not len(ranges):
                raise ValueError("Invalid MPM proxy range")
            n = len(self.x)
            points = self.status[:0] if ids is None else ids
            rows = gpu.full(n, -1, dtype=gpu.int32) if len(points) else points
            status = gpu.zeros(3, dtype=gpu.int32)
            programs().model.topology.proxy_index(
                ranges.cute_flat, points.cute_flat, rows.cute_flat, status.cute_flat,
                n, self.budget.workers(max(len(ranges), len(points))),
                gpu.current_stream().native_handle,
            )
            error, covered, vertices = map(int, status.numpy())
            if error or vertices + len(points) > surface:
                raise ValueError("Invalid MPM proxy or particle sample ownership")
            if len(points) != n-covered:
                raise ValueError("Incomplete MPM proxy ownership")
            self._sample_map = rows
        if particle_contacts or ids is not None:
            if self.settings.continuous_embedding is False:
                raise ValueError("MPM particle contacts require continuous_embedding=True or None "
                                 "to preserve the point force moment arm")

    def allocate_particles(self, n, cells, nodes):
        self.parameters = gpu.empty(4)
        self.mass = gpu.empty(n)
        self.status = gpu.zeros(1, dtype="int32")
        self.accumulated = gpu.zeros(n)
        self.F = gpu.empty((n, 9))
        self.G = gpu.empty((n, 9))
        if self.is_plastic:
            self.plastic_volume = gpu.ones(n)
        self.centers = gpu.zeros((cells, 23), dtype="float32")
        self.loaded = gpu.zeros((cells, 14), dtype="float32")
        self.grid_ids = gpu.full(self.nodes, -1, dtype=gpu.int32)
        self.grid_map = gpu.full(nodes, -1, dtype=gpu.int32)
        self.grid_mass = gpu.zeros((nodes,), dtype="float32")
        self.target = gpu.empty((nodes, 3), dtype="float32")
        self.grid_v = gpu.empty((nodes, 3), dtype="float32")

    def _reset_fields(self):
        keys = ("x", "v", "F", "G", "accumulated")
        return keys + ("plastic_volume",) if self.is_plastic else keys

    def reset_pairs(self):
        """Use identical state for full reset, selected episodes and trial replay."""
        for key in self._reset_fields():
            yield getattr(self, key), getattr(self, "initial_" + key)

    def _replica(self):
        """Rebind particle kernels to private arrays for a replicated world."""
        other = MPMAlgo(self.initial_x, self.volume, self.initial_v, material=self.material,
                        settings=self.settings, regions=self.regions)
        other._point_ids = self._point_ids
        other._skin_ranges = self._skin_ranges
        for key in self._reset_fields()[2:]:
            value = getattr(self, "initial_" + key)
            getattr(other, key).copy_(value)
            getattr(other, "initial_" + key).copy_(value)
        # These indices are immutable until a new contact layout is bound.
        other._sample_map = self._sample_map
        other.particle_contacts = self.particle_contacts
        other.surface = self.surface
        other.skin_faces = self.skin_faces
        other.fem_offset, other.fem_count = self.fem_offset, self.fem_count
        other.embedding_state = MPMEmbeddingAlgo(
            self.surface, other.settings, other.status
        )
        other.surface_initial = gpu.empty(self.surface_initial.shape)
        other.attached = True
        return other

    def reset(self):
        """Restore the particle state without moving simulation data to the CPU."""
        for dst, src in self.reset_pairs():
            dst.copy_(src)
        self.centers.zero_()
        self.status.zero_()
        self.steps = 0

    def check(self):
        status = int(self.status.item())
        if status:
            raise RuntimeError(f"MPM Lite invalid state/domain (status={status})")

    def snapshot(self):
        """Explicit export; finite checks and determinant computation stay on GPU."""
        self.report()
        self.check()
        result = dict(
            x=self.x.numpy(),
            v=self.v.numpy(),
            F=self.F.numpy().reshape(-1, 3, 3),
            time=self.steps * self.settings.dt,
        )
        if self.is_plastic:
            result["equivalent_strain"] = self.accumulated.numpy()
            result["Jp"] = self.plastic_volume.numpy()
            result["J"] = self.determinant.numpy()
        return result
