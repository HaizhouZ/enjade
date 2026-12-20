"""MPM particle state and runtime dispatch."""
from __future__ import annotations

from dataclasses import InitVar, dataclass
from functools import partial
from math import isfinite
from typing import Callable
import cuda.bindings.driver as cuda
from cutlass import cute
from enjade.common.state import Lifetime, StateRecord
from enjade.aot.dispatch import programs
from enjade.common import runtime as gpu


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
class MPMLiquid:
    """Barotropic liquid: zero shear modulus, log-volume bulk energy (SI)."""

    bulk_modulus: float = 5e4
    density: float = 1000.0

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in (self.bulk_modulus, self.density)):
            raise ValueError(
                "Liquid bulk modulus and density must be finite and positive"
            )

@dataclass(frozen=True)
class MPMSand(MPMMaterial):
    """Experimental cohesionless frictional material; elastic predictor/relaxation."""

    young: float = 5e4
    poisson: float = 0.25
    density: float = 1600.0
    friction_angle: float = 32.0

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.friction_angle < 60:
            raise ValueError("Require friction angle in (0,60) degrees")

@dataclass(frozen=True)
class MPMSettings:
    nodes: int = 32
    spacing: float = 1 / 31
    dt: float = 1 / 240
    sweeps: int = 10
    boundary: int = 3
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    _validate: InitVar[bool] = True

    def __post_init__(self, _validate):
        if not _validate:
            return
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
            fields.triangles.as_cute(1), fields.keys.as_cute(1), cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        fields.representatives, fields.inverse = device.unique(
            fields.keys, metadata, 0, require_pairs=True
        )
        programs().model.preparation.surface_inspect(
            fields.positions.as_cute(1), fields.metadata.as_cute(0), fields.representatives.as_cute(0), fields.keys.as_cute(1), spacing,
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
            fields.output_positions.as_cute(1), fields.positions.as_cute(1), fields.representatives.as_cute(0), fields.keys.as_cute(1), fields.output_triangles.as_cute(1), fields.triangles.as_cute(1), fields.inverse.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream),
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


class MPMAlgo(StateRecord, lifetime=Lifetime.WORLD, conditional="plastic_volume initial_plastic_volume"):
    """Particles in SI units; no standalone grid integrator.

    The joint BSR solver owns integration and contact. Device execution encloses
    particle transfers, material history and the complete coupled solve.
    """

    material: MPMMaterial | MPMLiquid
    settings: MPMSettings
    raw_material: gpu.Tensor
    parameters: gpu.Tensor
    x: gpu.Tensor
    v: gpu.Tensor
    F: gpu.Tensor
    G: gpu.Tensor
    volume: gpu.Tensor
    mass: gpu.Tensor
    centers: gpu.Tensor
    stretch: gpu.Tensor
    grid_mass: gpu.Tensor
    target: gpu.Tensor
    grid_v: gpu.Tensor
    loaded: gpu.Tensor
    status: gpu.Tensor
    plastic_volume: gpu.Tensor
    is_plastic: bool
    determinant: gpu.Tensor
    unload: tuple[Callable, ...]
    load_centers: Callable
    load: Callable
    relax: tuple[Callable, ...]
    report: Callable
    embedding_state: MPMEmbeddingAlgo
    particle_contacts: bool
    nodes: int
    surface: int
    fem_count: int | cute.SymInt
    fem_offset: int
    cache: gpu.Tensor
    surface_initial: gpu.Tensor
    initial_x: gpu.Tensor
    initial_v: gpu.Tensor
    initial_F: gpu.Tensor
    initial_G: gpu.Tensor
    initial_plastic_volume: gpu.Tensor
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
    ):
        if positions is None:
            return
        self.material = material or MPMMaterial()
        self.settings = settings or MPMSettings()
        cfg = self.settings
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
        liquid = isinstance(self.material, MPMLiquid)
        sand = self.is_plastic = isinstance(self.material, MPMSand)
        kind = 1 if liquid else 2 if sand else 0
        self.raw_material = gpu.tensor(
            [
                self.material.bulk_modulus if isinstance(self.material, MPMLiquid) else self.material.young,
                0.0 if isinstance(self.material, MPMLiquid) else self.material.poisson,
                self.material.density,
                self.material.friction_angle if isinstance(self.material, MPMSand) else 0.0,
            ],
            dtype="float64",
        )
        self.allocate_particles(n, nc**3, nn**3, plastic=sand)
        programs().model.mpm_lite.initialize_material(
            self.raw_material.as_cute(0), self.parameters.as_cute(0), kind, cfg.spacing, cuda.CUstream(gpu.current_stream().cuda_stream),
        )
        self.x = x.clone() if x is positions else x
        self.v = v.clone() if v is velocities else v
        self.volume = vol.clone() if vol is rest_volumes else vol
        self.determinant = gpu.empty(n)
        kernels = programs().model.mpm_lite
        def unload_particles():
            return kernels.unload_particles(
                self.x.as_cute(1), self.v.as_cute(1), self.F.as_cute(1), self.G.as_cute(1), self.mass.as_cute(0), self.volume.as_cute(0), self.parameters.as_cute(0), self.centers.as_cute(1), self.status.as_cute(0), cfg.nodes, cfg.spacing,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        def update_centers():
            return kernels.update_centers(
                self.centers.as_cute(1), self.stretch.as_cute(1), self.parameters.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
        def update_nodes():
            return kernels.update_nodes(
                self.centers.as_cute(1), self.grid_mass.as_cute(0), self.target.as_cute(1), self.grid_v.as_cute(1), cfg.nodes, cfg.spacing, cfg.dt, cfg.boundary, cfg.gravity[0], cfg.gravity[1], cfg.gravity[2],
                cuda.CUstream(gpu.current_stream().cuda_stream))
        def load_grid_centers():
            return kernels.load_grid_centers(
                self.grid_v.as_cute(1), self.loaded.as_cute(1), cfg.nodes, cfg.spacing,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        def load_particles(particle_contacts=False):
            return kernels.load_particles(particle_contacts)(
                self.x.as_cute(1), self.v.as_cute(1), self.F.as_cute(1), self.G.as_cute(1), self.loaded.as_cute(1), self.status.as_cute(0), self.embedding_state.positions.as_cute(1) if particle_contacts else None,
                isinstance(self.material, MPMLiquid), cfg.nodes, cfg.spacing, cfg.dt,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        def relax_material():
            return kernels.relax_material(
                self.F.as_cute(1), self.parameters.as_cute(0), self.plastic_volume.as_cute(0), self.status.as_cute(0), cuda.CUstream(gpu.current_stream().cuda_stream))
        def update_particles(report, plastic):
            return kernels.update_particles(plastic)(
                self.x.as_cute(1), self.v.as_cute(1), self.F.as_cute(1), self.G.as_cute(1), self.volume.as_cute(0), self.mass.as_cute(0), self.raw_material.as_cute(0), self.status.as_cute(0), self.plastic_volume.as_cute(0) if plastic else None,
                self.determinant.as_cute(0), report, cfg.nodes, cfg.spacing,
                cuda.CUstream(gpu.current_stream().cuda_stream))
        self.unload = (self.centers.zero_, unload_particles, update_centers, update_nodes)
        self.load_centers = load_grid_centers
        self.load = load_particles
        self.relax = (relax_material,) if self.is_plastic else ()
        update_particles(False, False)
        if int(self.status.numpy()[0]):
            raise ValueError("Invalid MPM particle position, velocity or rest volume")
        self.report = partial(update_particles, True, self.is_plastic)
        self.initial_x = self.x.clone()
        self.initial_v = self.v.clone()
        self.initial_F = self.F.clone()
        self.initial_G = self.G.clone()
        if self.is_plastic:
            self.initial_plastic_volume = self.plastic_volume.clone()
        self.attached = False
        self.steps = 0

    def allocate_particles(self, n, cells, nodes, *, plastic=False):
        self.parameters = gpu.empty((4,), dtype="float32")
        self.F = gpu.empty((n, 9), dtype="float32")
        self.G = gpu.empty((n, 9), dtype="float32")
        self.mass = gpu.empty((n,), dtype="float32")
        if plastic:
            self.plastic_volume = gpu.ones((n,), dtype="float32")
        self.centers = gpu.zeros((cells, 23), dtype="float32")
        self.stretch = gpu.empty((cells, 9), dtype="float32")
        self.loaded = gpu.empty((cells, 12), dtype="float32")
        self.grid_mass = gpu.empty((nodes,), dtype="float32")
        self.target = gpu.empty((nodes, 3), dtype="float32")
        self.grid_v = gpu.empty((nodes, 3), dtype="float32")
        self.status = gpu.zeros((1,), dtype="int32")

    def _replica(self):
        """Rebind particle kernels to private arrays for a replicated world."""
        other = MPMAlgo(self.initial_x, self.volume, self.initial_v,
                        material=self.material, settings=self.settings)
        other.particle_contacts = self.particle_contacts
        other.surface, other.nodes = self.surface, self.nodes
        other.fem_offset, other.fem_count = self.fem_offset, self.fem_count
        other.embedding_state = MPMEmbeddingAlgo(self.surface, other.settings, other.status)
        other.cache = gpu.empty(self.cache.shape)
        other.surface_initial = gpu.empty(self.surface_initial.shape)
        other.attached = True
        return other

    def reset(self):
        """Restore the particle state without moving simulation data to the CPU."""
        self.x.copy_(self.initial_x)
        self.v.copy_(self.initial_v)
        self.F.copy_(self.initial_F)
        self.G.copy_(self.initial_G)
        if self.is_plastic:
            self.plastic_volume.copy_(self.initial_plastic_volume)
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
            result["Jp"] = self.plastic_volume.numpy()
            result["J"] = self.determinant.numpy()
        return result
