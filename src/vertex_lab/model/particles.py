"""MPM particle state and runtime dispatch."""
from __future__ import annotations

from dataclasses import InitVar, dataclass
from math import isfinite
from typing import TYPE_CHECKING, Callable
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu

if TYPE_CHECKING:
    from tvm.tirx import Buffer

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
    from vertex_lab.common import prepare as device
    from vertex_lab.model.mesh import SurfaceTopologyAlgo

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
        programs().model.preparation.bind_kernel_surface_keys(fields)()
        fields.representatives, fields.inverse = device.unique(
            fields.keys, metadata, 0, require_pairs=True
        )
        programs().model.preparation.bind_kernel_surface_inspect(fields)()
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
        programs().model.preparation.bind_kernel_surface_split(fields)()
        vertices, triangles = fields.output_positions, fields.output_triangles


class MPMEmbeddingAlgo:
    """Persistent surface-to-grid interpolation data."""

    settings: MPMSettings
    status: gpu.Tensor | Buffer
    positions: gpu.Tensor
    ids: gpu.Tensor
    weights: gpu.Tensor

    def __init__(self, surface=None, settings=None, status=None, *, native=False):
        if surface is None:
            return
        if native:
            import tilelang.language.common as T
            from tvm.tirx import Var

        allocate = T.Tensor if native else gpu.empty
        self.ids = allocate((surface, 4), dtype="int32")
        self.weights = allocate((surface, 4), dtype="float32")
        if native:
            self.positions = T.Tensor((surface, 3), "float32")
            self.status = T.Tensor((1,), "int32")
            self.settings = MPMSettings(
                nodes=Var("nn", "int32"), spacing=Var("h", "float32"), _validate=False
            )
        else:
            self.settings = settings
            self.status = status


class MPMAlgo:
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
    fem_count: int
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
        from vertex_lab.model.mesh import (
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
                self.material.bulk_modulus if liquid else self.material.young,
                0.0 if liquid else self.material.poisson,
                self.material.density,
                self.material.friction_angle if sand else 0.0,
            ],
            dtype="float64",
        )
        self.allocate_particles(n, nc**3, nn**3, plastic=sand)
        programs().model.mpm_lite.bind_kernel_initialize_material(self, kind)()
        self.x = x.clone() if x is positions else x
        self.v = v.clone() if v is velocities else v
        self.volume = vol.clone() if vol is rest_volumes else vol
        self.determinant = gpu.empty(n)
        kernels = programs().model.mpm_lite
        self.unload = (
            self.centers.zero_,
            kernels.bind_kernel_unload_particles(self),
            kernels.bind_kernel_update_centers(self),
            kernels.bind_kernel_update_nodes(self),
        )
        self.load_centers = kernels.bind_kernel_load_grid_centers(self)
        self.load = kernels.bind_kernel_load_particles(
            self, isinstance(self.material, MPMLiquid), False
        )
        self.relax = (
            (programs().model.mpm_lite.bind_kernel_relax_material(self),)
            if self.is_plastic
            else ()
        )
        particles = kernels.bind_kernel_update_particles
        plastic = self.is_plastic
        particles(self, False, False)()
        if int(self.status.numpy()[0]):
            raise ValueError("Invalid MPM particle position, velocity or rest volume")
        self.report = particles(self, True, plastic)
        self.initial_x = self.x.clone()
        self.initial_v = self.v.clone()
        self.initial_F = self.F.clone()
        self.initial_G = self.G.clone()
        if self.is_plastic:
            self.initial_plastic_volume = self.plastic_volume.clone()
        self.attached = False
        self.steps = 0

    def allocate_particles(self, n, cells, nodes, *, native=False, plastic=False):
        if native:
            import tilelang.language.common as T

        allocate = T.Tensor if native else gpu.empty
        zeros = T.Tensor if native else gpu.zeros
        ones = T.Tensor if native else gpu.ones
        self.parameters = allocate((4,), dtype="float32")
        self.F = allocate((n, 9), dtype="float32")
        self.G = allocate((n, 9), dtype="float32")
        self.mass = allocate((n,), dtype="float32")
        if native or plastic:
            self.plastic_volume = ones((n,), dtype="float32")
        self.centers = zeros((cells, 23), dtype="float32")
        self.stretch = allocate((cells, 9), dtype="float32")
        self.loaded = allocate((cells, 12), dtype="float32")
        self.grid_mass = allocate((nodes,), dtype="float32")
        self.target = allocate((nodes, 3), dtype="float32")
        self.grid_v = allocate((nodes, 3), dtype="float32")
        self.status = zeros((1,), dtype="int32")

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

