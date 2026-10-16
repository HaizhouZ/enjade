"""MPM particle/material state and transfer operators for the retained coupling."""

from dataclasses import asdict, dataclass

from math import isfinite
from vertex_lab.common import runtime as gpu

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import arguments_for, bind


class _DeviceMaterial:
    kind = 0

    def device_values(self, spacing):
        """Upload declarations; all derived coefficients stay on the device."""
        raw = gpu.tensor(
            [
                self.bulk_modulus if self.kind == 1 else self.young,
                0.0 if self.kind == 1 else self.poisson,
                self.density,
                self.friction_angle if self.kind == 2 else 0.0,
            ],
            dtype="float64",
        )
        values = gpu.empty(4)
        load_kernel("model.mpm_preparation.material_program")(
            raw, values, float(spacing), self.kind
        )
        return raw, values


@dataclass(frozen=True)
class MPMMaterial(_DeviceMaterial):
    young: float = 2e4
    poisson: float = 0.25
    density: float = 500.0

    def __post_init__(self):
        if not all(isfinite(v) for v in asdict(self).values()):
            raise ValueError("Material values must be finite")
        if self.young <= 0 or self.density <= 0 or not 0 < self.poisson < 0.5:
            raise ValueError("Require E,rho>0 and 0<nu<0.5")


@dataclass(frozen=True)
class MPMLiquid(_DeviceMaterial):
    """Barotropic liquid: zero shear modulus, log-volume bulk energy (SI)."""

    bulk_modulus: float = 5e4
    density: float = 1000.0

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError(
                "Liquid bulk modulus and density must be finite and positive"
            )

    kind = 1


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

    kind = 2


@dataclass(frozen=True)
class MPMSettings:
    nodes: int = 32
    spacing: float = 1 / 31
    dt: float = 1 / 240
    sweeps: int = 10
    boundary: int = 3
    gravity: tuple = (0.0, 0.0, -9.81)

    def __post_init__(self):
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


class MPMLite:
    """Particles in SI units; no standalone grid integrator.

    The joint BSR solver owns integration and contact. Device execution encloses
    particle transfers, material history and the complete coupled solve.
    """

    def __init__(
        self, positions, rest_volumes, velocities=None, *, material=None, settings=None
    ):
        self.material = material or MPMMaterial()
        self.settings = settings or MPMSettings()
        cfg = self.settings
        from vertex_lab.model.preparation import (
            tensor,
            broadcast,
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
        self.raw_material, self.parameters = self.material.device_values(cfg.spacing)
        self.x, self.v = x.clone(), v.clone()
        self.F = gpu.empty((n, 9))
        self.G = gpu.empty_like(self.F)
        self.volume = vol.clone()
        self.mass = gpu.empty(n)
        self.centers = gpu.zeros((nc**3, 23), device="cuda")
        self.stretch = gpu.empty((nc**3, 9), device="cuda")
        self.grid_mass = gpu.empty(nn**3, device="cuda")
        self.target = gpu.empty((nn**3, 3), device="cuda")
        self.grid_v = gpu.empty_like(self.target)
        self.loaded = gpu.empty((nc**3, 12), device="cuda")
        self.status = gpu.zeros(1, device="cuda", dtype=gpu.int32)
        self.unload = bind(
            load_kernel("model.mpm_kernels.unload_program"),
            scalars=(nc, cfg.spacing, self.parameters),
        )
        self.prepare = bind(
            load_kernel("model.mpm_kernels.centers_program"), scalars=(self.parameters,)
        )
        self.nodes = bind(
            load_kernel("model.mpm_kernels.nodes_program"),
            scalars=(
                nn,
                cfg.spacing,
                cfg.dt,
                tuple(cfg.gravity)[0],
                tuple(cfg.gravity)[1],
                tuple(cfg.gravity)[2],
                cfg.boundary,
            ),
        )
        self.load_centers = bind(
            load_kernel("model.mpm_kernels.load_centers_program"),
            scalars=(nn, cfg.spacing),
        )
        self.load = bind(
            load_kernel(
                "model.mpm_kernels.load_program",
                isinstance(self.material, MPMLiquid),
                False,
            ),
            scalars=(nc, cfg.spacing, cfg.dt),
        )
        self.plastic_volume = None
        self.relax = None
        if isinstance(self.material, MPMSand):
            self.plastic_volume = gpu.ones(n, device="cuda")
            self.relax = bind(
                load_kernel("model.mpm_kernels.relax_program"),
                scalars=(self.parameters,),
            )
        self.determinant = gpu.empty(n)
        values = dict(
            X=self.x,
            V=self.v,
            F=self.F,
            G=self.G,
            M=self.mass,
            Vol=self.volume,
            Status=self.status,
            Raw=self.raw_material,
            Plastic=self.plastic_volume
            if self.plastic_volume is not None
            else gpu.empty(0),
            Determinant=self.determinant,
            h=cfg.spacing,
            nn=nn,
        )
        initialize = load_kernel("model.mpm_preparation.particles_program", False)
        initialize(*arguments_for(initialize, values))
        if int(self.status.numpy()[0]):
            raise ValueError("Invalid MPM particle position, velocity or rest volume")
        self.report = load_kernel("model.mpm_preparation.particles_program", True)
        self.report_args = arguments_for(self.report, values)
        self.graph = None
        self.fem_contact = None
        self.steps = 0

    def unload_grid(self):
        self.centers.zero_()
        self.unload(
            self.x,
            self.v,
            self.F,
            self.G,
            self.mass,
            self.volume,
            self.centers,
            self.status,
        )
        self.prepare(self.centers, self.stretch, self.status)
        self.nodes(self.centers, self.grid_mass, self.target, self.grid_v)

    def attach_fem_contact(
        self,
        surface_vertices=None,
        surface_triangles=None,
        bodies=(),
        *,
        fem=None,
        joints=(),
        contact=None,
        inner=5,
    ):
        """Attach FEM/rigid contact; liquids default to particle contact samples."""
        from vertex_lab.model.mpm_fem_contact import MPMFEMContact

        if self.fem_contact is not None:
            raise ValueError("FEM contact is already attached")
        self.fem_contact = MPMFEMContact(
            self,
            surface_vertices,
            surface_triangles,
            bodies,
            fem=fem,
            joints=joints,
            contact=contact,
            inner=inner,
        )
        return self.fem_contact

    def _step(self):
        if self.fem_contact is None:
            raise NotImplementedError("Attach FEM/rigid contact before advancing MPM")
        self.fem_contact.step()

    def relax_material(self):
        if self.relax is not None:
            self.relax(self.F, self.plastic_volume, self.status)

    def capture_run(self, *, controller=None, record=0):
        """Capture transfers, coupled solves and particle loading in a GPU loop."""
        from vertex_lab.model.mpm_solver import MpmDeviceRun

        if self.fem_contact is None or self.graph is not None or self.steps:
            raise ValueError(
                "Attach contact and capture device execution before stepping"
            )
        self.device_run = MpmDeviceRun(self, controller=controller, record=record)
        return self.device_run

    def enable_graph(self):
        if getattr(self, "device_run", None) is not None:
            raise RuntimeError("A device run owns this MPM state")
        state = (self.x, self.v, self.F, self.G, self.status)
        if self.plastic_volume is not None:
            state = (*state, self.plastic_volume)
        if self.fem_contact is not None:
            state = (*state, *self.fem_contact.state_tensors())
        from vertex_lab.common.packing import snapshot_storages

        saved = snapshot_storages(state)
        self._step()
        gpu.current_stream().synchronize()
        for t, s in saved:
            t.copy_(s)
        graph = gpu.Graph()
        with graph.capture():
            self._step()
        for t, s in saved:
            t.copy_(s)
        gpu.current_stream().synchronize()
        self.graph = graph

    def step(self, count=1, *, check=True):
        if getattr(self, "device_run", None) is not None:
            raise RuntimeError("Use the owning device run to advance MPM")
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        for _ in range(count):
            self._step() if self.graph is None else self.graph.replay()
        self.steps += count
        if check:
            self.check()

    def check(self):
        status = int(self.status.item())
        if status:
            raise RuntimeError(f"MPM Lite invalid state/domain (status={status})")

    def snapshot(self):
        """Explicit export; finite checks and determinant computation stay on GPU."""
        self.report(*self.report_args)
        self.check()
        result = dict(
            x=self.x.numpy(),
            v=self.v.numpy(),
            F=self.F.numpy().reshape(-1, 3, 3),
            time=self.steps * self.settings.dt,
        )
        if self.plastic_volume is not None:
            result["Jp"] = self.plastic_volume.numpy()
            result["J"] = self.determinant.numpy()
        return result
