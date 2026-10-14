"""Three-dimensional implicit MPM Lite with native TileLang grid VBD."""

from vertex_lab.aot.dispatch import kernel as load_kernel
from vertex_lab.common.launch import bind

from dataclasses import dataclass, asdict
import numpy as np
import torch


@dataclass(frozen=True)
class MPMMaterial:
    young: float = 2e4
    poisson: float = 0.25
    density: float = 500.0

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Material values must be finite")
        if self.young <= 0 or self.density <= 0 or not 0 < self.poisson < 0.5:
            raise ValueError("Require E,rho>0 and 0<nu<0.5")

    @property
    def lame(self):
        return self.young / (2 * (1 + self.poisson)), self.young * self.poisson / (
            (1 + self.poisson) * (1 - 2 * self.poisson)
        )


@dataclass(frozen=True)
class MPMLiquid:
    """Barotropic liquid: zero shear modulus, log-volume bulk energy (SI)."""

    bulk_modulus: float = 5e4
    density: float = 1000.0

    def __post_init__(self):
        if not all(np.isfinite(v) and v > 0 for v in asdict(self).values()):
            raise ValueError(
                "Liquid bulk modulus and density must be finite and positive"
            )

    @property
    def lame(self):
        return 0.0, self.bulk_modulus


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

    @property
    def alpha(self):
        sine = np.sin(np.deg2rad(self.friction_angle))
        return float(np.sqrt(2 / 3) * 2 * sine / (3 - sine))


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
            not np.isfinite([self.spacing, self.dt, *self.gravity]).all()
            or self.spacing <= 0
            or self.dt <= 0
            or len(self.gravity) != 3
        ):
            raise ValueError("Invalid grid scale, time step or gravity")


class MPMLite:
    """Particles in SI units; integration visits only grid nodes and cells.

    Call step() for one physical dt, enable_graph() to cache dispatch, and
    snapshot() for synchronized diagnostics. attach_fem_contact() explicitly
    connects a material surface to the existing FEM/rigid solver.
    """

    def __init__(
        self, positions, rest_volumes, velocities=None, *, material=None, settings=None
    ):
        self.material = material or MPMMaterial()
        self.settings = settings or MPMSettings()
        cfg = self.settings
        x = np.asarray(positions, np.float32)
        v = (
            np.zeros_like(x)
            if velocities is None
            else np.asarray(velocities, np.float32)
        )
        vol = np.broadcast_to(np.asarray(rest_volumes, np.float32), (len(x),)).copy()
        if x.ndim != 2 or x.shape[1] != 3 or not len(x) or v.shape != x.shape:
            raise ValueError("Require nonempty (N,3) positions/velocities")
        if (
            not np.isfinite(x).all()
            or not np.isfinite(v).all()
            or not np.isfinite(vol).all()
            or (vol <= 0).any()
        ):
            raise ValueError("Invalid particle state/volume")
        if (x < 0.5 * cfg.spacing).any() or (
            x >= (cfg.nodes - 1.5) * cfg.spacing
        ).any():
            raise ValueError("Particle interpolation stencil leaves the grid")

        def gpu(a):
            return torch.tensor(
                np.ascontiguousarray(a), device="cuda", dtype=torch.float32
            )

        n = len(x)
        nn = cfg.nodes
        nc = nn - 1
        mu, lam = self.material.lame
        self.x, self.v = gpu(x), gpu(v)
        self.F = gpu(np.broadcast_to(np.eye(3), (n, 3, 3)).reshape(n, 9))
        self.G = torch.zeros_like(self.F)
        self.volume = gpu(vol)
        self.mass = gpu(vol * self.material.density)
        self.centers = torch.zeros((nc**3, 23), device="cuda")
        self.stretch = torch.empty((nc**3, 9), device="cuda")
        self.grid_mass = torch.empty(nn**3, device="cuda")
        self.target = torch.empty((nn**3, 3), device="cuda")
        self.grid_v = torch.empty_like(self.target)
        self.loaded = torch.empty((nc**3, 12), device="cuda")
        self.status = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.unload = bind(
            load_kernel("model.mpm_kernels.unload_program"),
            scalars=(nc, cfg.spacing, mu, lam),
        )
        self.prepare = bind(
            load_kernel("model.mpm_kernels.centers_program"), scalars=(mu, lam)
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
        self.integrate = bind(
            load_kernel("model.mpm_kernels.integrate_program"),
            scalars=(nn, cfg.spacing, cfg.dt, mu, lam, cfg.boundary),
        )
        self.load_centers = bind(
            load_kernel("model.mpm_kernels.load_centers_program"),
            scalars=(nn, cfg.spacing),
        )
        self.load = bind(
            load_kernel(
                "model.mpm_kernels.load_program", isinstance(self.material, MPMLiquid)
            ),
            scalars=(nc, cfg.spacing, cfg.dt),
        )
        self.plastic_volume = None
        self.relax = None
        if isinstance(self.material, MPMSand):
            self.plastic_volume = torch.ones(n, device="cuda")
            self.relax = bind(
                load_kernel("model.mpm_kernels.relax_program"),
                scalars=(mu, lam, self.material.alpha),
            )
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

    def integrate_sweep(self):
        for color in range(8):
            self.integrate(
                self.centers,
                self.stretch,
                self.grid_mass,
                self.target,
                self.grid_v,
                self.status,
                color,
            )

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
        if self.fem_contact is not None:
            self.fem_contact.step()
            return
        self.unload_grid()
        for _ in range(self.settings.sweeps):
            self.integrate_sweep()
        self.load_centers(self.grid_v, self.loaded)
        self.load(self.x, self.v, self.F, self.G, self.loaded, self.status)
        self.relax_material()

    def relax_material(self):
        if self.relax is not None:
            self.relax(self.F, self.plastic_volume, self.status)

    def enable_graph(self):
        state = (self.x, self.v, self.F, self.G, self.status)
        if self.plastic_volume is not None:
            state = (*state, self.plastic_volume)
        if self.fem_contact is not None:
            state = (*state, *self.fem_contact.state_tensors())
        from vertex_lab.common.packing import snapshot_storages

        saved = snapshot_storages(state)
        self._step()
        torch.cuda.synchronize()
        for t, s in saved:
            t.copy_(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._step()
        for t, s in saved:
            t.copy_(s)
        torch.cuda.synchronize()
        self.graph = graph

    def step(self, count=1, *, check=True):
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
        self.check()
        x, v, F = [t.detach().cpu().numpy().copy() for t in (self.x, self.v, self.F)]
        F = F.reshape(-1, 3, 3)
        if (
            not np.isfinite(x).all()
            or not np.isfinite(v).all()
            or not np.isfinite(F).all()
        ):
            raise RuntimeError("Nonfinite MPM state")
        result = dict(x=x, v=v, F=F, time=self.steps * self.settings.dt)
        if self.plastic_volume is not None:
            result["Jp"] = self.plastic_volume.detach().cpu().numpy().copy()
            result["J"] = np.linalg.det(F) * result["Jp"]
        return result
