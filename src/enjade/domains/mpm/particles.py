"""MPM particle state and runtime dispatch."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, fields
from math import isfinite
from typing import TYPE_CHECKING, NotRequired, SupportsFloat, TypedDict

import numpy as np
from cutlass import cute
from kCuteDSL.core import allow_host_comm
from numpy.typing import ArrayLike
from typing_extensions import disjoint_base

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import mpm_kernels
from enjade.core.contracts import setting_value
from enjade.core.domain import MotionSamples
from enjade.core.state import Lifetime, StateRecord

if TYPE_CHECKING:
    import numpy.typing as npt

    from enjade.core.budget import MeshBudget
    from enjade.domains.mpm.returns import SectionReturn, StableReturn


class SectionSnapshot(TypedDict):
    strain: npt.NDArray[np.float32]
    omega: npt.NDArray[np.float32]
    plastic: NotRequired[npt.NDArray[np.float32]]
    director: NotRequired[npt.NDArray[np.float32]]


class MPMSnapshot(TypedDict):
    x: npt.NDArray[np.float32]
    v: npt.NDArray[np.float32]
    F: npt.NDArray[np.float32]
    time: float
    strain: NotRequired[npt.NDArray[np.float32]]
    omega: NotRequired[npt.NDArray[np.float32]]
    plastic: NotRequired[npt.NDArray[np.float32]]
    director: NotRequired[npt.NDArray[np.float32]]
    sections: NotRequired[list[SectionSnapshot]]
    equivalent_strain: NotRequired[npt.NDArray[np.float32]]
    Jp: NotRequired[npt.NDArray[np.float32]]
    J: NotRequired[npt.NDArray[np.float32]]


def _is_integer(value: object) -> bool:
    return isinstance(value, int)


def _is_material(value: object) -> bool:
    return isinstance(value, MPMMaterial)


@dataclass(kw_only=True)
class MPMCfg:
    positions: ArrayLike
    rest_volumes: ArrayLike
    velocities: ArrayLike | None = None
    material: MPMMaterial | None = None
    settings: MPMSettings | None = None


@dataclass(frozen=True)
class MPMMaterial:
    young: float = 2e4
    poisson: float = 0.25
    density: float = 500.0

    def __post_init__(self):
        # AOT scalar parameters and archive metadata share the same representation.
        for f in fields(self):
            value = getattr(self, f.name)
            if value is not None:
                object.__setattr__(self, f.name, float(value))
        if not all(isfinite(v) for v in (self.young, self.poisson, self.density)):
            raise ValueError("Material values must be finite")
        if self.young <= 0 or self.density <= 0 or not 0 < self.poisson < 0.5:
            raise ValueError("Require E,rho>0 and 0<nu<0.5")


@dataclass(frozen=True)
class MPMPaper(MPMMaterial):
    """Initially flat sheet with particle-carried strain and curvature. SI units."""

    young: float = 1.8e9
    poisson: float = 0.3
    density: float = 720.0
    thickness: float = 0.00045
    yield_stress: float | None = 28.0e6

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.thickness < float("inf") or (
            self.yield_stress is not None and not 0 < self.yield_stress < float("inf")
        ):
            raise ValueError("Invalid paper thickness or yield stress")


@dataclass(frozen=True)
class MPMRod(MPMMaterial):
    """Circular material line sampled in reference arclength order."""

    young: float = 2.0e6
    poisson: float = 1 / 3
    density: float = 750.0
    radius: float = 0.001

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.radius < float("inf"):
            raise ValueError("Expected a positive rod radius")

    def sample(
        self,
        centerline: ArrayLike,
        *,
        settings: MPMSettings | None = None,
        velocities: ArrayLike | None = None,
    ) -> MPMCfg:
        """Use tributary rest length for quadrature, with no segment storage."""
        import numpy as np

        x = np.asarray(centerline, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3 or len(x) < 2:
            raise ValueError("Expected an ordered material line")
        lengths = np.linalg.norm(np.diff(x, axis=0), axis=1)
        volume = 0.5 * np.pi * self.radius**2 * (np.r_[0, lengths] + np.r_[lengths, 0])
        return MPMCfg(
            positions=x,
            rest_volumes=volume,
            velocities=velocities,
            material=self,
            settings=settings,
        )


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

    if TYPE_CHECKING:
        # The generated constructor accepts inputs normalized before first use.
        def __init__(
            self,
            young: float | np.floating = ...,
            poisson: float = ...,
            density: float = ...,
            yield_strain: float = ...,
            pressure_slope: float = ...,
            work_hardening: float = ...,
            tensile_limit: float | None = ...,
        ) -> None: ...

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


REDUCED_LAWS = (MPMPaper, MPMRod)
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
    # Add compliant pressure from the APIC field to ordinary particle DAT.
    implicit_boundary: bool | None = None

    if TYPE_CHECKING:
        # The generated constructor accepts inputs normalized before first use.
        def __init__(
            self,
            nodes: int = ...,
            spacing: float | np.floating = ...,
            dt: float | np.floating = ...,
            sweeps: int = ...,
            boundary: int = ...,
            gravity: tuple[float, float, float] | list[float] = ...,
            particle_radius_ratio: float | np.floating = ...,
            active_node_capacity: int | None = ...,
            local_dat: bool = ...,
            implicit_boundary: bool | None = ...,
        ) -> None: ...

    def __post_init__(self):
        if (
            self.implicit_boundary is not None
            and type(self.implicit_boundary) is not bool
        ):
            raise ValueError("Expected boolean or automatic implicit_boundary")
        if self.implicit_boundary and self.particle_radius_ratio <= 0:
            raise ValueError(
                "Implicit contacts require uniform point MPM with positive particle radii"
            )
        if type(self.local_dat) is not bool:
            raise ValueError("Expected boolean MPM transfer options")
        if self.active_node_capacity is not None and (
            type(self.active_node_capacity) is not int or self.active_node_capacity < 1
        ):
            raise ValueError("Expected a positive active node capacity")
        if not isfinite(self.particle_radius_ratio) or self.particle_radius_ratio < 0:
            raise ValueError("particle_radius_ratio must be finite and nonnegative")
        if not _is_integer(self.nodes) or self.nodes < 8 or self.sweeps < 1:
            raise ValueError("Invalid grid resolution or sweep count")
        if (
            not _is_integer(self.sweeps)
            or not _is_integer(self.boundary)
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
        for key in ("spacing", "dt", "particle_radius_ratio"):
            object.__setattr__(self, key, float(getattr(self, key)))
        object.__setattr__(self, "gravity", tuple(map(float, self.gravity)))


class MPMEmbeddingAlgo(StateRecord, lifetime=Lifetime.WORLD):
    """Persistent surface-to-grid interpolation data."""

    positions: gpu.Tensor
    ids: gpu.Tensor
    weights: gpu.Tensor

    def __init__(self, surface: int | None = None) -> None:
        if surface is None:
            return
        self.ids = gpu.empty((surface, 4), dtype="int32")
        self.weights = gpu.empty((surface, 4), dtype="float32")


@disjoint_base
class MPMAlgo(
    StateRecord,
    lifetime=Lifetime.WORLD,
    conditional="plastic_volume initial_plastic_volume accumulated initial_accumulated",
):
    """Particles in SI units; no standalone grid integrator.

    The joint BSR solver owns integration and contact. Device execution encloses
    particle transfers, material history and the complete coupled solve.
    """

    material: MPMMaterial
    regions: tuple[tuple[int, MPMMaterial], ...]
    field_sizes: tuple[int, ...]
    _field_ids: tuple[int, ...]
    _nonlocal: bool
    offsets: gpu.Tensor
    coefficients: gpu.Tensor | None
    settings: MPMSettings
    parameters: gpu.Tensor
    x: gpu.Tensor
    v: gpu.Tensor
    volume: gpu.Tensor
    mass: gpu.Tensor
    centers: gpu.Tensor
    grid_ids: gpu.Tensor
    grid_map: gpu.Tensor
    grid_v: gpu.Tensor
    status: gpu.Tensor
    plastic_volume: gpu.Tensor
    is_plastic: bool
    sections: tuple[SectionReturn, ...]
    bulk: StableReturn | None
    budget: MeshBudget
    occupied_bins: int
    embedding_state: MPMEmbeddingAlgo
    nodes: int
    surface: int
    fem_count: int | cute.SymInt
    fem_offset: int
    surface_initial: gpu.Tensor
    initial_x: gpu.Tensor
    initial_v: gpu.Tensor
    _deformation_gradient: gpu.Tensor
    _velocity_gradient: gpu.Tensor
    initial_F: gpu.Tensor
    initial_G: gpu.Tensor
    initial_plastic_volume: gpu.Tensor
    accumulated: gpu.Tensor
    initial_accumulated: gpu.Tensor
    attached: bool
    steps: int

    def __init__(
        self,
        positions: ArrayLike | gpu.Tensor | None = None,
        rest_volumes: ArrayLike | gpu.Tensor | None = None,
        velocities: ArrayLike | gpu.Tensor | None = None,
        *,
        material: MPMMaterial | None = None,
        settings: MPMSettings | None = None,
        regions: Sequence[tuple[int, MPMMaterial]] | None = None,
        field_sizes: Sequence[int] | None = None,
    ) -> None:
        if positions is None:
            return
        assert rest_volumes is not None
        self.material = material or MPMMaterial()
        self.settings = settings or MPMSettings()
        cfg = self.settings
        setting_value(self.material, MPMMaterial, "Expected a solid MPM material")
        from enjade.core.layout.mesh import broadcast, tensor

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
        if sum(size for size, _ in self.regions) != n or any(
            size <= 0 or not _is_material(law) for size, law in self.regions
        ):
            raise ValueError("Material regions must partition the particles")
        self.field_sizes = tuple(field_sizes or (n,))
        # Entity ranges keep their public order. Granular ranges, including
        # non-consecutive ones, deposit into the same velocity field.
        from bisect import bisect_right
        from itertools import accumulate

        ends = list(accumulate(size for size, _ in self.regions))
        keys: dict[int, int] = {}
        fields: list[int] = []
        start = 0
        for entity, size in enumerate(self.field_sizes):
            stop = start + size
            if size <= 0 or stop > n:
                raise ValueError("Invalid MPM velocity field layout")
            laws = self.regions[
                bisect_right(ends, start) : bisect_right(ends, stop - 1) + 1
            ]
            key = (
                -1
                if all(isinstance(law, (MPMSnow, MPMSand)) for _, law in laws)
                else entity
            )
            fields.append(keys.setdefault(key, len(keys)))
            start = stop
        self._field_ids = tuple(fields)
        if start != n or nn**3 * self.field_count >= 2**31:
            raise ValueError("Invalid MPM velocity field layout")
        self.offsets = self._field_offsets()
        self.is_plastic = any(isinstance(law, PLASTIC_LAWS) for _, law in self.regions)
        self.coefficients = gpu.empty((n, 4)) if len(self.regions) > 1 else None
        from enjade.core.budget import MeshBudget

        self.budget = MeshBudget.device(gpu.device_properties(), 1)
        available = nn**3 * self.field_count
        self.nodes = self.budget.grid_nodes(n, available, cfg.active_node_capacity)
        self._deformation_gradient = gpu.empty((n, 9))
        self._velocity_gradient = gpu.empty((n, 9))
        self.allocate_particles(n, nc**3, nn**3)
        self.x = x.clone() if x is positions else x
        self.v = v.clone() if v is velocities else v
        self.volume = vol.clone() if vol is rest_volumes else vol
        from enjade.domains.mpm.returns import SectionReturn, StableReturn

        # Only material constants cross the host boundary. The initialization
        # kernel expands them in-place while validating each material span.
        validation = gpu.zeros(8 + (nc**3 + 31) // 32, dtype=gpu.int32)
        blocks: list[tuple[slice, MPMMaterial, gpu.Tensor]] = []
        assert self.regions
        base = self.regions[0][1]
        start = 0
        for size, law in self.regions:
            span = slice(start, start + size)
            params = gpu.empty(4)
            coeff = (
                self.coefficients[span]
                if self.coefficients is not None
                else self.mass[:0]
            )
            mpm_kernels().mpm_state.kernel.initialize_particles(
                self.x[span].as_cute(1),
                self.v[span].as_cute(1),
                self.F[span].as_cute(1),
                self.G[span].as_cute(1),
                self.volume[span].cute_flat,
                self.mass[span].cute_flat,
                coeff.cute_flat,
                params.cute_flat,
                law.density,
                law.young,
                law.poisson,
                law.friction_angle if isinstance(law, MPMSand) else 0.0,
                base.young,
                base.poisson,
                isinstance(law, REDUCED_LAWS),
                getattr(law, "hardening", 0.0),
                nn,
                cfg.spacing,
                self.budget.workers(size),
                validation.cute_flat,
                gpu.current_stream().native_handle,
            )
            blocks.append((span, law, params))
            start += size
        self.parameters = blocks[0][2]
        with allow_host_comm(
            reason="Validate occupied MPM bounds before grid allocation"
        ):
            error, occupied, *bounds = validation[:8].numpy()
        # Skip internal binning when the entire reference body fits in one
        # APIC support. Include both end bins to conservatively bound extent.
        self._nonlocal = (
            sum((int(bounds[j]) + int(bounds[j + 3]) - nn + 3) ** 2 for j in range(3))
            > 27
        )
        self.occupied_bins = int(occupied)
        if error:
            raise ValueError("Invalid MPM particle position, velocity or rest volume")
        bulk = [b for b in blocks if not isinstance(b[1], REDUCED_LAWS)]
        self.bulk = StableReturn(self, bulk) if bulk else None
        self.sections = tuple(
            SectionReturn(self, span, law)
            for span, law, _ in blocks
            if isinstance(law, REDUCED_LAWS)
        )
        self._nonlocal |= any(
            s.rod and s.arclength[-1] ** 2 > 27 * cfg.spacing**2 for s in self.sections
        )
        for field_name in self.reset_fields():
            setattr(self, "initial_" + field_name, getattr(self, field_name).clone())
        self.attached = False
        self.steps = 0

    def motion_samples(self) -> MotionSamples:
        return MotionSamples(self.x, self.v, self.initial_x)

    def _field_offsets(self) -> gpu.Tensor:
        import numpy as np

        offsets = np.repeat(
            np.asarray(self._field_ids, dtype=np.int32) * self.settings.nodes**3,
            self.field_sizes,
        )
        return gpu.tensor(offsets, dtype=gpu.int32)

    @property
    def material_hardening(self) -> float:
        value: object = getattr(self.material, "hardening", 0.0)
        if not isinstance(value, SupportsFloat):
            raise TypeError("Material hardening must be numeric")
        return float(value)

    @property
    def field_count(self) -> int:
        return max(self._field_ids) + 1

    @property
    def internal_contact(self) -> bool:
        return (
            len(self.x) > 1
            and self.settings.particle_radius_ratio > 0
            and (self.field_count > 1 or (bool(self.sections) and self._nonlocal))
        )

    @property
    def split_grid(self) -> bool:
        return self.field_count > 1 or bool(self.sections)

    @property
    def implicit_boundary(self) -> bool:
        if self.settings.implicit_boundary is None:
            return self.settings.particle_radius_ratio > 0
        return self.settings.implicit_boundary

    def allocate_particles(self, n: int, cells: int, nodes: int) -> None:
        self.mass = gpu.empty(n)
        self.status = gpu.zeros(1, dtype="int32")
        if self.is_plastic:
            self.plastic_volume = gpu.ones(n)
            self.accumulated = gpu.zeros(n)
        # Only integer addresses scale with the number of fields.
        address_count = nodes * self.field_count
        if any(isinstance(law, REDUCED_LAWS) for _, law in self.regions):
            address_count += self.nodes
        if self.field_count > 1:
            cells = self.nodes
        self.centers = gpu.zeros((cells, 23), dtype="float32")
        self.grid_ids = gpu.full(self.nodes, -1, dtype=gpu.int32)
        self.grid_map = gpu.full(address_count, -1, dtype=gpu.int32)
        self.grid_v = gpu.empty((self.nodes, 3))

    @property
    def F(self) -> gpu.Tensor:
        """The bound deformation gradient. Update values in place."""
        return self._deformation_gradient

    @property
    def G(self) -> gpu.Tensor:
        """The bound APIC velocity gradient. Update values in place."""
        return self._velocity_gradient

    def reset_fields(self) -> tuple[str, ...]:
        keys = ("x", "v", "F", "G")
        return keys + ("accumulated", "plastic_volume") if self.is_plastic else keys

    def initial_pairs(self) -> Iterator[tuple[gpu.Tensor, gpu.Tensor]]:
        """Use identical state for full reset, selected episodes and trial replay."""
        yield self.x, self.initial_x
        yield self.v, self.initial_v
        yield self.F, self.initial_F
        yield self.G, self.initial_G
        if self.is_plastic:
            yield self.accumulated, self.initial_accumulated
            yield self.plastic_volume, self.initial_plastic_volume

    def reset_pairs(self) -> Iterator[tuple[gpu.Tensor, gpu.Tensor]]:
        yield from self.initial_pairs()
        for section in self.sections:
            yield from section.reset_pairs()

    def replica(self):
        """Rebind particle kernels to private arrays for a replicated world."""
        other = MPMAlgo(
            self.initial_x,
            self.volume,
            self.initial_v,
            material=self.material,
            settings=self.settings,
            regions=self.regions,
            field_sizes=self.field_sizes,
        )
        for key in self.reset_fields()[2:]:
            value = getattr(self, "initial_" + key)
            getattr(other, key).copy_(value)
            getattr(other, "initial_" + key).copy_(value)
        other.surface = self.surface
        other.fem_offset, other.fem_count = self.fem_offset, self.fem_count
        other.embedding_state = MPMEmbeddingAlgo(self.surface)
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
        with allow_host_comm(
            reason="Report MPM device errors to the synchronous caller"
        ):
            status = int(self.status.item())
        if status & 8192:
            raise RuntimeError(
                "MPM point pair capacity exhausted. Increase ContactSettings.capacity."
            )
        if status & 4096:
            raise RuntimeError(
                "MPM grid pressure rows exhausted. Increase ContactSettings.capacity."
            )
        if status:
            raise RuntimeError(f"MPM Lite invalid state/domain (status={status})")

    def snapshot(self) -> MPMSnapshot:
        """Export particle state and optional material history."""
        plastic = self.plastic_volume if self.is_plastic else self.mass[:0]
        determinant = gpu.empty_like(plastic)
        mpm_kernels().mpm_state.kernel.particle_report(
            self.x.as_cute(1),
            self.v.as_cute(1),
            self.F.as_cute(1),
            plastic.cute_flat,
            determinant.cute_flat,
            self.budget.workers(len(self.x)),
            self.status.cute_flat,
            gpu.current_stream().native_handle,
        )
        self.check()
        with allow_host_comm(
            reason="Export particle state and plastic history for a host snapshot"
        ):
            deformation = self.F.numpy(expected=np.float32).reshape(-1, 3, 3)
            result: MPMSnapshot = {
                "x": self.x.numpy(expected=np.float32),
                "v": self.v.numpy(expected=np.float32),
                "F": deformation,
                "time": self.steps * self.settings.dt,
            }
        if self.sections:
            parts: list[SectionSnapshot] = []
            for a in self.sections:
                with allow_host_comm(
                    reason="Export particle state and plastic history for a host snapshot"
                ):
                    part: SectionSnapshot = {
                        "strain": a.strain.numpy(expected=np.float32),
                        "omega": a.omega.numpy(expected=np.float32),
                    }
                if not a.rod:
                    with allow_host_comm(
                        reason="Export particle state and plastic history for a host snapshot"
                    ):
                        part["plastic"] = a.plastic.numpy(expected=np.float32)
                        part["director"] = deformation[a.span, :, 2]
                parts.append(part)
            if len(self.regions) == 1:
                part = parts[0]
                result["strain"] = part["strain"]
                result["omega"] = part["omega"]
                if "plastic" in part:
                    result["plastic"] = part["plastic"]
                if "director" in part:
                    result["director"] = part["director"]
            else:
                result["sections"] = parts
        if self.is_plastic:
            with allow_host_comm(
                reason="Export particle state and plastic history for a host snapshot"
            ):
                result["equivalent_strain"] = self.accumulated.numpy(
                    expected=np.float32
                )
                result["Jp"] = self.plastic_volume.numpy(expected=np.float32)
                result["J"] = determinant.numpy(expected=np.float32)
        return result
