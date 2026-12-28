"""Physical material inputs compiled once into native model parameters."""

import copy
from dataclasses import asdict, dataclass
from numbers import Real

import numpy as np

from enjade.common import runtime as gpu
from enjade.model.scene import Model
from enjade.model.mesh import (
    shell_mass,
    solid_mass,
    tensor,
    validate_array,
)


@dataclass(frozen=True, kw_only=True)
class AffineMaterial:
    """ABD orthogonality potential c * ||A.T @ A - I||², with c in joules.

    This coefficient is not Young's modulus. Mass and centre-of-mass inertia
    belong to each body. No independent material damping is currently modeled.
    """

    orthogonality_energy: float = 1e5

    def __post_init__(self):
        if not isinstance(self.orthogonality_energy, Real):
            raise ValueError("Orthogonality energy must be a real number")
        value = float(self.orthogonality_energy)
        limits = np.finfo(np.float32)
        if not np.isfinite(value) or not float(limits.tiny) <= value <= float(
            limits.max
        ):
            raise ValueError(
                "Orthogonality energy must be positive and representable in float32"
            )

    @classmethod
    def from_stiffness(cls, *, stiffness, volume):
        """Convert orthogonality stiffness (Pa) times reference volume (m³)."""
        stiffness, volume = float(stiffness), float(volume)
        if not all(np.isfinite(v) and v > 0 for v in (stiffness, volume)):
            raise ValueError("stiffness and volume must be finite and positive")
        return cls(orthogonality_energy=stiffness * volume)

    def to_dict(self):
        """Serializable SI material inputs."""
        return asdict(self)

    def create_body(self, points, triangles, *, mass, inertia, **body_options):
        """Create a BodyModel using SI geometry centred on its centre of mass.

        BodyModel owns pose, velocity, mode and collision options. Attach the
        result with Model.with_bodies and enable affine_bodies in Simulation.
        """
        from enjade.model.body_model import BodyModel

        return BodyModel(
            points=points,
            triangles=triangles,
            mass=mass,
            inertia=inertia,
            orthogonality_energy=self.orthogonality_energy,
            **body_options,
        )


def _pinned_indices(pinned_vertices, count):
    pins = np.asarray(pinned_vertices)
    if pins.ndim != 1 or (
        pins.size
        and (
            not np.issubdtype(pins.dtype, np.integer)
            or np.any(pins < 0)
            or np.any(pins >= count)
        )
    ):
        raise ValueError("Pinned vertex indices must be integers within the mesh")
    return pins.astype(np.int32)


@dataclass(frozen=True, kw_only=True)
class SolidMaterial:
    """Isotropic tetrahedral solid in SI units. Density is rest mass per m³."""

    young: float = 1e5
    poisson: float = 0.3
    density: float = 1e3
    damping: float = 0.0

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if self.young <= 0 or self.density <= 0 or self.damping < 0:
            raise ValueError("young and density must be positive and damping nonnegative")
        if not -1 < self.poisson < 0.5:
            raise ValueError("Require -1 < poisson < 0.5")

    def to_dict(self):
        return asdict(self)

    def create_model(
        self, vertices, tets, *, pinned_vertices=(), planes=(), contact=None, name="solid"
    ):
        """Lump each positively oriented rest tetrahedron's mass onto its four nodes."""
        q = tensor(vertices, "float32")
        if q.ndim != 2 or q.shape[1:] != (3,) or not len(q):
            raise ValueError("Expected nonempty (N,3) rest vertices")
        validate_array(q)
        cells = tets if isinstance(tets, gpu.Tensor) else np.asarray(tets)
        if (cells.ndim != 2 or cells.shape[1:] != (4,) or not len(cells)
                or np.dtype(cells.dtype).kind not in "iu"):
            raise ValueError("Expected nonempty (T,4) integer tetrahedron indices")
        if isinstance(cells, gpu.Tensor):
            if np.dtype(cells.dtype) != np.int32:
                validate_array(cells, lower=0, upper=len(q) - 1)
        elif cells.min() < 0 or cells.max() >= len(q):
            raise ValueError("Tetrahedron index out of range")
        cells = tensor(cells, "int32")
        pins = _pinned_indices(pinned_vertices, len(q))
        return Model.mesh(
            q, tets=cells, mass=solid_mass(q, cells, self.density),
            solid=(self.young, self.poisson, self.damping), pinned=pins,
            planes=planes, contact=copy.deepcopy(contact), name=name,
        )


@dataclass(frozen=True, kw_only=True)
class Plasticity:
    """Yield thresholds in principal log strain and radians, rate in 1/s."""

    yield_strain: float | None = None
    yield_angle: float | None = None
    rate: float = 50.0
    yield_stress: float | None = None
    hardening: float = 0.0
    fiber_yield: tuple[float, float] | None = None
    crease_softening: float = 0.0  # exponential decay per plastic radian

    def __post_init__(self):
        if (not np.isfinite(self.crease_softening) or self.crease_softening < 0
                or (self.crease_softening and self.yield_angle is None)):
            raise ValueError("Crease softening needs a bend threshold and nonnegative decay")
        if self.fiber_yield is not None:
            pair = np.asarray(self.fiber_yield, dtype=float)
            if (pair.shape != (2,) or not np.isfinite(pair).all() or (pair < 0).any()
                    or self.yield_strain is not None or self.yield_stress is not None):
                raise ValueError("Specify only two nonnegative material-axis yield strains")
            object.__setattr__(self, "fiber_yield", tuple(map(float, pair)))
        if not np.isfinite(self.hardening) or self.hardening < 0:
            raise ValueError("Hardening must be finite and nonnegative")
        if self.yield_stress is not None:
            if not np.isfinite(self.yield_stress) or self.yield_stress <= 0:
                raise ValueError("J2 yield stress must be positive and finite")
            if self.yield_strain is not None or self.yield_angle is not None:
                raise ValueError("Use a separate J2 solid or shell strain law")
            return
        if self.hardening:
            raise ValueError("Hardening requires J2 yield stress")
        if self.yield_strain is None and self.yield_angle is None and self.fiber_yield is None:
            raise ValueError("Specify a yield strain or bend angle")
        for threshold in (self.yield_strain, self.yield_angle):
            if threshold is not None and not (np.isfinite(threshold) and threshold >= 0):
                raise ValueError("Yield thresholds must be finite and nonnegative")
        if not (np.isfinite(self.rate) and self.rate > 0):
            raise ValueError("Plastic flow rate must be finite and positive")


@dataclass(frozen=True, kw_only=True)
class ShellMaterial:
    """Isotropic shell in SI, using MotoSim's physical parameter names.

    Density is kg/m³; thickness is m; young is Pa; damping times are s.
    Optional bending_modulus is N·m and replaces only the plate rigidity.
    The native stable Neo-Hookean membrane is not MotoSim's StVK law.
    """

    model: str = "stable_neo_hookean"
    #: Young’s modulus in pascals.
    young: float = 1e5
    #: Dimensionless Poisson ratio.
    poisson: float = 0.3
    #: Rest thickness in metres.
    thickness: float = 1e-3
    #: Volume density in kilograms per cubic metre.
    density: float = 1e3
    #: Membrane damping time in seconds.
    membrane_damping_time: float = 0.0
    #: Bending damping time in seconds.
    bending_damping_time: float = 0.0
    #: Optional plate rigidity in newton metres.
    bending_modulus: float | None = None

    @staticmethod
    def triangle_indices(faces):
        index_dtype = (
            np.dtype(faces.dtype)
            if isinstance(faces, gpu.Tensor)
            else np.asarray(faces).dtype
        )
        if index_dtype.kind not in "iu":
            raise ValueError("Triangle indices must be integers")
        return tensor(faces, "int32")

    def __post_init__(self):
        if self.model != "stable_neo_hookean":
            raise ValueError("Only the native stable_neo_hookean shell is supported")
        if not all(
            np.isfinite(value)
            for value in (
                self.young,
                self.poisson,
                self.thickness,
                self.density,
                self.membrane_damping_time,
                self.bending_damping_time,
                self.bending_modulus,
            )
            if value is not None
        ):
            raise ValueError("Shell material parameters must be finite")
        if min(self.young, self.thickness, self.density) <= 0:
            raise ValueError("young, thickness and density must be positive")
        if not -1 < self.poisson < 0.5:
            raise ValueError("Require -1 < poisson < 0.5")
        if min(self.membrane_damping_time, self.bending_damping_time) < 0:
            raise ValueError("Damping times must be nonnegative")
        if self.bending_modulus is not None and self.bending_modulus < 0:
            raise ValueError("bending_modulus must be nonnegative")

    @property
    def areal_density(self):
        """Rest surface mass in kg/m²."""
        return self.density * self.thickness

    @property
    def membrane_modulus(self):
        """Surface tensile modulus in N/m."""
        return self.young * self.thickness

    @property
    def bending_rigidity(self):
        """Plate rigidity in N·m, or the explicit fabric bending override."""
        if self.bending_modulus is not None:
            return self.bending_modulus
        return self.young * self.thickness**3 / (12 * (1 - self.poisson**2))

    def to_dict(self):
        """Serializable physical inputs; no derived kernel coefficients."""
        return asdict(self)

    def create_model(
        self,
        vertices,
        faces,
        *,
        pinned_vertices=(),
        planes=(),
        contact=None,
        name="cloth",
        plasticity=None,
        omit_nonmanifold_hinges=False,
    ):
        """Build a native metre-unit Model from stress-free 3D geometry."""
        q = tensor(vertices, "float32")
        tri = self.triangle_indices(faces)
        if q.ndim != 2 or q.shape[1:] != (3,):
            raise ValueError("Expected finite (N,3) rest vertices")
        if tri.ndim != 2 or tri.shape[1:] != (3,) or not len(tri):
            raise ValueError("Expected nonempty (T,3) integer triangle indices")
        validate_array(q)
        pins = _pinned_indices(pinned_vertices, len(q))
        mass = shell_mass(q, tri, self.areal_density)
        mu = self.membrane_modulus / (2 * (1 + self.poisson))
        lam = self.membrane_modulus * self.poisson / (1 - self.poisson**2)
        bending = self.bending_rigidity
        result = Model.mesh(
            q,
            tri,
            mass=mass,
            collision_thickness=0.5 * self.thickness,
            membrane=(mu, lam, mu * self.membrane_damping_time),
            bending=(bending, bending * self.bending_damping_time),
            pinned=pins,
            planes=planes,
            contact=copy.deepcopy(contact),
            name=name,
            plasticity=plasticity,
            omit_nonmanifold_hinges=omit_nonmanifold_hinges,
        )
        result.plate_bending(bending, self.bending_damping_time)
        result.validate()
        return result
