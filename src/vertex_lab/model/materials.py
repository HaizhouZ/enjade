"""Physical shell inputs compiled once into the native material representation."""

import copy
from dataclasses import asdict, dataclass

import numpy as np
from vertex_lab.common import runtime as gpu

from vertex_lab.model.cloth import area_lumped_mass
from vertex_lab.model.preparation import plate_bending, validate_array, tensor
from vertex_lab.model.model import Model


@dataclass(frozen=True, kw_only=True)
class ShellMaterial:
    """Isotropic shell in SI, using MotoSim's physical parameter names.

    Density is kg/m³; thickness is m; young is Pa; damping times are s.
    Optional bending_modulus is N·m and replaces only the plate rigidity.
    The native stable Neo-Hookean membrane is not MotoSim's StVK law.
    """

    model: str = "stable_neo_hookean"
    young: float = 1e5
    poisson: float = 0.3
    thickness: float = 1e-3
    density: float = 1e3
    membrane_damping_time: float = 0.0
    bending_damping_time: float = 0.0
    bending_modulus: float | None = None

    def __post_init__(self):
        if self.model != "stable_neo_hookean":
            raise ValueError("Only the native stable_neo_hookean shell is supported")
        values = asdict(self)
        values.pop("model")
        if not all(np.isfinite(v) for v in values.values() if v is not None):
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
    ):
        """Build a native metre-unit Model from stress-free 3D geometry."""
        q = tensor(vertices, "float64")
        index_dtype = (
            np.dtype(faces.dtype)
            if isinstance(faces, gpu.Tensor)
            else np.asarray(faces).dtype
        )
        if index_dtype.kind not in "iu":
            raise ValueError("Triangle indices must be integers")
        tri = tensor(faces, "int32")
        if q.ndim != 2 or q.shape[1:] != (3,):
            raise ValueError("Expected finite (N,3) rest vertices")
        if tri.ndim != 2 or tri.shape[1:] != (3,) or not len(tri):
            raise ValueError("Expected nonempty (T,3) integer triangle indices")
        validate_array(q)
        pins = np.asarray(pinned_vertices)
        if pins.ndim != 1 or (
            pins.size
            and (
                not np.issubdtype(pins.dtype, np.integer)
                or np.any(pins < 0)
                or np.any(pins >= len(q))
            )
        ):
            raise ValueError("Pinned vertex indices must be integers within the mesh")
        mass = area_lumped_mass(q, tri, self.areal_density)
        mu = self.membrane_modulus / (2 * (1 + self.poisson))
        lam = self.membrane_modulus * self.poisson / (1 - self.poisson**2)
        bending = self.bending_rigidity
        result = Model.mesh(
            q,
            tri,
            mass=mass,
            membrane=(mu, lam, mu * self.membrane_damping_time),
            bending=(bending, bending * self.bending_damping_time),
            pinned=pins.astype(np.int32),
            planes=planes,
            contact=copy.deepcopy(contact),
            name=name,
        )
        plate_bending(result, bending, self.bending_damping_time)
        result.validate()
        validate_array(result.data["particle_mass"], lower=1e-45)
        return result
