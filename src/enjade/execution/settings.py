"""Simulation and solver settings, defaults and model compatibility checks."""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence, Sized
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, Unpack

import numpy as np

from enjade.core.contracts import matches, setting_value

if TYPE_CHECKING:
    from enjade.backend import runtime as gpu
    from enjade.core.capabilities import (
        BoundaryParticles,
        BoundarySettings,
        SearchGeometry,
        SearchLayout,
    )
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.joints import JointModel

    class HybridOptions(TypedDict, total=False):
        residual_forwarding: bool
        linesearch: bool
        coarse_modes: int
        pdas: bool
        pd_cloth: bool
        cloth_final_lp: Literal["scalar", "component"]
        record_dat_stats: bool
        cloth_only_fb_offset: bool
        refinement: bool
        comparison: SolverComparison
        linesearch_method: Literal["endpoint", "integral"]
        outer_speed: float | None
        inner_rtol: float | None
        audit_contact_queues: bool
        pcg_radius: int
        pcg_neighbors: int

    class SolverContact(Protocol):
        radius: float
        self_contact: bool
        normal_form: str
        reference_area: float
        swept_prediction: bool
        rigid_dat: bool

    class _Elements(Protocol):
        @property
        def vertex_body(self) -> Sized | None: ...
        @property
        def tri_indices(self) -> Sized: ...
        @property
        def tet_indices(self) -> Sized: ...
        @property
        def dat_group(self) -> object | None: ...

    class _Plasticity(Protocol):
        @property
        def fiber_yield(self) -> tuple[float, float] | None: ...
        @property
        def yield_stress(self) -> float | None: ...

    class _ParticleOptions(BoundarySettings, Protocol):
        @property
        def local_dat(self) -> bool: ...

    class _ParticleState(BoundaryParticles, Protocol):
        @property
        def settings(self) -> _ParticleOptions: ...

    class SolverModel(SearchGeometry, Protocol):
        @property
        def bodies(self) -> Sequence[BodyModel]: ...
        @property
        def joints(self) -> Sequence[JointModel]: ...
        @property
        def planes(self) -> np.ndarray | gpu.Tensor: ...
        @property
        def contact(self) -> SolverContact: ...
        @property
        def data(self) -> _Elements: ...
        @property
        def mpm(self) -> _ParticleState | None: ...
        @property
        def mpm_point_pairs(self) -> bool: ...
        @property
        def plasticity(self) -> _Plasticity | None: ...
        def material_slice(self, material: str) -> slice: ...

    from enjade.core.budget import GridLimitModel

    class AutoBody(Protocol):
        @property
        def mode(self) -> str: ...

    class AutoElements(Protocol):
        @property
        def tri_indices(self) -> Sized: ...
        @property
        def dat_group(self) -> object | None: ...

    class AutoModel(GridLimitModel, Protocol):
        @property
        def bodies(self) -> Sequence[AutoBody]: ...
        @property
        def joints(self) -> Sized: ...
        @property
        def data(self) -> AutoElements: ...
        @property
        def single_ground_plane(self) -> bool: ...

    class AutoWorld(Protocol):
        @property
        def model(self) -> AutoModel: ...

    class SolverWorld(SearchLayout, Protocol):
        @property
        def model(self) -> SolverModel: ...
        @property
        def has_solid(self) -> bool: ...


def iteration_count(name: str, value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not 1 <= value <= np.iinfo(np.int32).max
    ):
        raise ValueError(f"{name} must be a positive int32 integer")
    return value.__index__()


@dataclass(frozen=True, slots=True)
class SolverComparison:
    """Explicit ablation controls. Defaults retain the production algorithm."""

    hybrid_ubt_jacobi_sweeps: int = 0
    hybrid_final_ubt: bool = False

    global_ccd: bool = False
    analytic_scalar_final: bool = False
    hybrid_joint_solver: Literal["maximal_jacobi", "primal_simplex_jacobi"] = (
        "maximal_jacobi"
    )

    analytic_motion_bounds: bool = False

    def validate(self, settings: SolverSettings):
        hybrid = settings.hybrid_dat_coordinates in ("unit", "mm")
        if type(self.analytic_scalar_final) is not bool or (
            self.analytic_scalar_final and not hybrid
        ):
            raise ValueError("Scalar final LP requires analytic Hybrid DAT")
        if type(self.analytic_motion_bounds) is not bool or (
            self.analytic_motion_bounds and (not hybrid or self.analytic_scalar_final)
        ):
            raise ValueError(
                "Primitive motion bounds require the analytic spatial Hybrid DAT solve"
            )
        if self.hybrid_joint_solver not in ("maximal_jacobi", "primal_simplex_jacobi"):
            raise ValueError("Unknown hybrid joint solver")
        if self.hybrid_joint_solver == "primal_simplex_jacobi" and (
            not hybrid or not settings.point_dat or self.hybrid_ubt_jacobi_sweeps
        ):
            raise ValueError(
                "Primal joint baseline requires Hybrid DAT with point DAT and no Jacobi UBT override"
            )
        if type(self.global_ccd) is not bool:
            raise ValueError("global_ccd must be a boolean")
        if self.global_ccd and (
            hybrid or settings.point_dat or settings.joint_dat or settings.refinement
        ):
            raise ValueError("Select one geometric acceptance method")
        if type(self.hybrid_final_ubt) is not bool:
            raise ValueError("hybrid_final_ubt must be a boolean")
        if type(
            self.hybrid_ubt_jacobi_sweeps
        ) is not int or self.hybrid_ubt_jacobi_sweeps not in (0, 1, 2, 4):
            raise ValueError("Experimental UBT accepts 1, 2 or 4 Jacobi sweeps")
        if (self.hybrid_ubt_jacobi_sweeps or self.hybrid_final_ubt) and not hybrid:
            raise ValueError("Explicit UBT requires hybrid DAT")


class _SettingsOwner(Protocol):
    @property
    def solver_options(self) -> SolverSettings: ...
    @solver_options.setter
    def solver_options(self, options: SolverSettings) -> None: ...


class _SettingsBinding:
    # Keep the owner out of dataclass copies, comparisons and serialization.
    __slots__ = ("_owner",)

    def bind_owner(self, owner: _SettingsOwner) -> None:
        from weakref import ref

        self._owner = ref(owner)


@dataclass(slots=True)
class SolverSettings(_SettingsBinding):
    """Solver configuration. Inner sets the PCG budget per outer iteration."""

    #: Maximum PCG iterations per outer iteration.
    inner: int = 5
    #: Forward residuals between iterations where supported.
    residual_forwarding: bool = True
    #: Include joint constraints in displacement truncation.
    joint_dat: bool = False
    #: Enable trial step length selection.
    linesearch: bool = True
    #: Maximum number of local DAT passes.
    dat_max_passes: int = 8
    #: Represent each rigid body with twelve affine coordinates.
    affine_bodies: bool = False
    #: Restore common tangent motion after local scalar truncation.
    point_dat: bool = False
    #: Number of low-frequency correction modes. Zero disables correction.
    coarse_modes: int = 0
    #: Predict sliding from the previous outer iteration's unprojected friction.
    pdas: bool = False
    pd_cloth: bool = False
    #: Automatic Hybrid DAT for cloth and solid grids, explicit unit or mm, or None for local DAT.
    hybrid_dat_coordinates: Literal["auto", "unit", "mm"] | None = "auto"
    #: Share one final LP fraction across XYZ per cloth vertex, or truncate each axis independently.
    cloth_final_lp: Literal["scalar", "component"] = "scalar"
    #: Collect device counters for dat_report.
    record_dat_stats: bool = False
    cloth_only_fb_offset: bool = False

    #: Refresh geometry every fourth outer iteration and restart the trial at each accepted anchor.
    refinement: bool = False
    comparison: SolverComparison = SolverComparison()
    #: Mesh contact work evaluation when line search is enabled.
    linesearch_method: Literal["endpoint", "integral"] = "endpoint"

    #: Optional mesh and analytic rigid Hybrid DAT exits. None preserves each configured iteration budget.
    outer_speed: float | None = None
    inner_rtol: float | None = None
    #: Check forced and incremental VT/EE queues against on-device reference results.
    audit_contact_queues: bool = False
    #: Search radius for a single sparse inverse factor on mesh PCG.
    #: Zero selects block Jacobi, one uses direct neighbors, two and three expand along strong paths.
    pcg_radius: int = 0
    #: Maximum off-diagonal blocks per row of the optional sparse inverse.
    #: Radius three with six neighbors ranks edges by trace and diagonal strength.
    pcg_neighbors: int = 6

    if TYPE_CHECKING:
        # The generated constructor accepts inputs normalized before first use.
        def __init__(
            self,
            inner: int | np.integer = ...,
            residual_forwarding: bool = ...,
            joint_dat: bool = ...,
            linesearch: bool = ...,
            dat_max_passes: int | np.integer = ...,
            affine_bodies: bool = ...,
            point_dat: bool = ...,
            coarse_modes: int = ...,
            pdas: bool = ...,
            pd_cloth: bool = ...,
            hybrid_dat_coordinates: Literal["auto", "unit", "mm"] | None = ...,
            cloth_final_lp: Literal["scalar", "component"] = ...,
            record_dat_stats: bool = ...,
            cloth_only_fb_offset: bool = ...,
            refinement: bool = ...,
            comparison: SolverComparison = ...,
            linesearch_method: Literal["endpoint", "integral"] = ...,
            outer_speed: float | None = ...,
            inner_rtol: float | None = ...,
            audit_contact_queues: bool = ...,
            pcg_radius: int = ...,
            pcg_neighbors: int = ...,
        ) -> None: ...

    def __setattr__(self, name: str, value: object):
        # During construction __post_init__ validates all fields together.
        if hasattr(self, name):
            updated = replace(self, **{name: value})
            if hasattr(self, "_owner") and (sim := self._owner()) is not None:
                sim.solver_options = updated
                return
            value = getattr(updated, name)
        object.__setattr__(self, name, value)

    def __getstate__(self):
        # Copies and serialized configurations contain only user settings.
        return {name: getattr(self, name) for name in SolverSettings.__slots__}

    def __setstate__(self, state: dict[str, object]):
        for name, value in state.items():
            object.__setattr__(self, name, value)

    @classmethod
    def mesh_hybrid(
        cls,
        *,
        inner: int = 10,
        coordinates: str = "unit",
        passes: int = 8,
        **options: Unpack[HybridOptions],
    ):
        """Production articulated mesh protocol. Set sweeps=5 on Simulation."""
        if coordinates not in ("unit", "mm"):
            raise ValueError("Mesh Hybrid DAT requires unit or mm coordinates")
        return cls(
            inner=inner,
            affine_bodies=True,
            joint_dat=True,
            point_dat=True,
            dat_max_passes=passes,
            hybrid_dat_coordinates=coordinates,
            **options,
        )

    def __post_init__(self):
        if type(self.pcg_radius) is not int or not 0 <= self.pcg_radius <= 3:
            raise ValueError("pcg_radius must be an integer from 0 to 3")
        if type(self.pcg_neighbors) is not int or self.pcg_neighbors not in (6, 9):
            raise ValueError("pcg_neighbors must be 6 or 9")
        if not self.pcg_radius and self.pcg_neighbors != 6:
            raise ValueError(
                "Set a positive pcg_radius to enable the wider sparse inverse"
            )
        if self.pcg_radius and self.coarse_modes:
            raise ValueError("Multihop cannot be combined with coarse correction")
        if not matches(self.comparison, SolverComparison):
            raise TypeError("comparison must be SolverComparison")
        for name in (
            "residual_forwarding",
            "joint_dat",
            "linesearch",
            "affine_bodies",
            "point_dat",
            "pd_cloth",
            "pdas",
            "record_dat_stats",
            "cloth_only_fb_offset",
            "refinement",
            "audit_contact_queues",
        ):
            setting_value(getattr(self, name), bool, f"{name} must be a boolean")
        for name in ("outer_speed", "inner_rtol"):
            v: float | None = getattr(self, name)
            if v is not None and (
                isinstance(v, (bool, np.bool_))
                or not matches(v, (int, float, np.number))
                or not np.isrealobj(v)
                or not np.isfinite(v)
                or v <= 0
            ):
                raise ValueError(f"{name} must be a positive finite tolerance")
        if self.inner_rtol is not None and self.inner_rtol >= 1:
            raise ValueError("inner_rtol must be below one")
        if self.linesearch_method not in ("endpoint", "integral"):
            raise ValueError("linesearch_method must be endpoint or integral")
        self.comparison.validate(self)
        if self.cloth_final_lp not in ("scalar", "component"):
            raise ValueError("cloth_final_lp must be scalar or component")
        if self.hybrid_dat_coordinates not in (None, "auto", "unit", "mm"):
            raise ValueError("hybrid_dat_coordinates must be auto, unit, mm or None")
        if (
            self.hybrid_dat_coordinates in ("unit", "mm")
            and self.affine_bodies != self.joint_dat
        ):
            raise ValueError(
                "Hybrid DAT requires affine_bodies and joint_dat to be enabled together"
            )
        if (self.record_dat_stats or self.cloth_only_fb_offset) and not (
            self.hybrid_dat_coordinates or self.comparison.global_ccd
        ):
            raise ValueError("These options require hybrid DAT or global CCD")
        if (
            isinstance(self.coarse_modes, bool)
            or not matches(self.coarse_modes, (int, np.integer))
            or self.coarse_modes < 0
        ):
            raise ValueError("coarse_modes must be a nonnegative integer")
        object.__setattr__(self, "inner", iteration_count("inner", self.inner))
        object.__setattr__(
            self,
            "dat_max_passes",
            iteration_count("dat_max_passes", self.dat_max_passes),
        )
        if self.joint_dat and not self.affine_bodies:
            raise ValueError(
                "joint_dat requires affine_bodies=True; the 6D rigid LP was removed"
            )


@dataclass(slots=True, kw_only=True)
class SimulationCfg:
    """Reusable inputs for one simulation. Each simulation copies its settings."""

    #: Seconds advanced by one call to step.
    dt: float = 1 / 240
    #: Outer dynamics iterations per step.
    sweeps: int = 10
    #: Gravity in model length units per second squared. None uses Earth gravity.
    gravity: tuple[float, float, float] | None = None
    #: Solver settings shared by all environments in this simulation.
    solver: SolverSettings = dataclass_field(default_factory=SolverSettings)
    #: Emit a startup summary through the "enjade" Python logger.
    log_startup: bool = False
    #: Start a local Viser server when creating the simulation.
    viewer: bool = False
    #: TCP port used when viewer is enabled.
    viewer_port: int = 8080
    #: Check linearized contact feasibility every N steps. Zero disables host diagnostics.
    contact_warning_interval: int = 0


def _auto_coordinates(
    model: AutoModel, options: SolverSettings
) -> Literal["unit"] | None:
    if getattr(model, "strands", None):
        return "unit"
    if options.comparison.global_ccd or options.refinement:
        return None
    if model.mpm is not None:
        from enjade.core.budget import MeshBudget

        return (
            "unit"
            if MeshBudget.requires_local_grid_contact(model)
            and options.affine_bodies == options.joint_dat
            else None
        )
    if (
        not model.soft_vertex_count
        or model.analytic_collision
        or model.joints
        or not model.contact.self_contact
        or not len(model.data.tri_indices)
        or model.data.dat_group is not None
        or any(b.mode != "static" for b in model.bodies)
    ):
        return None
    if len(model.planes) and not model.single_ground_plane:
        return None
    return "unit"


def effective_settings(worlds: Iterable[AutoWorld], requested: SolverSettings):
    """Resolve uniform choices once. A mixed batch keeps auto until world binding."""
    if requested.hybrid_dat_coordinates == "auto":
        modes = {_auto_coordinates(w.model, requested) for w in worlds}
        if len(modes) == 1:
            requested = replace(requested, hybrid_dat_coordinates=modes.pop())
    return requested


def requires_section_lp(model: SolverModel):
    return (
        getattr(model, "rod_sections", None) is not None
        and model.mpm is None
        and (model.analytic_collision or any(b.mode != "static" for b in model.bodies))
    )


def world_settings(world: SolverWorld, common: SolverSettings):
    model = world.model
    coordinates = common.hybrid_dat_coordinates
    if coordinates == "auto":
        coordinates = _auto_coordinates(model, common)
    search = common.linesearch
    if (
        not world.has_solid
        or model.mpm is not None
        or getattr(model, "rod_sections", None)
    ):
        search = False
    elif search:
        from enjade.execution.dual_state_step import TrialLineSearchAlgo

        mesh = (
            not common.affine_bodies
            and not model.soft_vertex_count
            and not model.joints
            and world.has_mesh_contact_pairs()
        )
        reason = TrialLineSearchAlgo.unsupported_reason(
            model, common.affine_bodies, mesh
        )
        if reason:
            warnings.warn(
                f"{reason}. Disabling line search for this world.",
                RuntimeWarning,
                stacklevel=3,
            )
            search = False
    method = common.linesearch_method if search else "endpoint"
    if (
        coordinates == common.hybrid_dat_coordinates
        and search == common.linesearch
        and method == common.linesearch_method
    ):
        return common
    return replace(
        common,
        hybrid_dat_coordinates=coordinates,
        linesearch=search,
        linesearch_method=method,
    )


def validate_contact_binding(contact: SolverContact, cloth_only_fb_offset: bool):
    if cloth_only_fb_offset:
        if contact.normal_form == "minmap":
            raise ValueError("Cloth-only FB offset requires FB contact")
        if abs(contact.radius - 0.0005) >= 1e-10:
            raise ValueError("Cloth-only FB offset requires a 0.5 mm contact radius")


def validate_solver_configuration(
    models: Iterable[SolverModel], options: SolverSettings
):
    models = tuple(models)
    for model in models:
        validate_contact_binding(model.contact, options.cloth_only_fb_offset)
        if requires_section_lp(model) and not (
            options.affine_bodies
            and options.joint_dat
            and options.point_dat
            and options.hybrid_dat_coordinates in ("auto", "unit")
        ):
            raise ValueError(
                "Rod sections with analytic or moving obstacles require SolverSettings.mesh_hybrid()"
            )
        if getattr(model, "rod_sections", None) and (
            options.pcg_radius or options.coarse_modes
        ):
            raise ValueError("Rod sections use chain preconditioning")
        if model.mpm is not None:
            from enjade.core.budget import MeshBudget

            # The topology determines the required route independently of
            # user switches. A disabled route must never change eligibility.
            coordinates = options.hybrid_dat_coordinates
            if coordinates == "auto":
                coordinates = _auto_coordinates(model, options)
            if MeshBudget.requires_local_grid_contact(model) and (
                not model.mpm.settings.local_dat or coordinates != "unit"
            ):
                raise ValueError(
                    "MPM mesh contact requires local grid DAT "
                    "(Stable Neo-Hookean, local_dat=True and hybrid_dat_coordinates='auto' or 'unit')"
                )
            if options.pcg_radius:
                raise ValueError("Matrix-free MPM requires block Jacobi PCG")
            if options.point_dat and not options.joint_dat:
                raise ValueError(
                    "Independent Point DAT is incompatible with MPM embeddings"
                )
            if options.hybrid_dat_coordinates in ("unit", "mm") and (
                options.hybrid_dat_coordinates != "unit"
                or (
                    (len(model.planes) or model.bodies)
                    and not model.mpm.settings.local_dat
                )
            ):
                raise ValueError(
                    "MPM Hybrid DAT requires a solid unit coordinates and local grid support for planes and bodies"
                )
        if model.plasticity is not None:
            if model.plasticity.fiber_yield is not None and len(model.data.tet_indices):
                raise ValueError("Directional yield requires a shell")
            if model.plasticity.yield_stress is not None and not len(
                model.data.tet_indices
            ):
                raise ValueError("J2 plasticity requires tetrahedral elements")
            if not len(model.data.tri_indices):
                raise ValueError("Plasticity requires shell or tetrahedral elements")
            if options.pd_cloth or options.coarse_modes:
                raise ValueError(
                    "Plastic reference updates require native FEM without a fixed coarse basis"
                )
    if options.refinement:
        for model in models:
            if (
                model.mpm is not None
                or model.analytic_collision
                or model.joints
                or options.joint_dat
                or options.point_dat
                or (model.bodies and not options.affine_bodies)
            ):
                raise ValueError(
                    "refinement supports mesh FEM and joint-free ABD with scalar DAT"
                )
    if options.pdas and any(
        model.mpm is not None or model.analytic_collision for model in models
    ):
        raise ValueError("PDAS requires mesh FEM contacts")
    if options.pd_cloth or options.coarse_modes:
        for model in models:
            if (
                model.mpm is not None
                or len(model.data.tet_indices)
                or not len(model.data.tri_indices)
            ):
                raise ValueError("Cloth PD and coarse modes require a triangle shell")
            if options.coarse_modes > model.soft_vertex_count:
                raise ValueError("coarse_modes exceeds the cloth vertex count")
