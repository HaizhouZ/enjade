"""Reusable inputs shared by generated contracts and specialized GPU regressions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, replace
from typing import TYPE_CHECKING, TypedDict, Unpack

import numpy as np
from numpy.typing import NDArray
from solver_helpers import box, cloth

from enjade import (
    ClothCfg,
    MPMCfg,
    MPMClay,
    MPMSettings,
    RodCfg,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
    STFLIPSettings,
    TriangleMeshCfg,
)
from enjade.api import _compile

if TYPE_CHECKING:
    from enjade.api.model import Model
    from enjade.core.layout.body_model import BodyModel
    from enjade.core.layout.cosserat import CosseratRod
    from enjade.core.layout.joints import JointModel
    from enjade.domains.mpm.particles import MPMAlgo


def sheets() -> ClothCfg:
    q = np.array(
        [[0.2, 0.2, 0.22], [0.28, 0.2, 0.22], [0.2, 0.28, 0.22], [0.28, 0.28, 0.22]]
    )
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    return ClothCfg(
        geometry=TriangleMeshCfg(
            vertices=np.vstack((q, q + [0.0, 0.0, 0.003])),
            faces=np.vstack((tri, tri + len(q))),
        ),
        material=ShellMaterial(thickness=0.0003),
    )


def strand() -> RodCfg:
    return RodCfg(centerline=np.linspace([0.16, 0.31, 0.4], [0.36, 0.31, 0.4], 13))


def clay_cfg(
    gravity: tuple[float, float, float] = (0, 0, -9.81),
    *,
    dt: float = 0.001,
    sweeps: int = 5,
) -> MPMCfg:
    cfg = MPMSettings(nodes=17, spacing=0.04, dt=dt, sweeps=sweeps, gravity=gravity)
    x = (np.indices((4, 2, 2)).reshape(3, -1).T - [1.5, 0.5, 0.5]) * 0.009 + 0.31
    return MPMCfg(positions=x, rest_volumes=0.008**3, material=MPMClay(), settings=cfg)


def particles(gravity: tuple[float, float, float] = (0, 0, -9.81)) -> MPMAlgo:
    from enjade.domains.mpm.particles import MPMAlgo

    spec = clay_cfg(gravity)
    assert spec.settings is not None
    return MPMAlgo(
        spec.positions,
        spec.rest_volumes,
        material=spec.material,
        settings=spec.settings,
    )


def solids(
    mixed: bool = True, gravity: tuple[float, float, float] = (0, 0, -9.81)
) -> SceneCfg:
    return SceneCfg(
        fem=sheets(),
        rods={"rod": strand()} if mixed else {},
        mpm={"mpm": clay_cfg(gravity)} if mixed else {},
    )


def fluid_scene(wall: str | None, *, size: int = 3) -> SceneCfg:
    from enjade import ClothCfg, ClothGridCfg, RodCfg, STFLIPCfg

    q = water(size)
    settings = fluid_settings(0.002, gravity=(0, 0, -9.81))
    cloths: dict[str, ClothCfg] = {}
    rods: dict[str, RodCfg] = {}
    particles: dict[str, MPMCfg] = {}
    scene = SceneCfg(
        fluids={"water": STFLIPCfg(positions=q, settings=settings)},
        cloth=cloths,
        rods=rods,
        mpm=particles,
    )
    if wall in ("cloth", "mixed"):
        cloths["wall"] = ClothCfg(
            geometry=ClothGridCfg(size=0.04, vertices_per_side=3),
            position=(0.14, 0.14, 0.08),
        )
    if wall in ("rod", "mixed"):
        rods["rope"] = RodCfg(
            centerline=np.linspace([0.04, 0.04, 0.1], [0.2, 0.04, 0.1], 11)
        )
    if wall == "mixed":
        c = np.array([0.2, 0.18, 0.14])
        x = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.006 + c
        particles["clay"] = MPMCfg(
            positions=x,
            rest_volumes=0.006**3,
            material=MPMClay(),
            settings=MPMSettings(nodes=24, spacing=0.012, dt=settings.dt, sweeps=5),
        )
    return scene


def snapshot(sim: Simulation) -> dict[str, NDArray[np.float32 | np.float64]]:
    """Per-environment state shared by frame comparisons and the performance gate."""
    model = sim.worlds[0].model
    data = {
        f"{field}-{name}": getattr(sim, field)(name).copy()
        for name in model.assets or ()
        for field in ("positions", "velocities")
    }
    if model.bodies:
        for field in ("body_pose", "body_velocity"):
            data[field] = np.stack(
                [getattr(w, field).numpy(expected=np.float32) for w in sim.worlds]
            )
    if not model.assets and model.soft_vertex_count:
        for field in ("positions", "velocities"):
            data[field] = np.stack([getattr(w, field)() for w in sim.worlds])
    if not data or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Missing or nonfinite simulation state")
    return data


def groups(scene: SceneCfg) -> dict[str, Mapping[str, object] | tuple[object, ...]]:
    return {
        f.name: group
        for f in fields(scene)
        if isinstance(group := getattr(scene, f.name), (Mapping, tuple)) and group
    }


def mixed() -> SceneCfg:
    return replace(fluid_scene("mixed"), obstacles=(box(center=(0.08, 0.20, 0.21)),))


def moving_box(affine: bool = False) -> Simulation:
    model = _compile.attach_bodies(cloth(5), [box(mode="kinematic")])
    return Simulation(
        model, cfg=SimulationCfg(sweeps=4, solver=SolverSettings(affine_bodies=affine))
    )


def _articulated(model: Model, scale: float = 1.0) -> Model:
    from enjade.core.layout.joints import JointModel

    bodies = [
        box(center=(-0.04, 0, 0.16)),
        box(center=(0.04, 0, 0.16), angular=(0, 0, 0.2)),
    ]
    bodies[0].points *= scale
    return _compile.attach_joints(
        _compile.attach_bodies(model, bodies),
        [
            JointModel(
                0,
                1,
                "revolute",
                parent_position=[0.04, 0, 0],
                child_position=[-0.04, 0, 0],
            )
        ],
    )


class _MakeOptions(TypedDict, total=False):
    audit_contact_queues: bool
    cloth_only_fb_offset: bool
    coarse_modes: int
    inner_rtol: float | None
    outer_speed: float | None
    pcg_radius: int
    pcg_neighbors: int
    record_dat_stats: bool
    refinement: bool


def make(
    n: int = 2,
    joint: bool = False,
    slack: float | None = None,
    **options: Unpack[_MakeOptions],
) -> Simulation:
    model = cloth(9, size=0.4, height=0.1)
    settings = SolverSettings(
        inner=10, linesearch=True, hybrid_dat_coordinates="auto", **options
    )
    if joint:
        model = _articulated(model)
        options.setdefault("record_dat_stats", True)
        settings = SolverSettings.mesh_hybrid(**options)
    model.contact.capacity = 4096
    sim = Simulation(
        model,
        num_envs=n,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=settings),
        cache_slack=slack,
        cache_capacity=8192,
    )
    for i, w in enumerate(sim.worlds):
        w.velocity[:81, 2].fill_(-0.1 * i)
    return sim


class FluidOptions(TypedDict, total=False):
    pressure_iterations: int
    flip: float
    jitter: float
    seed: int
    phase_scale: float
    shifts: int
    link_capacity: int
    viscosity: float
    viscosity_iterations: int
    surface_tension: float
    contact_angle: float | None
    hysteresis: float
    wetting_speed: float
    air_density: float
    coupling_iterations: int
    relaxation: float
    sparse: bool
    balanced: bool
    wall_slip: float | None
    diagnostics: bool
    warm_start: bool
    cache_bins: bool
    sort_particles: bool
    pressure_tolerance: float
    polynomial_pcg: bool | None
    coupling_tolerance: float
    conservative: bool


def fluid_settings(
    dt: float,
    *,
    gravity: tuple[float, float, float] = (0, 0, 0),
    **kwargs: Unpack[FluidOptions],
) -> STFLIPSettings:
    return STFLIPSettings(
        (0.28, 0.28, 0.32), dt, 0.008, 0.004, 0.001, gravity=gravity, **kwargs
    )


def water(size: int = 6) -> NDArray[np.float64]:
    return np.indices((size,) * 3).reshape(3, -1).T * 0.004 + [0.13, 0.13, 0.144]


def plate(pinned: bool = False, height: float = 0.12) -> Model:
    return SceneCfg(fem=plate_cfg(pinned, height), name="plate").to_model()


def plate_cfg(pinned: bool = False, height: float = 0.12) -> ClothCfg:
    q = np.array(
        [
            [0.04, 0.04, height],
            [0.24, 0.04, height],
            [0.04, 0.24, height],
            [0.24, 0.24, height],
        ]
    )
    return ClothCfg(
        geometry=TriangleMeshCfg(vertices=q, faces=[[0, 1, 2], [2, 1, 3]]),
        pinned_vertices=range(4) if pinned else (),
    )


def solid(model: Model, dt: float, options: SolverSettings | None = None) -> Simulation:
    return Simulation(
        model,
        cfg=SimulationCfg(
            dt=dt,
            gravity=(0, 0, 0),
            sweeps=5,
            solver=options or SolverSettings(hybrid_dat_coordinates="unit", inner=5),
        ),
    )


def pinned_strand() -> CosseratRod:
    return pinned_strand_cfg().compile_strand()


def pinned_strand_cfg() -> RodCfg:
    return RodCfg(centerline=np.linspace([0, 0, 0.2], [0.2, 0, 0.2], 21), pinned=(0,))


def slider() -> tuple[list[BodyModel], JointModel]:
    from enjade.core.layout.joints import JointModel

    bodies = [
        box(mode="static", center=(0.07, 0.14, 0.12)),
        box(center=(0.14, 0.14, 0.12)),
    ]
    joint = JointModel(
        0, 1, "prismatic", parent_position=(0.035, 0, 0), child_position=(-0.035, 0, 0)
    )
    return bodies, joint


def impact_tet() -> NDArray[np.float32]:
    return np.array(
        [[0.12, 0.12, 0.2], [0.48, 0.12, 0.2], [0.3, 0.48, 0.2], [0.3, 0.3, 0.12]],
        np.float32,
    )
