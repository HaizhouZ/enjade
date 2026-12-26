"""Reusable inputs shared by generated contracts and specialized GPU regressions."""
from collections.abc import Mapping
from dataclasses import fields, replace

import numpy as np
from solver_helpers import box

from enjade import (
    BondedSheets,
    CohesiveLaw,
    CosseratMaterial,
    FiberMaterial,
    MPMCfg,
    MPMClay,
    MPMSettings,
    SceneCfg,
    ShellMaterial,
    Simulation,
    SimulationCfg,
    SolverSettings,
    STFLIPSettings,
)
from enjade.model.scene import cloth


INTERFACE_LAW = CohesiveLaw(stiffness=1e5, strength=200, toughness=.75)


def sheets(material=None):
    return BondedSheets(
        material if material is not None else ShellMaterial(thickness=0.0003),
        [[0.2, 0.2, 0.22], [0.28, 0.2, 0.22], [0.2, 0.28, 0.22], [0.28, 0.28, 0.22]],
        [[0, 1, 2], [1, 3, 2]],
        gap=0.003,
        law=INTERFACE_LAW,
        **({"direction": [1, 0, 0]} if isinstance(material, FiberMaterial) else {}),
    )


def strand():
    return CosseratMaterial().create_rod(
        np.linspace([0.16, 0.31, 0.4], [0.36, 0.31, 0.4], 13)
    )


def clay_cfg(gravity=(0, 0, -9.81), *, dt=.001, sweeps=5):
    cfg = MPMSettings(nodes=17, spacing=0.04, dt=dt, sweeps=sweeps, gravity=gravity)
    x = (np.indices((4, 2, 2)).reshape(3, -1).T - [1.5, 0.5, 0.5]) * 0.009 + 0.31
    return MPMCfg(positions=x, rest_volumes=0.008**3, material=MPMClay(), settings=cfg)


def particles(gravity=(0, 0, -9.81)):
    return clay_cfg(gravity).build(None)


def solids(mixed=True, gravity=(0, 0, -9.81)):
    return SceneCfg(fem=sheets(), rods={"rod": strand()} if mixed else {},
                    mpm={"mpm": particles(gravity)} if mixed else {})


def fluid_scene(wall, *, size=3):
    from enjade import ClothCfg, ClothGridCfg, RodCfg, STFLIPCfg

    q = water(size)
    settings = fluid_settings(.002, gravity=(0, 0, -9.81), dynamic_topology=wall == "mixed")
    scene = SceneCfg(fluids={"water": STFLIPCfg(positions=q, settings=settings)})
    if wall in ("cloth", "mixed"):
        scene.cloth["wall"] = ClothCfg(
            geometry=ClothGridCfg(size=0.04, vertices_per_side=3),
            position=(0.14, 0.14, 0.08),
        )
    if wall in ("rod", "mixed"):
        scene.rods["rope"] = RodCfg(
            centerline=np.linspace([0.04, 0.04, 0.1], [0.2, 0.04, 0.1], 11)
        )
    if wall == "mixed":
        from stflip_suite import shell

        from enjade import TriangleMeshCfg

        c = np.array([0.2, 0.18, 0.14])
        x = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.006 + c
        vertices, faces = shell(np.full(3, 0.024), c - 0.012, 1, True)
        scene.mpm["clay"] = MPMCfg(
            positions=x,
            rest_volumes=0.006**3,
            material=MPMClay(),
            settings=MPMSettings(nodes=24, spacing=0.012, dt=settings.dt, sweeps=5),
            surface=TriangleMeshCfg(vertices=vertices, faces=faces),
        )
    return scene


def snapshot(sim):
    """Per-environment state shared by frame comparisons and the performance gate."""
    model = sim.worlds[0].model
    data = {f"{field}-{name}": getattr(sim, field)(name).copy()
            for name in model.assets or () for field in ("positions", "velocities")}
    if model.bodies:
        for field in ("body_pose", "body_velocity"):
            data[field] = np.stack([getattr(w, field).numpy() for w in sim.worlds])
    if not model.assets and model.soft_vertex_count:
        for field in ("positions", "velocities"):
            data[field] = np.stack([getattr(w, field)() for w in sim.worlds])
    if not data or not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Missing or nonfinite simulation state")
    return data


def groups(scene):
    return {f.name: group for f in fields(scene)
            if isinstance(group := getattr(scene, f.name), (Mapping, tuple)) and group}


def mixed():
    return replace(fluid_scene("mixed"), obstacles=(box(center=(.08, .20, .21)),))


def moving_box(affine=False):
    model = cloth(5).with_bodies([box(mode="kinematic")])
    return Simulation(model, cfg=SimulationCfg(sweeps=4, solver=SolverSettings(affine_bodies=affine)))


def _articulated(model, scale=1.0):
    from enjade.model.joints import JointModel

    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16), angular=(0, 0, 0.2))]
    bodies[0].points *= scale
    return model.with_bodies(bodies).with_joints(
        [JointModel(0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0])]
    )


def make(n=2, joint=False, slack=None, **options):
    model = cloth(9, size=0.4, height=0.1)
    settings = SolverSettings(inner=10, linesearch=True, hybrid_dat_coordinates="auto", **options)
    if joint:
        model = _articulated(model)
        settings = SolverSettings.mesh_hybrid(record_dat_stats=True, **options)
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


def fluid_settings(dt, *, gravity=(0, 0, 0), **kwargs):
    return STFLIPSettings(
        (0.28, 0.28, 0.32), dt, 0.008, 0.004, 0.001, gravity=gravity, **kwargs
    )


def water(size=6):
    return np.indices((size,) * 3).reshape(3, -1).T * 0.004 + [0.13, 0.13, 0.144]


def plate(pinned=False, height=0.12):
    q = np.array(
        [
            [0.04, 0.04, height],
            [0.24, 0.04, height],
            [0.04, 0.24, height],
            [0.24, 0.24, height],
        ]
    )
    return ShellMaterial().create_model(
        q, [[0, 1, 2], [2, 1, 3]], pinned_vertices=range(4) if pinned else ()
    )


def solid(model, dt, options=None):
    return Simulation(
        model,
        cfg=SimulationCfg(
            dt=dt,
            gravity=(0, 0, 0),
            sweeps=5,
            solver=options or SolverSettings(hybrid_dat_coordinates="unit", inner=5),
        ),
    )


def pinned_strand():
    return CosseratMaterial().create_rod(np.linspace([0, 0, .2], [.2, 0, .2], 21), pinned=[0])


def slider():
    from enjade.model.joints import JointModel

    bodies = [box(mode="static", center=(.07, .14, .12)), box(center=(.14, .14, .12))]
    joint = JointModel(0, 1, "prismatic", parent_position=(.035, 0, 0), child_position=(-.035, 0, 0))
    return bodies, joint


def impact_tet():
    return np.array([[.12, .12, .2], [.48, .12, .2], [.3, .48, .2], [.3, .3, .12]], np.float32)
