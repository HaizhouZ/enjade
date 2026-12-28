"""Shared scenes and numerical checks for solid MPM regression tests."""

import numpy as np
import trimesh
from contracts.scenes import impact_tet

from enjade.model.body_model import BodyModel
from enjade.model.particles import MPMAlgo, MPMMaterial, MPMSand, MPMSettings
from enjade.model.scene import ContactSettings, Model
from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings


def kinematic_box(size, start, name):
    box = trimesh.creation.box(extents=size)
    return BodyModel(
        box.vertices,
        box.faces,
        1,
        box.moment_inertia / box.volume,
        translation=start,
        mode="kinematic",
        name=name,
    )


def make_scene(**options):
    from mpm_lite_contact import make_scene as slab

    return slab(**options)


def simulation(model, solver, cache_slack=None):
    cfg = model.mpm.settings
    options = SimulationCfg(dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps, solver=solver)
    return model.mpm, Simulation(model, cfg=options, cache_slack=cache_slack)


def block(sand, side=16, sweeps=8, inner=5):
    h = 0.02
    dx = h / 2
    width = dx * side
    base = np.array([0.4 - width / 2, 0.4 - width / 2, 0.208])
    x = base + (np.indices((side,) * 3).reshape(3, -1).T + 0.5) * dx
    v = np.tile([0.15, 0.0, -1.6], (len(x), 1))
    cfg = MPMSettings(
        nodes=41,
        spacing=h,
        dt=0.002,
        gravity=(0.0, 0.0, 0.0),
        boundary=2,
        sweeps=sweeps,
        active_node_capacity=(side // 2 + 8) ** 3,
    )
    material = MPMSand() if sand else MPMMaterial()
    m = MPMAlgo(x, dx**3, v, settings=cfg, material=material)
    surface = {}
    if not sand:
        cube = trimesh.creation.box(extents=[width] * 3)
        cube.apply_translation(base + width / 2)
        surface = {"mpm_surface_vertices": cube.vertices, "mpm_surface_triangles": cube.faces}
    model = Model.mesh([], mpm=m, planes=[(0, 0, 1, 0.2)], **surface)
    return simulation(model, SolverSettings(inner=inner))


def tet(sweeps=3):
    cfg = MPMSettings(nodes=13, spacing=.05, boundary=1, sweeps=sweeps, gravity=(0, 0, 0))
    m = MPMAlgo([[.3, .24, .219]], [.01**3], [[0, 0, -10]], settings=cfg, material=MPMSand())
    return simulation(impact_model(m), SolverSettings(inner=5, hybrid_dat_coordinates="unit", record_dat_stats=True))


def impact_model(m, **options):
    return Model.mesh(impact_tet(), tets=[[0, 2, 1, 3]], mass=.01, solid=(1e4, .3, 0),
                      contact=ContactSettings(margin=.003, friction=0.), mpm=m, **options)


def tet_gap(m, sim):
    p = sim.world.positions()[m.fem_offset:m.fem_offset + 4]
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    normal /= np.linalg.norm(normal)
    sample = m.embedding_state.positions.numpy()
    # Short impacts leave the second patch beyond x=.5.
    def distance(points):
        return ((points[points[:, 0] < .5] - p[0]) @ normal).min()
    return distance(m.x.numpy()), distance(sample), p


def local_scene(
    local,
    sweeps=3,
    speed=10.0,
    n=1,
    cap=1024,
    elastic=False,
    *,
    affine=False,
    cache_slack=None,
    obstacle=None,
    spatial=True,
    fields=1,
    incline=False,
    primitive=None,
):
    cfg = MPMSettings(
        nodes=25,
        spacing=0.04,
        boundary=1,
        gravity=(0.0, 0.0, 0.0),
        sweeps=sweeps,
        local_dat=local,
        active_node_capacity=cap,
        field_capacity=fields,
    )
    surface = {}
    if elastic:
        cubes = [
            trimesh.creation.box(extents=[0.04] * 3).apply_translation([cx, 0.247, 0.234])
            for cx in (0.315, 0.711)
        ]
        box = trimesh.util.concatenate(cubes)
        surface = {"mpm_surface_vertices": box.vertices, "mpm_surface_triangles": box.faces}
        pts = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.01
        x = np.vstack((pts + [0.315, 0.247, 0.234], pts + [0.711, 0.247, 0.234]))
    else:
        pts = np.indices((n, n, 1)).reshape(3, -1).T * 0.011
        pts[:, :2] -= (n - 1) * 0.0055
        x = np.vstack((pts + [0.315, 0.247, 0.219], pts + [0.711, 0.247, 0.219]))
    v = np.tile([0, 0, -speed], (len(x), 1))
    m = MPMAlgo(x, 0.01**3, v, settings=cfg, material=MPMMaterial() if elastic else MPMSand())
    # The two planes are clear of the patches during this short impact.
    planes = [[0, 0, 1, 0.035], [1, 0, 0, 0.02]] if obstacle is not None else []
    if incline:
        # Catch the distant patch while the near patch hits the slab.
        h = 2**-0.5
        planes.append([-h, 0, h, -0.56 * h])
    if obstacle in (None, "tet"):
        model = impact_model(m, planes=planes, **surface)
    else:
        slab = kinematic_box([0.36, 0.36, 0.06], [0.30, 0.24, 0.17], "slab")
        slab.mode = "kinematic" if obstacle == "rotating" else obstacle
        if primitive == "convex":
            from enjade.model.primitive import ConvexPolyhedron
            slab.convex_parts = (ConvexPolyhedron(slab.points, slab.triangles),)
        elif primitive is not None:
            slab.primitives = (primitive,)
        model = Model.mesh([], bodies=[slab], planes=planes, mpm=m,
                           contact=ContactSettings(margin=.003, friction=0.), **surface)
    coordinates = "auto" if spatial == "auto" else ("unit" if spatial else None)
    solver = SolverSettings(affine_bodies=affine, joint_dat=affine, inner=5, residual_forwarding=False,
                            hybrid_dat_coordinates=coordinates, record_dat_stats=spatial is True)
    return simulation(model, solver, cache_slack)


def mixed_trial(obstacle, spatial=True, *, graph=True, steps=3, elastic=False, speed=10., n=4, cap=2048, incline=False):
    m, s = local_scene(True, n=n, cap=cap, speed=speed, obstacle=obstacle, spatial=spatial,
                       incline=incline, elastic=elastic)
    if graph:
        s.enable_graph()
    w = s.world
    assert s.effective_pcg_options[0].hybrid_dat_coordinates == "unit"
    frames, points, tools = [], [m.x.numpy()], [w.positions()[m.fem_offset:]]
    m.check()
    for t in range(1, steps + 1):
        if obstacle == "rotating":
            a = .30 * t / steps
            w.set_body_target("slab", [.30, .24, .17 + .012 * t / steps], [np.cos(a), 0, np.sin(a), 0])
        elif obstacle == "kinematic":
            w.set_body_target("slab", [.30, .24, .17 + .018 * t], [1, 0, 0, 0])
        s.step()
        m.check()
        points.append(m.x.numpy())
        shape = w.positions()[m.fem_offset:]
        tools.append(shape)
        if obstacle in (None, "tet"):
            interior, surface, p = tet_gap(m, s)
            assert interior > 0
            dz = p[:, 2].mean() - .18
        else:
            # Signed distance in the slab's current local frame.
            center = shape.mean(0)
            axes = shape[[4, 2, 1]] - shape[0]
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            d = abs((m.embedding_state.positions.numpy() - center) @ axes.T) - [.18, .18, .03]
            surface = (np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)).min()
            dz = center[2] - .17
        assert surface > (0 if elastic or obstacle is None else .005)
        near, far = np.split(m.v.numpy()[:, 2], 2)
        report = s.dat_report()
        frames.append(dict(dz=dz, free_vz=far.mean(), near_vz=near.mean(), rows=report.get("final_rows"),
                           solver=report.get("dat_solver")))
    return frames, np.array(points), np.array(tools)
