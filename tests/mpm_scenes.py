"""Shared scenes and numerical checks for solid MPM regression tests."""

from collections.abc import Sequence
from typing import Literal, Protocol, TypedDict

import numpy as np
import trimesh
from contracts.scenes import impact_tet
from numpy.typing import NDArray

from enjade.api import _compile
from enjade.api.model import ContactSettings, Model
from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
from enjade.core.layout.body_model import BodyModel
from enjade.core.layout.primitive import Primitive
from enjade.domains.mpm.particles import MPMAlgo, MPMMaterial, MPMSand, MPMSettings


def grid_assembly(sim: Simulation):
    assembly = sim.execution.solvers[0].mpm_assembly
    assert assembly is not None
    return assembly


class BoxCreation(Protocol):
    def box(self, *, extents: Sequence[float]) -> trimesh.Trimesh: ...


def _box(creation: BoxCreation, size: Sequence[float]) -> trimesh.Trimesh:
    return creation.box(extents=size)


def kinematic_box(
    size: Sequence[float], start: Sequence[float], name: str
) -> BodyModel:
    box = _box(trimesh.creation, size)
    return BodyModel(
        box.vertices,
        box.faces,
        1,
        box.moment_inertia / box.volume,
        translation=np.asarray(start),
        mode="kinematic",
        name=name,
    )


def make_scene(
    *, dynamic: bool = False, sweeps: int = 20
) -> tuple[MPMAlgo, Simulation, BodyModel]:
    from mpm_lite_contact import make_scene as slab

    m, sim, body = slab(dynamic=dynamic, sweeps=sweeps)
    assert m is not None
    return m, sim, body


def simulation(
    model: Model, solver: SolverSettings, cache_slack: float | None = None
) -> tuple[MPMAlgo, Simulation]:
    assert model.mpm is not None
    cfg = model.mpm.settings
    options = SimulationCfg(
        dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps, solver=solver
    )
    sim = Simulation(model, cfg=options, cache_slack=cache_slack)
    assert sim.mpm is not None
    return sim.mpm, sim


def block(
    sand: bool, side: int = 16, sweeps: int = 8, inner: int = 5
) -> tuple[MPMAlgo, Simulation]:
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
    model = _compile.mesh([], mpm=m, planes=[(0, 0, 1, 0.2)])
    return simulation(model, SolverSettings(inner=inner))


def tet(sweeps: int = 3) -> tuple[MPMAlgo, Simulation]:
    cfg = MPMSettings(
        nodes=13, spacing=0.05, boundary=1, sweeps=sweeps, gravity=(0, 0, 0)
    )
    m = MPMAlgo(
        [[0.3, 0.24, 0.219]], [0.01**3], [[0, 0, -10]], settings=cfg, material=MPMSand()
    )
    return simulation(
        impact_model(m),
        SolverSettings(inner=5, hybrid_dat_coordinates="unit", record_dat_stats=True),
    )


def impact_model(m: MPMAlgo, *, planes: Sequence[Sequence[float]] = ()) -> Model:
    return _compile.mesh(
        impact_tet(),
        tets=[[0, 2, 1, 3]],
        mass=0.01,
        solid=(1e4, 0.3, 0),
        contact=ContactSettings(margin=0.003, friction=0.0),
        mpm=m,
        planes=planes,
    )


def tet_gap(m: MPMAlgo, sim: Simulation):
    p = sim.world.positions()[m.fem_offset : m.fem_offset + 4]
    normal = np.cross(p[1] - p[0], p[2] - p[0])
    normal /= np.linalg.norm(normal)
    sample = m.embedding_state.positions.numpy(expected=np.float32)

    # Short impacts leave the second patch beyond x=.5.
    def distance(points: NDArray[np.float32]):
        return ((points[points[:, 0] < 0.5] - p[0]) @ normal).min()

    return distance(m.x.numpy(expected=np.float32)), distance(sample), p


def local_scene(
    local: bool,
    sweeps: int = 3,
    speed: float = 10.0,
    n: int = 1,
    cap: int = 1024,
    elastic: bool = False,
    *,
    affine: bool = False,
    cache_slack: float | None = None,
    obstacle: str | None = None,
    spatial: bool | str = True,
    incline: bool = False,
    primitive: Primitive | Literal["convex"] | None = None,
) -> tuple[MPMAlgo, Simulation]:
    cfg = MPMSettings(
        nodes=25,
        spacing=0.04,
        boundary=1,
        gravity=(0.0, 0.0, 0.0),
        sweeps=sweeps,
        local_dat=local,
        active_node_capacity=cap,
    )
    if elastic:
        pts = (np.indices((4, 4, 4)).reshape(3, -1).T - 1.5) * 0.01
        x = np.vstack((pts + [0.315, 0.247, 0.234], pts + [0.711, 0.247, 0.234]))
    else:
        pts = np.indices((n, n, 1)).reshape(3, -1).T * 0.011
        pts[:, :2] -= (n - 1) * 0.0055
        x = np.vstack((pts + [0.315, 0.247, 0.219], pts + [0.711, 0.247, 0.219]))
    v = np.tile([0, 0, -speed], (len(x), 1))
    m = MPMAlgo(
        x, 0.01**3, v, settings=cfg, material=MPMMaterial() if elastic else MPMSand()
    )
    # The two planes are clear of the patches during this short impact.
    planes = [[0, 0, 1, 0.035], [1, 0, 0, 0.02]] if obstacle is not None else []
    if incline:
        # Catch the distant patch while the near patch hits the slab.
        h = 2**-0.5
        planes.append([-h, 0, h, -0.56 * h])
    if obstacle in (None, "tet"):
        model = impact_model(m, planes=planes)
    else:
        slab = kinematic_box([0.36, 0.36, 0.06], [0.30, 0.24, 0.17], "slab")
        slab.mode = "kinematic" if obstacle == "rotating" else obstacle
        if primitive == "convex":
            from enjade.core.layout.primitive import ConvexPolyhedron

            slab.convex_parts = (
                ConvexPolyhedron(
                    slab.points, tuple(np.asarray(slab.triangles, dtype=np.int32))
                ),
            )
        elif primitive is not None:
            slab.primitives = (primitive,)
        model = _compile.mesh(
            [],
            bodies=[slab],
            planes=planes,
            mpm=m,
            contact=ContactSettings(margin=0.003, friction=0.0),
        )
    coordinates = "auto" if spatial == "auto" else ("unit" if spatial else None)
    solver = SolverSettings(
        affine_bodies=affine,
        joint_dat=affine,
        inner=5,
        residual_forwarding=False,
        hybrid_dat_coordinates=coordinates,
        record_dat_stats=spatial is True,
    )
    return simulation(model, solver, cache_slack)


class ImpactFrame(TypedDict):
    dz: float
    free_vz: float
    near_vz: float
    rows: int | None
    solver: str


def mixed_trial(
    obstacle: str | None,
    spatial: bool | str = True,
    *,
    graph: bool = True,
    steps: int = 3,
    elastic: bool = False,
    speed: float = 10.0,
    n: int = 4,
    cap: int = 2048,
    incline: bool = False,
):
    m, s = local_scene(
        True,
        n=n,
        cap=cap,
        speed=speed,
        obstacle=obstacle,
        spatial=spatial,
        incline=incline,
        elastic=elastic,
    )
    if graph:
        s.enable_graph()
    w = s.world
    assert s.effective_pcg_options[0].hybrid_dat_coordinates == "unit"
    frames: list[ImpactFrame] = []
    points, tools = (
        [m.x.numpy(expected=np.float32)],
        [w.positions()[m.fem_offset :]],
    )
    m.check()
    for t in range(1, steps + 1):
        if obstacle == "rotating":
            a = 0.30 * t / steps
            w.set_body_target(
                "slab",
                [0.30, 0.24, 0.17 + 0.012 * t / steps],
                [np.cos(a), 0, np.sin(a), 0],
            )
        elif obstacle == "kinematic":
            w.set_body_target("slab", [0.30, 0.24, 0.17 + 0.018 * t], [1, 0, 0, 0])
        s.step()
        m.check()
        points.append(m.x.numpy(expected=np.float32))
        shape = w.positions()[m.fem_offset :]
        tools.append(shape)
        if obstacle in (None, "tet"):
            interior, surface, p = tet_gap(m, s)
            assert interior > 0
            dz = p[:, 2].mean() - 0.18
        else:
            # Signed distance in the slab's current local frame.
            center = shape.mean(0)
            axes = np.asarray(shape[[4, 2, 1]] - shape[0])
            axes /= np.asarray(np.linalg.norm(axes, axis=1, keepdims=True))
            d = abs(
                (m.embedding_state.positions.numpy(expected=np.float32) - center)
                @ axes.T
            ) - [
                0.18,
                0.18,
                0.03,
            ]
            surface = (
                np.sqrt(np.sum(np.maximum(d, 0) ** 2, axis=1))
                + np.minimum(d.max(axis=1), 0)
            ).min()
            dz = center[2] - 0.17
        assert surface > (0 if elastic or obstacle is None else 0.005)
        near, far = np.split(m.v.numpy(expected=np.float32)[:, 2], 2)
        report = s.dat_report()
        assert "dat_solver" in report
        if spatial is True:
            assert "final_rows" in report
        frames.append(
            {
                "dz": float(dz),
                "free_vz": float(far.mean()),
                "near_vz": float(near.mean()),
                "rows": report.get("final_rows"),
                "solver": report["dat_solver"],
            }
        )
    return frames, np.array(points), np.array(tools)
