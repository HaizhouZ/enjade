"""Shared scenes and numerical checks for solid MPM regression tests."""

import hashlib

import numpy as np
import trimesh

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


def block(sand, sorted_transfer, side=16, sweeps=8, inner=5):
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
        sorted_transfer=sorted_transfer,
    )
    material = MPMSand() if sand else MPMMaterial()
    m = MPMAlgo(x, dx**3, v, settings=cfg, material=material)
    surface = {}
    if not sand:
        cube = trimesh.creation.box(extents=[width] * 3)
        cube.apply_translation(base + width / 2)
        surface = {
            "mpm_surface_vertices": cube.vertices,
            "mpm_surface_triangles": cube.faces,
        }
    model = Model.mesh([], mpm=m, planes=[(0, 0, 1, 0.2)], **surface)
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt,
            gravity=cfg.gravity,
            sweeps=sweeps,
            solver=SolverSettings(inner=inner),
        ),
    )
    return m, sim


def tet(sorted_transfer, sweeps=3):
    q = np.array(
        [[0.12, 0.12, 0.2], [0.48, 0.12, 0.2], [0.3, 0.48, 0.2], [0.3, 0.3, 0.12]],
        np.float32,
    )
    cfg = MPMSettings(
        nodes=13,
        spacing=0.05,
        boundary=1,
        sweeps=sweeps,
        gravity=(0, 0, 0),
        sorted_transfer=sorted_transfer,
    )
    m = MPMAlgo(
        [[0.3, 0.24, 0.219]], [0.01**3], [[0, 0, -10]], settings=cfg, material=MPMSand()
    )
    model = Model.mesh(
        q,
        tets=[[0, 2, 1, 3]],
        mass=0.01,
        solid=(1e4, 0.3, 0),
        contact=ContactSettings(margin=0.003, friction=0.0),
        mpm=m,
    )
    options = SolverSettings(
        inner=5, hybrid_dat_coordinates="unit", record_dat_stats=True
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt, gravity=cfg.gravity, sweeps=cfg.sweeps, solver=options
        ),
    )
    return m, sim


def trial(name, sorted_transfer, side, steps):
    if name == "tet":
        steps = min(steps, 16)
        m, sim = tet(sorted_transfer)
    elif name == "slab":
        m, sim, _, _ = make_scene(dynamic=True, sorted_transfer=sorted_transfer)
    else:
        m, sim = block(name == "sand", sorted_transfer, side)
    w = sim.worlds[0]
    initial = {
        "x": m.x.numpy(),
        "v": m.v.numpy(),
        "F": m.F.numpy(),
        "G": m.G.numpy(),
        "volume": m.volume.numpy(),
        "geometry": w.position_data.numpy(),
        "triangles": w.model.surface_triangles.numpy(),
    }
    if name == "slab":
        initial["body_velocity"] = w.body_velocity.numpy()
    if name == "tet":
        initial["tets"] = w.model.data.tet_indices.numpy()
    if m.is_plastic:
        initial["Jp"] = m.plastic_volume.numpy()
    digest = hashlib.sha256(b"".join(v.tobytes() for v in initial.values())).hexdigest()
    sim.enable_graph()
    gaps = []
    heights = []
    jmin = []
    terminal_rows = []
    for _ in range(steps):
        sim.step()
        snap = m.snapshot()
        x = snap["x"]
        z = (
            0.2
            if name != "slab"
            else w.positions()[w.model.soft_vertex_count :, 2].max()
        )
        if name == "tet":
            p = w.positions()[m.fem_offset : m.fem_offset + 4]
            norm = np.cross(p[1] - p[0], p[2] - p[0])
            gap = float((x[0] - p[0]) @ norm / np.linalg.norm(norm))
            gaps.append([gap, gap])
            terminal_rows.append(sim.dat_report()["final_rows"])
        else:
            gaps.append(
                [
                    float(x[:, 2].min() - z),
                    float(m.embedding_state.positions.numpy()[:, 2].min() - z),
                ]
            )
        heights.append(float(np.ptp(x[:, 2])))
        jmin.append(float(np.linalg.det(snap["F"]).min()))
    if name == "slab":
        snap["body_velocity"] = w.body_velocity.numpy()
    if name == "tet":
        snap["fem"] = p
    result = {
        "initial": digest,
        "min_gap_m": np.min(gaps, axis=0).tolist(),
        "min_J": min(jmin),
        "min_height": min(heights),
        "end_height": heights[-1],
        "end_Jp": float(np.mean(snap["Jp"])) if m.is_plastic else None,
        "status": int(m.status.item()),
    }
    if min(jmin) <= 0 or any(not np.isfinite(v).all() for v in snap.values()):
        raise RuntimeError("Invalid particle state")
    if name == "slab":
        result["slab_vz"] = float(snap["body_velocity"][0, 2])
    if name == "tet":
        result["max_terminal_rows"] = max(terminal_rows)
        result["fem_dz"] = float(p[:, 2].mean() - 0.18)
    return result, snap


def local_scene(
    local,
    sweeps=3,
    sorted_transfer=True,
    speed=10.0,
    n=1,
    cap=1024,
    elastic=False,
    *,
    obstacle=None,
    spatial=True,
    fields=1,
    incline=False,
):
    q = np.array(
        [[0.12, 0.12, 0.2], [0.48, 0.12, 0.2], [0.3, 0.48, 0.2], [0.3, 0.3, 0.12]],
        np.float32,
    )
    cfg = MPMSettings(
        nodes=25,
        spacing=0.04,
        boundary=1,
        gravity=(0.0, 0.0, 0.0),
        sweeps=sweeps,
        sorted_transfer=sorted_transfer,
        local_dat=local,
        active_node_capacity=cap,
        field_capacity=fields,
    )
    surface = {}
    if elastic:
        import trimesh

        cubes = [
            trimesh.creation.box(extents=[0.04] * 3).apply_translation(
                [cx, 0.247, 0.234]
            )
            for cx in (0.315, 0.711)
        ]
        box = trimesh.util.concatenate(cubes)
        surface = {
            "mpm_surface_vertices": box.vertices,
            "mpm_surface_triangles": box.faces,
        }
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
    contact = ContactSettings(margin=0.003, friction=0.0)
    if obstacle in (None, "tet"):
        model = Model.mesh(
            q,
            tets=[[0, 2, 1, 3]],
            mass=0.01,
            solid=(1e4, 0.3, 0),
            planes=planes,
            contact=contact,
            mpm=m,
            **surface,
        )
    else:
        slab = kinematic_box([0.36, 0.36, 0.06], [0.30, 0.24, 0.17], "slab")
        slab.mode = "kinematic" if obstacle == "rotating" else obstacle
        model = Model.mesh(
            [], bodies=[slab], planes=planes, contact=contact, mpm=m, **surface
        )
    options = SolverSettings(
        inner=5,
        hybrid_dat_coordinates="auto"
        if spatial == "auto"
        else "unit"
        if spatial
        else None,
        record_dat_stats=spatial is True,
        residual_forwarding=False,
    )
    sim = Simulation(
        model,
        cfg=SimulationCfg(
            dt=cfg.dt, gravity=cfg.gravity, sweeps=sweeps, solver=options
        ),
    )
    return m, sim


def gap(m, sim):
    p = sim.worlds[0].positions()[m.fem_offset : m.fem_offset + 4]
    norm = np.cross(p[1] - p[0], p[2] - p[0])
    norm /= np.linalg.norm(norm)
    sample = m.embedding_state.positions.numpy()
    # x=0.5 separates the two patches for this short vertical impact.
    surface = np.min((sample[sample[:, 0] < 0.5] - p[0]) @ norm)
    interior = np.min((m.x.numpy()[: len(m.x) // 2] - p[0]) @ norm)
    return float(interior), float(surface), float(p[:, 2].mean() - 0.18)


def local_trial(local, n, elastic=False, sorted_transfer=True):
    m, s = local_scene(local, n=n, cap=2048, elastic=elastic, sorted_transfer=sorted_transfer)
    s.enable_graph()
    frames = []
    for _ in range(3):
        s.step()
        clearance, surface, dz = gap(m, s)
        frames.append(
            {
                "gap": clearance,
                "surface": surface,
                "dz": dz,
                "free_vz": float(m.v.numpy()[len(m.x) // 2 :, 2].mean()),
                "rows": s.dat_report()["final_rows"],
            }
        )
    return frames


def inverted(sand, sorted_transfer):
    m, s = block(sand, sorted_transfer, side=8)
    m.F.copy_(
        np.tile(np.diag([1, 0.9, -0.4]).astype(np.float32).reshape(1, 9), (len(m.x), 1))
    )
    if sand:
        m.plastic_volume.fill_(1.25)
    s.enable_graph()
    frames = []
    for _ in range(24):
        s.step()
        j = np.linalg.det(m.F.numpy().reshape(-1, 3, 3))
        frames.append(
            {
                "min_J": float(j.min()),
                "mean_J": float(j.mean()),
                "max_J": float(j.max()),
                "Jp": float(m.plastic_volume.numpy().mean()) if sand else None,
            }
        )
    return frames


def mixed_trial(
    obstacle,
    spatial=True,
    fields=1,
    graph=True,
    steps=3,
    elastic=False,
    incline=False,
    cap=2048,
    speed=10.0,
):

    m, s = local_scene(
        True,
        n=4,
        cap=cap,
        speed=speed,
        obstacle=obstacle,
        spatial=spatial,
        fields=fields,
        incline=incline,
        elastic=elastic,
    )
    if graph:
        s.enable_graph()
    w = s.worlds[0]
    result = {
        "coordinates": s.effective_pcg_options[0].hybrid_dat_coordinates,
        "trials": [],
    }
    q, tools = [], []
    for t in range(steps + 1):
        if t:
            if obstacle == "rotating":
                a = 0.30 * t / steps
                target = [
                    [0.30, 0.24, 0.17 + 0.012 * t / steps],
                    [np.cos(a), 0, np.sin(a), 0],
                ]
                w.set_body_target("slab", *target)
            if obstacle == "kinematic":
                target = [[0.30, 0.24, 0.17 + 0.018 * t], [1, 0, 0, 0]]
                w.set_body_target("slab", *target)
            s.step()
        m.check()
        x = m.x.numpy()
        q.append(x)
        shape = w.positions()[m.fem_offset :]
        tools.append(shape)
        if t:
            if obstacle == "tet":
                _, surface, dz = gap(m, s)
            else:
                # Positive outside, in the rigid slab's current local frame.
                center = shape.mean(0)
                axes = shape[[4, 2, 1]] - shape[:1]
                axes /= np.linalg.norm(axes, axis=1, keepdims=True)

                points = m.embedding_state.positions.numpy()
                d = np.abs((points - center) @ axes.T) - [0.18, 0.18, 0.03]
                surface = float(
                    np.min(
                        np.linalg.norm(np.maximum(d, 0), axis=1)
                        + np.minimum(d.max(axis=1), 0)
                    )
                )
                dz = float(center[2] - 0.17)
            record = s.dat_report() if result["coordinates"] else {}
            result["trials"].append(
                {
                    "dz": dz,
                    "gap": surface - (0 if elastic else 0.005),
                    "free_vz": float(m.v.numpy()[len(x) // 2 :, 2].mean()),
                    "near_vz": float(m.v.numpy()[: len(x) // 2, 2].mean()),
                    "rows": record.get("final_rows"),
                    "solver": record.get("dat_solver"),
                }
            )
    return result, np.array(q), np.array(tools)
