"""Drive or drop a contact mesh against damage-enabled materials.

Drop mode leaves the tool entirely free. The solver supplies contact reactions, damage
and fracture events. Example fracture energies are illustrative, in J/m².
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import trimesh

from enjade import (
    CosseratMaterial,
    FiberMaterial,
    Model,
    MPMCfg,
    MPMClay,
    MPMSettings,
    MPMSnow,
    PlaneCfg,
    Plasticity,
    SceneCfg,
    Simulation,
    SimulationCfg,
    SolverSettings,
    TriangleMeshCfg,
)
from enjade.model.body_model import BodyModel

MATERIALS = ("tet", "rod", "box", "clay", "snow")


def wedge(size, start, radius, drop, mass=1.0, horizontal=False):
    """Round the tip with an arc tangent to both bevels at fixed tip height."""
    a, b, h = size / 2
    if not 0 <= radius <= a:
        raise ValueError("Edge radius must lie between zero and half the blade width")
    rise = 0.018 - radius
    theta = np.arccos(radius / np.hypot(a, rise)) - np.arctan2(rise, a)
    arc = np.linspace(theta, np.pi - theta, 17)
    profile = [(radius * np.cos(t), -h + radius * (1 - np.sin(t))) for t in arc]
    profile.extend([(a, -h + 0.018), (a, h), (-a, h), (-a, -h + 0.018)])
    v = np.array([[x, y, z] for x, z in profile for y in (-b, b)])
    if horizontal:
        v = np.column_stack((-v[:, 2], v[:, 1], v[:, 0]))
    mesh = trimesh.convex.convex_hull(v)
    if drop:
        start = start + mesh.center_mass
        mesh.apply_translation(-mesh.center_mass)
    return BodyModel(
        mesh.vertices,
        mesh.faces,
        mass,
        mass * mesh.moment_inertia / mesh.volume,
        translation=start,
        mode="dynamic" if drop else "kinematic",
        name="blade",
    )


def mpm_block(name, center, dt, skin):
    """Keep the same material points when changing contact representation."""
    x = (np.indices((24, 12, 8)).reshape(3, -1).T - [11.5, 5.5, 3.5]) * 0.006 + center
    surface = None
    if skin:
        from stflip_suite import shell

        size = np.ptp(x, axis=0) + 0.006
        vertices, faces = shell(size, center - size / 2, 4, closed=True)
        surface = TriangleMeshCfg(vertices=vertices, faces=faces)
    return MPMCfg(
        positions=x,
        rest_volumes=0.006**3,
        settings=MPMSettings(dt=dt, nodes=32, spacing=0.012, sweeps=6, gravity=(0, 0, -9.81)),
        material=MPMClay() if name == "clay" else MPMSnow(),
        surface=surface,
    )


def run(
    name, output, *, stroke="full", radius=0.0, toughness=1.0, speed=None, dt=0.001,
    mpm_skin=False,
):
    sheet = name == "paper"
    strip = name == "strip"
    center = np.array([0.18, 0.18, 0.2 if sheet else 0.14])
    half = {
        "tet": 0.03,
        "box": 0.036,
        "rod": 0.006,
        "clay": 0.024,
        "snow": 0.024,
        "strip": 0.003,
        "paper": 0.08,
    }[name]
    top = center[2] + half
    floor = center[2] - half
    size = np.array([0.018 if strip else 0.008 if sheet else 0.006, 0.17, 0.098])

    def pose(h):
        return center + [0, 0, h - center[2] + size[2] / 2]

    drop = stroke == "drop"
    start = center - [0.015 + size[2] / 2, 0, 0] if sheet else pose(top + 0.035)
    blade = wedge(size, start, radius, drop, 0.2 if strip else 1.0, horizontal=sheet)
    plane = [[0, 0, 1, floor - 0.001]]
    cfg = SimulationCfg(dt=dt, sweeps=6)
    if sheet:
        ny, nz = 12, 20
        grid = np.indices((ny + 1, nz + 1)).reshape(2, -1).T
        x = center + 0.008 * np.column_stack(
            (np.zeros(len(grid)), grid[:, 0] - ny / 2, grid[:, 1] - nz / 2)
        )
        a = np.arange(len(x)).reshape(ny + 1, nz + 1)[:-1, :-1].ravel()
        f = np.vstack(
            (
                np.column_stack((a, a + nz + 1, a + nz + 2)),
                np.column_stack((a, a + nz + 2, a + 1)),
            )
        )
        mat = FiberMaterial(
            young=3e6,
            thickness=0.0003,
            density=800,
            bending_modulus=2.0e-5,
            membrane_damping_time=0.0002,
            bending_damping_time=0.0002,
        )
        mesh = mat.create_model(
            x, f, direction=[0, 0, 1], pinned_vertices=np.flatnonzero(grid[:, 1] == nz)
        ).with_bodies([blade])
    elif name in ("tet", "strip"):
        shape = (25, 9, 2) if strip else (11, 6, 11)
        cell = np.array([0.006] * 3 if strip else [0.015, 0.015, 0.006])
        grid = np.indices(shape).reshape(3, -1).T
        x = center + (grid - (np.array(shape) - 1) / 2) * cell
        tet = []
        for a in np.ndindex(*(np.array(shape) - 1)):
            for p in itertools.permutations(np.eye(3, dtype=int)):
                ids = np.ravel_multi_index(
                    (a + np.vstack(([0, 0, 0], np.cumsum(p, 0)))).T, shape
                )
                if np.linalg.det(p) < 0:
                    ids[[1, 2]] = ids[[2, 1]]
                tet.append(ids)
        mesh = Model.mesh(
            x,
            tets=tet,
            mass=np.bincount(np.ravel(tet)) * (cell.prod() * 650 / 24),
            solid=(4e5 if strip else 4e4, 0.34, 0),
            planes=[[0, 0, 1, 0.025]] if strip else plane,
            pinned=np.flatnonzero((grid[:, 0] == 0) | (grid[:, 0] == shape[0] - 1))
            if strip
            else (),
            bodies=[blade],
            plasticity=Plasticity(yield_stress=30000, hardening=100000)
            if strip
            else Plasticity(yield_stress=1400, hardening=3000),
        )
    elif name == "box":
        dim = np.array([0.15, 0.09, half * 2])
        shell = FiberMaterial(
            young=1.0e6,
            bending_modulus=0.002,
            membrane_damping_time=0.002,
            bending_damping_time=0.002,
        )
        virgin = shell.box(dim, origin=center - dim / 2, divisions=10).rest.numpy()
        pins = np.flatnonzero(
            (virgin[:, 2] < floor + 0.001) & (abs(virgin[:, 0] - 0.18) > 0.045)
        )
        mesh = shell.box(
            dim,
            origin=center - dim / 2,
            divisions=10,
            pinned_vertices=pins,
            plasticity=Plasticity(yield_angle=0.14, fiber_yield=(0.04, 0.04)),
            planes=plane,
        ).with_bodies([blade])
    elif name == "rod":
        strand = CosseratMaterial(radius=half, young=4e5, shear=1.5e5).create_rod(
            np.linspace(center - [0.09, 0, 0], center + [0.09, 0, 0], 26),
            pinned=[0, 25],
        )
        cfg = SimulationCfg(dt=dt, sweeps=6, solver=SolverSettings.mesh_hybrid(inner=5))
        # Hold both ends with 2% axial prestrain.
        strand.x[:, 0] = center[0] + 1.02 * (strand.x[:, 0] - center[0])
        mesh = SceneCfg(rods={"rope": strand}, obstacles=(blade,))
    else:
        mesh = SceneCfg(
            mpm={name: mpm_block(name, center, dt, mpm_skin)},
            planes={"floor": PlaneCfg(offset=plane[0][3])},
            obstacles=(blade,),
        )
    sim = Simulation(mesh, cfg=cfg)
    sim.enable_graph()
    if strip:
        rest = x.copy()

    def capture():
        w = sim.world
        if w.model.mpm:
            return w.model.mpm.x.numpy(), np.zeros((0, 3), int)
        f = w.model.surface_triangles.numpy()
        n = w.model.soft_vertex_count
        return w.positions()[:n], f[(f < n).all(1)]

    data = {
        "size": size,
        "center": center,
        "floor": 0.025 if strip else 0 if sheet else floor - 0.001,
        "vertices": blade.points,
        "faces": blade.triangles,
        "dt": dt,
        "radius": radius,
        "mass": blade.mass,
        "speed": speed or 0.0,
    }
    topol = sim.topology
    cuts = []
    kind = "rod" if sim.world.rod else "mpm" if sim.world.mpm else "fem"
    state = topol.enable_fracture(kind, fracture_energy=toughness)
    data["gc"] = state.gc
    bottom = {
        "drop": None,
        "full": floor + 0.0005,
        "half": center[2],
        "air": top + 0.01,
    }[stroke]
    frames = 160 if drop else 400
    if sheet:
        frames = round((0.065 / speed + 0.12) / dt)
    elif strip:
        frames = round(0.205 / dt)
    for i in range(frames):
        if strip and i * dt < 0.05:
            # Ramp the 3% grip extension before impact to avoid yielding at the clamps.
            target = rest.copy()
            target[:, 0] += (
                0.015
                * (1 - np.cos(np.pi * min((i + 1) * dt / 0.05, 1)))
                * (rest[:, 0] - center[0])
            )
            sim.world.set_targets(target, material="fem")
        if sheet:
            travel = min((i + 1) * speed * dt, 0.065)
            sim.world.set_body_target("blade", start + [travel, 0, 0], [1, 0, 0, 0])
        elif not drop:
            # Only the commanded travel is time based. Hold before retracting.
            t = np.clip(i / 256, 0, 1) if i <= 276 else np.clip((386 - i) / 110, 0, 1)
            h = top + 0.035 + (bottom - top - 0.035) * (1 - np.cos(np.pi * t)) / 2
            w = sim.world
            w.set_body_target("blade", pose(h), [1, 0, 0, 0])
        before = state.work
        sim.step()
        k = sim.world.body_pose.numpy()[0].copy()
        if len(topol.events) > len(cuts):
            cuts.append(i)
        data[f"d{i}"] = state.peak
        if kind == "rod":
            data[f"remaining{i}"] = state.remaining.min()
        data[f"w{i}"] = state.work
        data[f"g{i}"] = state.spent
        if kind == "mpm":
            m = sim.world.mpm
            data[f"links{i}"] = state.link_count
            data[f"retired{i}"] = state.retired_proxies
            data[f"pieces{i}"] = m.fragment_count
        load = state.work - before
        x, f = capture()
        assert np.isfinite(x).all()
        data[f"x{i}"] = x
        if name in ("strip", "tet"):
            data[f"plastic{i}"] = sim.world.reference_snapshot()[
                "equivalent_plastic_strain"
            ].copy()
        data[f"k{i}"] = k
        if drop:
            data[f"velocity{i}"] = sim.world.body_velocity.numpy()[0].copy()
        data[f"l{i}"] = load
        if i == 0 or i in cuts:
            data[f"f{i}"] = f
            if name in ("strip", "tet"):
                data[f"tet{i}"] = sim.world.model.data.tet_indices.numpy().copy()
    data["cuts"] = np.array(cuts, int)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / (name + ".npz"),
        **data,
    )
    print(name, "events", cuts, "peak", state.peak, "work", state.work)
    return data


def compare(output):
    """Verify outcomes on the actual connectivity, independently of event counts."""
    from enjade.common.particle_diagnostics import component_labels

    def piece_sizes(data):
        cells = data[
            ("tet" if "tet0" in data else "f") + str(max(data["cuts"], default=0))
        ]
        labels = component_labels(
            int(cells.max()) + 1, cells.ravel(), np.roll(cells, 1, axis=1).ravel()
        )
        return np.unique(labels[cells[:, 0]], return_counts=True)[1]

    for stroke in ("drop", "full"):
        data = run("tet", output / "thick" / stroke, stroke=stroke)
        sizes = piece_sizes(data)
        print(f"60 mm block   stroke={stroke}   tets per piece={sizes}")
        assert len(sizes) == 2 and sizes[0] == sizes[1]
        plastic = np.stack([v for k, v in data.items() if k.startswith("plastic")])
        assert (np.diff(plastic, axis=0) >= 0).all()
        # Initial yielding and nucleation can coincide within one step.
        # Check history across subsequent front releases as well.
        assert len(data["cuts"]) > 1 and data["cuts"][0] > 0
        assert plastic[data["cuts"][0]].max() > 0
        cells = data["tet0"]
        for i in range(len(plastic)):
            cells = data.get(f"tet{i}", cells)
            y = data[f"x{i}"][cells]
            assert (np.linalg.det(y[:, 1:] - y[:, :1]) > 0).all(), (stroke, i)

    for gc in (180, 200):
        for r in range(10):
            data = run(
                "strip",
                output / f"g{gc}" / f"r{r}",
                stroke="drop",
                radius=r / 1000,
                toughness=gc,
            )
            plastic = np.stack([v for k, v in data.items() if k.startswith("plastic")])
            assert (np.diff(plastic, axis=0) >= 0).all()
            assert plastic[-1].max() > 0
            if len(data["cuts"]):
                assert data["cuts"][0] > 0 and plastic[data["cuts"][0] - 1].max() > 0
            count = len(piece_sizes(data))
            print(
                f"Gc={gc}   R={r} mm   pieces={count}   peak plastic strain={plastic.max():.4f}"
            )
            if r in (1, 9):
                assert count == (2 if r == 1 else 1)
    for speed in (0.25, 3.0):
        data = run("paper", output / f"v{speed}", speed=speed, dt=0.0005, toughness=10)
        assert len(piece_sizes(data)) == (1 if speed == 0.25 else 2)
        if speed == 0.25:
            assert not len(data["cuts"])
            assert (
                max(x[:, 0].max() for k, x in data.items() if k.startswith("x"))
                > data["center"][0] + 0.04
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stroke", choices=("full", "air", "half", "drop"), default="full"
    )
    parser.add_argument("--materials", nargs="+", choices=MATERIALS, default=MATERIALS)
    parser.add_argument(
        "--energy-scale",
        type=float,
        default=1.0,
        help="multiply material fracture energies",
    )
    parser.add_argument("--mpm-skin", action="store_true", help="Use closed clay and snow surfaces")
    edge = parser.add_mutually_exclusive_group()
    edge.add_argument("--radius-mm", type=float, default=0.0)
    edge.add_argument("--blunt", dest="radius_mm", action="store_const", const=3.0)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Check thick blocks, free-fall blade radii and hanging paper speeds",
    )
    args = parser.parse_args()
    if args.compare:
        compare(args.output)
        raise SystemExit
    for material in args.materials:
        toughness = 1.5 if material == "rod" else 1.0
        run(
            material,
            args.output,
            stroke=args.stroke,
            radius=args.radius_mm * 0.001,
            toughness=toughness * args.energy_scale,
            mpm_skin=args.mpm_skin,
        )
