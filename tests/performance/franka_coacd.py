"""Offline CoACD preparation and isolated reuse of the original Franka benchmarks."""

# ruff: noqa: E402
import argparse
import hashlib
import json
import runpy
import sys
import time
import traceback
from pathlib import Path

sys.path[:0] = ["src", "examples"]
import franka_cloth as fixture
import numpy as np

from vertex_lab.model.primitive import ConvexPolyhedron


def identity(body):
    return hashlib.sha256(body.points.tobytes() + body.triangles.tobytes()).hexdigest()


def polyhedron(vertices):
    """Recover planar hull faces, without changing CoACD's output vertex geometry."""
    from scipy.spatial import ConvexHull

    vertices = np.asarray(vertices, dtype=float)
    hull = ConvexHull(vertices)
    groups = []
    for triangle, equation in zip(hull.simplices, hull.equations):
        for normal, ids in groups:
            if np.max(np.abs(normal - equation)) < 1e-7:
                ids.update(map(int, triangle))
                break
        else:
            groups.append((equation, set(map(int, triangle))))
    faces = []
    for equation, ids in groups:
        ids = np.array(sorted(ids))
        normal = equation[:3]
        axis = np.eye(3)[np.argmin(abs(normal))]
        u = np.cross(axis, normal)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        xy = np.column_stack([vertices[ids] @ u, vertices[ids] @ v])
        faces.append(ids[ConvexHull(xy).vertices])
    used = np.unique(np.concatenate(faces))
    remap = np.full(len(vertices), -1)
    remap[used] = np.arange(len(used))
    return ConvexPolyhedron(vertices[used], [remap[f] for f in faces])


def prepare(output, threshold):
    import importlib.metadata

    import coacd
    import trimesh

    coacd.set_log_level("warn")
    model, _ = fixture.build(45)
    parameters = dict(threshold=threshold, real_metric=True, seed=0)
    report = dict(
        version=importlib.metadata.version("coacd"), parameters=parameters, bodies=[]
    )
    begin = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    for body in model.bodies:
        start = time.perf_counter()
        source = trimesh.Trimesh(body.points, body.triangles, process=False)
        components = source.split(only_watertight=False)
        parts = []
        for component in components:
            result = coacd.run_coacd(
                coacd.Mesh(component.vertices, component.faces), **parameters
            )
            parts.extend(polyhedron(v) for v, _ in result)
        entry = dict(
            name=body.name,
            source_sha256=identity(body),
            source_triangles=len(body.triangles),
            components=len(components),
            hulls=len(parts),
            vertices=sum(len(p.vertices) for p in parts),
            faces=sum(len(p.faces) for p in parts),
            seconds=time.perf_counter() - start,
            parts=[p.to_dict() for p in parts],
        )
        report["bodies"].append(entry)
        output.write_text(json.dumps(report, indent=2) + "\n")
        print({k: v for k, v in entry.items() if k != "parts"}, flush=True)
    report["seconds"] = time.perf_counter() - begin
    report["complete"] = True
    output.write_text(json.dumps(report, indent=2) + "\n")


def install(path):
    """Only the benchmark fixture loader changes; library/default scene stay intact."""
    artifact = json.loads(path.read_text())
    assert artifact["complete"]
    entries = {b["name"]: b for b in artifact["bodies"]}
    original = fixture.load_urdf

    def load(*args, **kwargs):
        robot = original(*args, **kwargs)
        assert set(entries) == {b.name for b in robot.bodies}
        for body in robot.bodies:
            entry = entries[body.name]
            assert identity(body) == entry["source_sha256"], body.name
            body.convex_parts = tuple(ConvexPolyhedron(**p) for p in entry["parts"])
            body.collision_faces = np.empty(0, np.int32)
            body.validate()
        return robot

    fixture.load_urdf = load


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("mode", choices=["prepare", "grasp", "profile"])
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.0005)
    args, rest = parser.parse_known_args()
    if args.mode == "prepare":
        assert not rest, rest
        prepare(args.geometry, args.threshold)
        return
    install(args.geometry)
    script = (
        "tests/robot/check_franka_grasp.py"
        if args.mode == "grasp"
        else "tests/performance/profile_franka.py"
    )
    sys.argv = [script, *rest]
    output = Path(rest[rest.index("--output") + 1])
    experiment = dict(
        collision="coacd",
        variant="coacd",
        geometry=str(args.geometry),
        geometry_sha256=hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
    )
    try:
        runpy.run_path(script, run_name="__main__")
    except Exception as error:
        frames = [
            f.f_locals.get("frame") for f, _ in traceback.walk_tb(error.__traceback__)
        ]
        failure = experiment | dict(
            passed=False,
            error=str(error),
            frame=next((f for f in frames if isinstance(f, int)), None),
            traceback=traceback.format_exc(),
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".failure.json").write_text(
            json.dumps(failure, indent=2) + "\n"
        )
        raise
    finally:
        if output.exists():
            report = json.loads(output.read_text())
            report.update(experiment)
            output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
