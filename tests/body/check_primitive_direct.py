"""Independent float64 constrained-distance oracle for production direct geometry."""

# ruff: noqa: E402, E741, E731
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

sys.path[:0] = ["src", "tests/body"]
from check_primitive_geometry import distance_program, evaluate

from vertex_lab.model.body_model import rotation
from vertex_lab.model.primitive import Primitive

outpath = Path(sys.argv[1])
outpath.parent.mkdir(parents=True, exist_ok=True)
kernel = distance_program()
rng = np.random.default_rng(381)
cases = []


def axis(shape, pose):
    rot = rotation(np.asarray(pose[3:]))
    center = np.asarray(pose[:3]) + rot @ shape.translation
    local = shape.rotation
    direction = rot @ local[:, 2]
    half = shape.size[1] if shape.kind == "capsule" else 0
    return center - half * direction, center + half * direction


def minimum_segment_triangle(p0, p1, points):
    # Convex quadratic minimization over independent segment and barycentric domains.
    a, b, c = points
    mat = np.column_stack((p1 - p0, a - b, a - c))
    delta = p0 - a

    def f(x):
        r = delta + mat @ x
        return r @ r

    def jac(x):
        return 2 * mat.T @ (delta + mat @ x)

    res = minimize(
        f,
        [0.5, 0.25, 0.25],
        jac=jac,
        bounds=[(0, 1)] * 3,
        constraints=[
            {
                "type": "ineq",
                "fun": lambda x: 1 - x[1] - x[2],
                "jac": lambda x: np.array([0, -1, -1]),
            }
        ],
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 300},
    )
    assert res.success, (res.message, points)
    return np.sqrt(max(res.fun, 0))


def expected(shapes, poses, right, points):
    s = shapes[0]
    if s.kind == "cylinder":
        R = rotation(np.asarray(poses[0][3:])) @ s.rotation
        center = (
            np.asarray(poses[0][:3])
            + rotation(np.asarray(poses[0][3:])) @ s.translation
        )
        p = R.T @ (np.asarray(points[0]) - center)
        d = np.array([np.linalg.norm(p[:2]) - s.size[0], abs(p[2]) - s.size[1]])
        return np.linalg.norm(np.maximum(d, 0)) + min(max(d), 0)
    p0, p1 = axis(s, poses[0])
    if right == -2:
        p = points[0]
        v = p1 - p0
        t = np.clip((p - p0) @ v / (v @ v), 0, 1) if v @ v else 0
        return np.linalg.norm(p0 + t * v - p) - s.size[0]
    if right == -1:
        return minimum_segment_triangle(p0, p1, np.asarray(points)) - s.size[0]
    q0, q1 = axis(shapes[1], poses[1])
    mat = np.column_stack((p1 - p0, q0 - q1))
    delta = p0 - q0
    fun = lambda x: np.sum((delta + mat @ x) ** 2)
    jac = lambda x: 2 * mat.T @ (delta + mat @ x)
    res = minimize(
        fun,
        [0.5, 0.5],
        jac=jac,
        bounds=[(0, 1)] * 2,
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 300},
    )
    assert res.success
    return np.sqrt(max(res.fun, 0)) - s.size[0] - shapes[1].size[0]


def test(name, shapes, poses, right, points, scale=1, known=None):
    ref = expected(shapes, poses, right, points) if known is None else known
    import copy

    ss = [copy.deepcopy(shape) for shape in shapes]
    for s in ss:
        s.rescale(scale)
    pose = np.asarray(poses, dtype=np.float64).copy()
    pose[:, :3] *= scale
    pp = np.asarray(points) * scale
    out, status, normal = evaluate(
        kernel, ss, pose, right=right, q=pp, tolerance=1e-7 * scale
    )
    err = abs(float(out[0]) / scale - max(ref, 0))
    ok = err <= 2e-6 and np.all(np.isfinite(out)) and np.all(np.isfinite(normal))
    if abs(ref - 1e-7) > 2e-7:
        ok = ok and status[0] == (1 if ref > 1e-7 else 2)
    normalerr = (
        abs(np.linalg.norm(normal) - 1) if status[0] == 1 else np.linalg.norm(normal)
    )
    ok = ok and normalerr < 2e-5
    if status[0] == 1:
        ok = (
            ok
            and np.linalg.norm((out[1:4] - out[4:7]) / scale - out[0] / scale * normal)
            < 3e-6
        )
    cases.append(
        dict(
            name=name,
            scale=scale,
            reference_gap=ref,
            distance_error=err,
            normal_error=float(normalerr),
            status=int(status[0]),
            passed=bool(ok),
        )
    )


for i in range(160):
    kinds = ["sphere", "capsule", "cylinder"]
    kind = kinds[i % 3]
    shape = (
        Primitive.sphere(0.02)
        if kind == "sphere"
        else Primitive.capsule(0.02, 0.04)
        if kind == "capsule"
        else Primitive.cylinder(0.02, 0.04)
    )
    rot = Rotation.random(random_state=rng).as_quat()
    quat = np.r_[rot[3], rot[:3]]
    pose = np.r_[rng.uniform(-0.1, 0.1, 3), quat]
    points = rng.uniform(-0.15, 0.15, (3, 3))
    right = -2 if kind == "cylinder" or i % 2 else -1
    test(
        f"{kind}-" + ("point" if right == -2 else "triangle"),
        [shape],
        [pose],
        right,
        points,
        1 if i % 4 else 1000,
    )
for i in range(80):
    ss = [
        Primitive.sphere(0.02) if (i + j) % 3 == 0 else Primitive.capsule(0.02, 0.04)
        for j in range(2)
    ]
    poses = []
    for j in range(2):
        q = Rotation.random(random_state=rng).as_quat()
        poses.append(np.r_[rng.uniform(-0.1, 0.1, 3), q[3], q[:3]])
    test("round-pair", ss, poses, 1, np.zeros((3, 3)), 1 if i % 4 else 1000)
# Face interior, segment/face crossing, edge interior and sub-millimetre gaps.
tri = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], float)
for scale in [1, 1000]:
    for gap in [-1e-5, 0, 5e-8, 5e-7, 1e-6, 0.0005, 0.001, 0.03]:
        for kind in ["sphere", "capsule", "cylinder"]:
            s = (
                Primitive.sphere(0.02)
                if kind == "sphere"
                else Primitive.capsule(0.02, 0.01)
                if kind == "capsule"
                else Primitive.cylinder(0.02, 0.01)
            )
            pose = [0, 0, 0.02 + gap + (0.01 if kind == "capsule" else 0), 1, 0, 0, 0]
            if kind == "cylinder":
                pose = [0.02 + gap, 0, 0, 1, 0, 0, 0]
            test(
                kind + "-near",
                [s],
                [pose],
                -2 if kind == "cylinder" else -1,
                np.zeros((3, 3)) if kind == "cylinder" else tri,
                scale,
                known=gap,
            )
    test(
        "capsule-face-crossing",
        [Primitive.capsule(0.02, 0.1)],
        [[0, 0, 0, 1, 0, 0, 0]],
        -1,
        tri,
        scale,
        known=-0.02,
    )
    test(
        "capsule-parallel-pair",
        [Primitive.capsule(0.02, 0.1)] * 2,
        [[0, 0, 0, 1, 0, 0, 0], [0.0405, 0, 0, 1, 0, 0, 0]],
        1,
        np.zeros((3, 3)),
        scale,
        known=0.0005,
    )
# Local transforms, near-parallel axes and degenerate capsule length.
for i in range(48):
    local = Rotation.random(random_state=rng).as_matrix()
    shape = Primitive.capsule(
        0.02, 0.04, rotation=local, translation=rng.uniform(-0.02, 0.02, 3)
    )
    qr = Rotation.random(random_state=rng).as_quat()
    pose = np.r_[rng.uniform(-0.1, 0.1, 3), qr[3], qr[:3]]
    test(
        "capsule-local-transform",
        [shape],
        [pose],
        -1,
        rng.uniform(-0.15, 0.15, (3, 3)),
        1 if i % 2 else 1000,
    )
for angle in [0, 1e-8, 1e-6, 1e-4, 1e-2]:
    for scale in [1, 1000]:
        test(
            "near-parallel",
            [Primitive.capsule(0.02, 0.04), Primitive.capsule(0.02, 0.04)],
            [
                [0, 0, 0, 1, 0, 0, 0],
                [0.0405, 0, 0.01, np.cos(angle / 2), 0, np.sin(angle / 2), 0],
            ],
            1,
            np.zeros((3, 3)),
            scale,
        )
        test(
            "zero-length-capsule",
            [Primitive.capsule(0.02, 0)],
            [[0, 0, 0.0205, 1, 0, 0, 0]],
            -1,
            tri,
            scale,
            known=0.0005,
        )
for angle in [0.23, 0.71, 1.3]:
    for gap in [5e-7, 0.0005]:
        qr = Rotation.from_rotvec([angle, 0.17, -0.12])
        q = qr.as_quat()
        R = qr.as_matrix()
        center = np.array([0.013, -0.02, 0.035])
        point = center + R @ np.array([0.02 + gap, 0, 0])
        test(
            "cylinder-rotated-near",
            [Primitive.cylinder(0.02, 0.04)],
            [np.r_[center, q[3], q[:3]]],
            -2,
            [point] * 3,
            1,
            known=gap,
        )

# Explicit unsupported combinations cannot fall back to sampling or GJK.
unsupported = []
for ss, right in [
    ([Primitive.cylinder(0.02, 0.01)], -1),
    ([Primitive.box([0.02] * 3)], -2),
    ([Primitive.cylinder(0.02, 0.01)] * 2, 1),
]:
    poses = [[0, 0, 0.1 * j, 1, 0, 0, 0] for j in range(len(ss))]
    _, st, _ = evaluate(kernel, ss, poses, right=right, q=tri)
    unsupported.append(bool(st[0] == 3))
report = dict(
    cases=cases,
    passed=all(c["passed"] for c in cases) and all(unsupported),
    unsupported_rejected=unsupported,
    max_distance_error=max(c["distance_error"] for c in cases),
    max_normal_error=max(c["normal_error"] for c in cases),
)
outpath.write_text(json.dumps(report, indent=2) + "\n")
print({k: v for k, v in report.items() if k != "cases"})
print("failures", [c for c in cases if not c["passed"]][:12])
assert report["passed"], outpath
