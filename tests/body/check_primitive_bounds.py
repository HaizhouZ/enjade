"""Swept support bounds and retained coverage under stationary-proxy rotation."""


# ruff: noqa: E402, E741
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/body"]

sys.path.insert(0, ".")
import numpy as np
from check_rigid import box

from vertex_lab.common import runtime as rt
from vertex_lab.model.body_model import rotation
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import World
from vertex_lab.solver.data import IntegrationData
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.contact.data import SearchData
from vertex_lab.contact.runtime_dat import SearchCoverageAlgo
from vertex_lab.model.primitive import (
    ConvexPolyhedron,
    Primitive,
)


def hull():
    return ConvexPolyhedron(
        [
            [x, y, z]
            for x in (-0.02, 0.02)
            for y in (-0.02, 0.02)
            for z in (-0.02, 0.02)
        ],
        [
            [0, 1, 3, 2],
            [4, 6, 7, 5],
            [0, 4, 5, 1],
            [2, 3, 7, 6],
            [0, 2, 6, 4],
            [1, 5, 7, 3],
        ],
    )


def exp(v):
    angle = np.linalg.norm(v)
    return (
        np.eye(3)
        if angle == 0
        else rotation(np.r_[np.cos(angle / 2), np.sin(angle / 2) * v / angle])
    )


def support(shape, direction):
    return (
        shape.support(direction)
        if isinstance(shape, Primitive)
        else shape.vertices[shape.support(direction)]
    )


def main():
    shapes = [
        Primitive.sphere(0.02).transformed(np.eye(3), [0.07, 0, 0]),
        Primitive.box([0.02, 0.03, 0.06]),
        Primitive.capsule(0.02, 0.06),
        Primitive.cylinder(0.02, 0.06),
        hull(),
    ]
    bodies = [box() for _ in shapes]
    for body, shape in zip(bodies, shapes):
        if isinstance(shape, Primitive):
            body.primitives = [shape]
        else:
            body.convex_parts = [shape]
    model = Model.mesh([], bodies=bodies)
    n = len(model.rest)
    world = World(model)
    integers, floats = world.integers.numpy(), world.scalars.numpy()
    proxies, _ = model.geometry_routes()
    proxies = proxies.numpy()
    device = dict(device="cuda")
    W, B = 2, len(bodies)
    I, F = rt.tensor(np.tile(integers, (W, 1))), rt.tensor(np.tile(floats, (W, 1)))
    q = rt.zeros((W, n, 3), **device)
    d, anchor = rt.zeros_like(q), rt.zeros_like(q)
    delta = rt.zeros((W, n, 10), **device)
    motion = rt.zeros((W, n), **device)
    cached = rt.zeros_like(motion)
    settings = rt.zeros((W, 14), **device)
    saved = rt.zeros_like(settings)
    dirty = rt.zeros((W, n), dtype=rt.int32, **device)
    control = rt.zeros((W, 6), dtype=rt.int32, **device)
    control[:, 2] = 1
    partial = rt.zeros((W, (n + 255) // 256, 2), dtype=rt.int32, **device)
    curve = rt.zeros((W, n, 5), **device)
    pose = rt.zeros((W, B, 7), **device)
    body_motion = rt.zeros((W, B, 6), **device)
    data = SearchData()
    data.saved_settings, data.control, data.guard_partial = saved, control, partial
    data.vertex_dirty, data.search_motion, data.cache_motion = dirty, motion, cached
    data.anchor, data.search_delta, data.slack = anchor, delta, 1e-5
    data.coverage = rt.zeros((W, n, 5))
    integration = IntegrationData()
    integration.integers, integration.scalars, integration.positions = I, F, q
    integration.displacement, integration.settings = d, settings
    body_state = RigidBodyStateData()
    body_state.anchor, body_state.motion, body_state.curve = pose, body_motion, curve
    guard = SearchCoverageAlgo(data, integration=integration, body=body_state)
    rng = np.random.default_rng(1342)
    cases, minimum_reserve = 0, np.inf
    for trial in range(16):
        p = rng.normal(size=(W, B, 7)).astype(np.float32)
        p[:, :, 3:] /= np.linalg.norm(p[:, :, 3:], axis=2, keepdims=True)
        m = rng.normal(size=(W, B, 6)).astype(np.float32)
        m[:, :, :3] *= 0.04
        m[:, :, 3:] *= 0 if trial == 0 else 0.8
        if trial == 0:
            m[:] = 0
        pose.copy_(rt.tensor(p, **device))
        body_motion.copy_(rt.tensor(m, **device))
        delta[:, :, 4:7] = float("inf")
        delta[:, :, 7:10] = -float("inf")
        guard._bind_search("dat_guard_tiles", 256, True, True, data.slack, guard.force, guard.dynamic_radius)()
        bounds = delta.numpy()[:, proxies, 4:].reshape(W, B, 2, 3)
        assert (dirty.numpy()[:, proxies] == 1).all(), (
            "Rotation must invalidate a stationary proxy"
        )
        for w in range(W):
            for b, shape in enumerate(shapes):
                for t in np.linspace(0, 1, 51):
                    r = exp(t * m[w, b, 3:]) @ rotation(p[w, b, 3:])
                    origin = p[w, b, :3] + t * m[w, b, :3]
                    for axis in range(3):
                        for side in range(2):
                            direction = np.eye(3)[axis] * (2 * side - 1)
                            value = (origin + r @ support(shape, r.T @ direction))[axis]
                            reserve = (value - bounds[w, b, side, axis]) * (
                                1 - 2 * side
                            )
                            minimum_reserve = min(minimum_reserve, reserve)
                            assert reserve >= -2e-7, (
                                trial,
                                w,
                                b,
                                t,
                                side,
                                axis,
                                reserve,
                            )
                            if trial == 0:
                                assert reserve < 4e-5, "Static bounds must be tight"
                cases += 1
        # The exact same covered proposal must reuse the original cache.
        guard._bind_search("dat_guard_tiles", 256, True, True, data.slack, guard.force, guard.dynamic_radius)()
        assert (dirty.numpy()[:, proxies] == 0).all()
    # Change only orientation: Q, D and Curve stay zero throughout this test.
    body_motion.zero_()
    pose.zero_()
    pose[:, :, 3] = 1
    guard._bind_search("dat_guard_tiles", 256, True, True, data.slack, guard.force, guard.dynamic_radius)()
    pose[:, :, 3] = np.sqrt(0.5)
    pose[:, :, 5] = np.sqrt(0.5)
    guard._bind_search("dat_guard_tiles", 256, True, True, data.slack, guard.force, guard.dynamic_radius)()
    assert (dirty.numpy()[:, proxies[1]] == 1).all(), (
        "Stationary-origin box rotation was missed"
    )
    result = dict(
        status="pass",
        paths=cases,
        samples_per_path=51,
        worlds=W,
        minimum_reserve_m=float(minimum_reserve),
        stationary_proxy_rotation=True,
        unchanged_proposal_reused=True,
    )
    path = Path("results/franka-coacd/tight-bounds/bounds.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
