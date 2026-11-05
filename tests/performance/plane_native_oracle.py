"""Compiler-free plane DAT and endpoint checks against independent geometry."""

import numpy as np

from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field


def check_plane(programs, worlds, bodies, planes):
    n, soft = 8, 6 if bodies else 8
    rng = np.random.default_rng(713)
    q = rng.uniform(0.01, 0.3, (worlds, n, 3)).astype(np.float32)
    q[:, 0, 2], q[:, 1, 2] = 0, 1e-9
    d = rng.uniform(-1, 1, q.shape).astype(np.float32)
    d[:, :2, 2] = -1
    q[:, 2, 2], d[:, 2, 2] = 0, 1
    table = np.zeros((worlds, planes, 22), np.float32)
    if planes:
        table[:, 0, 2] = 1
    if planes > 1:
        table[:, 1, :3] = np.array([1, 1, 1]) / np.sqrt(3)
        table[:, 1, 7] = 0.005
    I = np.zeros((worlds, 256), np.int32)
    I[:, Field.dat_gamma] = 3*n
    I[:, Field.vertex_body] = 128
    I[:, Field.soft_vertex_count] = soft
    I[:, Field.body_count] = bodies
    I[:, 128:128+n] = -1
    if bodies:
        I[:, 128+soft:128+n] = 0
    F = np.zeros((worlds, 3*n+1), np.float32)
    F[:, :3*n] = q.reshape(worlds, -1)
    F[:, 3*n] = 0.9
    expected = np.ones((worlds, n+bodies))
    for w in range(worlds):
        for v in range(n):
            owner = v if v < soft else n
            for p in range(planes):
                budget = float(table[w, p, :3].astype(float) @ q[w, v] - table[w, p, 7])
                closing = float(-table[w, p, :3].astype(float) @ d[w, v])
                fraction = 1.0
                if budget < 0:
                    fraction = 0.0
                elif closing > budget:
                    root = budget / closing
                    fraction = max(0, min(1, 0.9*root, root-0.001))
                expected[w, owner] = min(expected[w, owner], fraction)
    def gpu(value):
        return rt.tensor(np.asarray(value))
    ii, ff, displacement, plane = gpu(I), gpu(F), gpu(d), gpu(table)
    next_, caps = rt.ones((worlds, n+bodies)), rt.ones((worlds, n+bodies))
    curve = np.zeros((worlds, n, 5), np.float32)
    curve[:, :, :3] = d
    programs.contact.dat_refine.planes(False)(next_, caps, ii, ff, displacement,
                                             gpu(curve), plane, planes)
    np.testing.assert_allclose(caps.numpy(), expected, atol=8e-7, rtol=3e-6)
    np.testing.assert_array_equal(next_.numpy(), caps.numpy())
    mesh = rng.uniform(0.1, 1, (worlds, n)).astype(np.float32)
    target_anchor = q.astype(float).copy()
    for w in range(worlds):
        for v in range(soft):
            target_anchor[w, v] += min(float(mesh[w, v]), expected[w, v]) * d[w, v]
    positions, anchor = gpu(q), gpu(q.copy())
    trial, target, velocity = gpu(q+d), gpu(q), rt.zeros((worlds,n,3))
    status = rt.zeros((worlds,3), dtype=rt.int32)
    diagnostic = rt.zeros((worlds,3), dtype=rt.int32)
    aligned = rt.zeros((n,worlds,4))
    programs.solver.dual_state_local_pcg.dual_state(3,128)(
        diagnostic, trial, anchor, target, velocity, ii, ff, positions,
        gpu(d), gpu(mesh), aligned, status, plane, planes,
    )
    np.testing.assert_allclose(anchor.numpy(), target_anchor, atol=8e-7, rtol=3e-6)
    np.testing.assert_array_equal(status.numpy(), 0)
    return dict(plane_worlds=worlds, bodies=bodies, planes=planes)
