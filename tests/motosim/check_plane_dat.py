"""Analytic-plane DAT caps against an independent geometric oracle."""

import numpy as np
from cuda.bindings import driver as cuda
from cutlass import cute
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.model.data import TransitionPhase


def check(worlds, bodies, planes, rigid_disabled=False, thickness=0.0):
    n, soft_n = 8, 6 if bodies else 8
    rng = np.random.default_rng(713)
    q = rng.uniform(0.01, 0.3, (worlds, n, 3)).astype(np.float32)
    q[:, 0, 2], q[:, 1, 2] = 0, 1e-9
    d = rng.uniform(-1, 1, q.shape).astype(np.float32)
    d[:, :2, 2] = -1
    q[:, 2, 2], d[:, 2, 2] = 0, 1
    q[:, :3, 2] += thickness
    # A rigid vertex uses its curve direction, not the soft displacement.
    curve = np.zeros((worlds, n, 5), np.float32)
    curve[:, :, :3] = d
    table = np.zeros((worlds, planes, 22), np.float32)
    table[:, 0, 2] = 1
    if planes > 1:
        table[:, 1, :3] = np.array([1, 1, 1]) / np.sqrt(3)
        table[:, 1, 7] = 0.005
    I = np.zeros((worlds, 256), np.int32)
    I[:, Field.collision_thickness] = 3 * n + 1
    I[:, Field.dat_gamma] = 3 * n
    I[:, Field.vertex_body] = 128
    I[:, Field.soft_vertex_count] = soft_n
    I[:, Field.body_count] = bodies
    I[:, Field.rigid_dat_disabled] = rigid_disabled
    I[:, 128:128 + n] = -1
    if bodies:
        I[:, 128 + soft_n:128 + n] = 0
    F = np.zeros((worlds, 4 * n + 1), np.float32)
    F[:, :3 * n] = q.reshape(worlds, -1)
    F[:, 3 * n] = 0.9
    F[:, 3*n+1:] = thickness
    expected = np.ones((worlds, n + bodies), np.float64)
    for w in range(worlds):
        for v in range(n):
            if rigid_disabled and v >= soft_n:
                continue
            owner = v if v < soft_n else n
            for p in range(planes):
                budget = float(table[w, p, :3].astype(float) @ q[w, v] - table[w, p, 7] - np.float32(thickness))
                closing = float(-table[w, p, :3].astype(float) @ d[w, v])
                fraction = 1.0
                if budget < 0:
                    fraction = 0.0
                elif closing > budget:
                    root = budget / closing
                    fraction = max(0, min(1, 0.9 * root, root - 0.001))
                expected[w, owner] = min(expected[w, owner], fraction)
    caps = gpu.ones((worlds, n + bodies))
    next_ = gpu.ones((worlds, n + bodies))
    integers, scalars, displacement = gpu.tensor(I), gpu.tensor(F), gpu.tensor(d)
    curve_data, plane_data = gpu.tensor(curve), gpu.tensor(table)
    body_anchor = gpu.zeros((worlds, bodies, 7))
    body_motion = gpu.zeros((worlds, bodies, 6))
    factors_data = gpu.ones((worlds, n))
    programs().contact.dat_refine.planes(False)(
        cute.runtime.from_dlpack(body_anchor).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(curve_data).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(body_motion).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(displacement).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(factors_data).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(scalars).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(caps).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(next_).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(plane_data).mark_layout_dynamic(leading_dim=2),
        planes, bodies, cuda.CUstream(gpu.current_stream().cuda_stream))
    actual = caps.numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=3e-6)
    np.testing.assert_array_equal(actual, next_.numpy())
    if planes == 1:
        assert actual[:, 2].min() == 1  # Separating motion is not truncated.
    if bodies and rigid_disabled:
        np.testing.assert_array_equal(actual[:, n:], 1)
    # Exercise the production anchor publication as well as cap generation.
    mesh_factors = rng.uniform(0.1, 1, (worlds, n)).astype(np.float32)
    expected_anchor = q.astype(np.float64).copy()
    for w in range(worlds):
        for v in range(soft_n):
            alpha = min(float(mesh_factors[w, v]), float(expected[w, v]))
            expected_anchor[w, v] += alpha * d[w, v]
    positions = gpu.tensor(q)
    anchor = gpu.tensor(q.copy())
    trial_factors = gpu.tensor(mesh_factors)
    status = gpu.zeros((worlds, 3), dtype=gpu.int32)
    aligned = gpu.zeros((n, worlds, 4))
    trial = gpu.tensor(q)
    target = gpu.tensor(q)
    velocity = gpu.zeros((worlds, n, 3))
    diagnostic = gpu.zeros((worlds, 3), dtype=gpu.int32)
    programs().solver.dual_state_local_pcg.dual_state(TransitionPhase.ANCHOR_ACCEPT.value, 128)(
        cute.runtime.from_dlpack(diagnostic).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(aligned).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(anchor).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(displacement).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(trial_factors).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(positions).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(scalars).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=1),
        cute.runtime.from_dlpack(target).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(trial).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(velocity).mark_layout_dynamic(leading_dim=2),
        cute.runtime.from_dlpack(plane_data).mark_layout_dynamic(leading_dim=2),
        cuda.CUstream(gpu.current_stream().cuda_stream))
    np.testing.assert_allclose(anchor.numpy(), expected_anchor, atol=8e-7, rtol=3e-6)
    np.testing.assert_array_equal(positions.numpy(), anchor.numpy())
    np.testing.assert_array_equal(status.numpy(), 0)
    print(dict(worlds=worlds, bodies=bodies, planes=planes,
               rigid_disabled=rigid_disabled, max_error=float(abs(actual - expected).max())))


if __name__ == "__main__":
    for config in ((1, 0, 1, False), (1, 0, 2, False), (8, 0, 2, False),
                   (8, 1, 2, False), (8, 1, 2, True)):
        check(*config)
        check(*config, thickness=.001)
