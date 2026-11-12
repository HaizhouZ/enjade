"""Analytic-plane DAT caps against an independent geometric oracle."""

import numpy as np
import tilelang.language as T

from vertex_lab.aot.backend import jit
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.data import ContactCandidatesData, DATIterationData
from vertex_lab.contact.dat_refine import DATCandidateDetectionAlgo
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.solver.data import IntegrationData
from vertex_lab.solver.dual_state_local_pcg import DualStateSolve, TransitionPhase


def context(I, F, D, curve, table, caps, next_):
    obj = DATCandidateDetectionAlgo.__new__(DATCandidateDetectionAlgo)
    obj._n = D.shape[1]
    obj._extent = caps.shape[1]
    obj.plane_count = table.shape[1]
    obj.integration = IntegrationData(scalars=F, displacement=D)
    obj.candidates = ContactCandidatesData(I, None, None, None, None)
    obj.iteration = DATIterationData()
    obj.iteration.Caps = caps
    obj.iteration.Next = next_
    obj.body = RigidBodyStateData.__new__(RigidBodyStateData)
    obj.body.curve = curve
    obj.plane_data = PlaneStateData(table=table)
    return obj


def program(worlds, n, bodies, planes):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, 256), "int32"),
        F: T.Tensor((worlds, 4 * n + 1), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Curve: T.Tensor((worlds, n, 5), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        Caps: T.Tensor((worlds, n + bodies), "float32"),
        Next: T.Tensor((worlds, n + bodies), "float32"),
    ):
        obj = context(I, F, D, Curve, Table, Caps, Next)
        with T.Kernel(T.ceildiv(n, 32), worlds, threads=32) as (block, w):
            v = block * 32 + T.get_thread_binding()
            if v < n:
                obj.plane_accept_point(w, v, False)

    return main



def transition_context(I, F, D, table, positions, anchor, factors, status):
    obj = DualStateSolve.__new__(DualStateSolve)
    obj.integration = IntegrationData(
        integers=I, scalars=F, displacement=D, positions=positions,
        anchor=anchor, factors=factors, status=status,
    )
    obj.plane_count = table.shape[1]
    obj.plane_table = table
    return obj


def transition_program(worlds, n, planes):
    @T.prim_func
    def main(
        I: T.Tensor((worlds, 256), "int32"),
        F: T.Tensor((worlds, 4 * n + 1), "float32"),
        D: T.Tensor((worlds, n, 3), "float32"),
        Table: T.Tensor((worlds, planes, 22), "float32"),
        Q: T.Tensor((worlds, n, 3), "float32"),
        Anchor: T.Tensor((worlds, n, 3), "float32"),
        Factors: T.Tensor((worlds, n), "float32"),
        Status: T.Tensor((worlds, 3), "int32"),
    ):
        obj = transition_context(I, F, D, Table, Q, Anchor, Factors, Status)
        with T.Kernel(T.ceildiv(n, 32), worlds, threads=32) as (block, w):
            v = block * 32 + T.get_thread_binding()
            if v < n:
                obj.update_point(TransitionPhase.ANCHOR_ACCEPT.value, v, w)
    return main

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
    jit(program)(worlds, n, bodies, planes)(
        gpu.tensor(I), gpu.tensor(F), gpu.tensor(d), gpu.tensor(curve),
        gpu.tensor(table), caps, next_,
    )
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
    jit(transition_program)(worlds, n, planes)(
        gpu.tensor(I), gpu.tensor(F), gpu.tensor(d), gpu.tensor(table),
        positions, anchor, trial_factors, status,
    )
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
