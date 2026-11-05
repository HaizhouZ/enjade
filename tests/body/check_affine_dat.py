"""Actual affine DAT row publication, shared block Jacobi, simplex and endpoint."""

import json
from pathlib import Path

import numpy as np

from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from tests.native import block_fixture
from vertex_lab.aot.dispatch import programs
from vertex_lab.model.rigid_data import RigidBodyStateData
from vertex_lab.contact.data import SearchData


def main():
    bodies, nq, ns, capacity = 4, 3, 2, 64
    state = np.zeros((1, bodies, 12), np.float32)
    state[0, :, 0] = np.arange(bodies) * 0.4
    state[0, :, 2] = 0.05
    state[:, :, 3:] = np.eye(3).ravel()
    frames = np.zeros((1, bodies - 1, 2, 7), np.float32)
    frames[:, :, :, 3] = 1
    frames[:, :, 0, 0], frames[:, :, 1, 0] = 0.2, -0.2
    tree = np.array(
        [[-1, -1, 0]] + [[i - 1, i - 1, i] for i in range(1, bodies)], np.int32
    )
    rng = np.random.default_rng(41)
    trial = state + (rng.normal(size=state.shape) * 0.03).astype(np.float32)
    trial[:, 0] = state[:, 0]
    points = np.tile([[0, -0.02, -0.01], [0, 0.02, -0.01]], (bodies, 1)).astype(
        np.float32
    )
    n = ns + len(points)
    q = np.r_[
        np.array([[1.2, -0.02, 0.041], [1.2, 0.02, 0.041]]),
        np.repeat(state[0, :, :3], 2, axis=0) + points,
    ].astype(np.float32)
    d = np.zeros((1, n, 3), np.float32)
    d[0, :ns, 2] = -0.02
    integers = np.zeros((1, 256 + n + 5), np.int32)
    integers[0, Field.soft_vertex_count] = ns
    integers[0, Field.vertex_body] = 256
    integers[0, 256 : 256 + n] = np.r_[-np.ones(ns), np.repeat(np.arange(bodies), 2)]
    integers[0, Field.candidate_count] = 1
    integers[0, Field.dat_candidates] = 256 + n
    integers[0, 256 + n :] = [1, 0, 1, n - 2, n - 1]
    integers[0, Field.dat_gamma], integers[0, Field.length_scale] = 0, 1
    integers[0, Field.dat_bound_push] = 2
    geometry = np.zeros((1, 1, 10), np.float32)
    geometry[0, 0, 2] = 1
    table = np.zeros((1, 1, 22), np.float32)
    table[0, 0, 2] = 1
    values = dict(
        State=gpu.tensor(state),
        Trial=gpu.tensor(trial),
        Frames=gpu.tensor(frames),
        Tree=gpu.tensor(tree),
        Kinds=gpu.tensor(np.array([-1, 1, 1, 1], np.int32)),
        Path=gpu.zeros((1, bodies, nq, 12)),
        Status=gpu.zeros((1, 3), dtype="int32"),
        I=gpu.tensor(integers),
        F=gpu.tensor(np.array([[0.9, 1, 8e-7]], np.float32)),
        Q=gpu.tensor(q[None]),
        D=gpu.tensor(d),
        Geometry=gpu.tensor(geometry),
        BodyPoints=gpu.tensor(points[:, :, None]),
        Table=gpu.tensor(table),
        Coefficients=gpu.zeros((1, 1, 8)),
        Active=gpu.zeros((1, 1), dtype="int32"),
        ActiveCount=gpu.zeros((1,), dtype="int32"),
        Caps=gpu.ones((1, n)),
        Factors=gpu.ones((1, n)),
        AcceptedSoft=gpu.zeros((1, ns)),
        Local=gpu.zeros((1, nq, capacity)),
        Raw=gpu.zeros((1, nq, capacity)),
        Bound=gpu.zeros((1, capacity)),
        Budget=gpu.zeros((1, capacity)),
        SoftId=gpu.zeros((1, capacity, 2), dtype="int32"),
        Soft=gpu.zeros((1, capacity, 2)),
        Scale=gpu.zeros((1, capacity, 2)),
        Rows=gpu.zeros((1,), dtype="int32"),
        Work=gpu.zeros((1, 4), dtype="int32"),
        Output=gpu.zeros((1, 31)),
        Stats=gpu.zeros((1, 12)),
        ColumnOffset=2,
        Passes=8,
        Anchor=gpu.empty((1, bodies, 12)),
        Curve=gpu.zeros((1, n, 5)),
        Coverage=gpu.zeros((1, n, 5)),
    )
    coefficients = np.zeros((1, 1, 8), np.float32)
    coefficients[0, 0, :4] = q[0, 2] - q[-1, 2]
    values["Coefficients"].copy_(coefficients)
    block = block_fixture(values, nq, 8)
    block.rigid = RigidBodyStateData()
    values["Anchor"].copy_(values["State"])
    block.rigid.anchor = values["Anchor"]
    block.rigid.trial = values["Trial"]
    block.rigid.points = values["BodyPoints"]
    block.rigid.curve = values["Curve"]
    block.candidates.Geometry = values["Geometry"]
    block.integration.integers = values["I"]
    block.integration.positions = values["Q"]
    block.integration.displacement = values["D"]
    block.search_data = SearchData()
    block.search_data.coverage = values["Coverage"]
    block.plane_table = values["Table"]
    block.joint_frames = values["Frames"]
    block.Tree = values["Tree"]
    block.Kinds = values["Kinds"]
    block.Path = values["Path"]
    block.ColumnOffset = values["ColumnOffset"]
    kernels = programs().model.joint_block
    path = kernels.bind_kernel_path(block)
    coverage = kernels.bind_kernel_coverage(block)
    rows_call = kernels.bind_kernel_rows(block)
    publish = kernels.bind_kernel_publish(block)
    graph = gpu.Graph()
    with graph.capture():
        path()
        coverage()
        rows_call()
        block.solve()
        publish()
    graph.replay()
    assert not values["Status"].numpy()[0, 2], values["Work"].numpy()
    rows = int(values["Rows"].numpy()[0])
    assert rows > 0
    x = values["JointPrevious"].numpy()[0]
    factors = values["AcceptedSoft"].numpy()[0]
    raw = values["Raw"].numpy()[0, :, :rows].T
    bound = values["Bound"].numpy()[0, :rows]
    soft = values["Soft"].numpy()[0, :rows]
    ids = values["SoftId"].numpy()[0, :rows]
    violation = raw.astype(float) @ x - bound + (soft * factors[ids]).sum(1)
    assert np.max(violation) < 8.1e-7, violation
    endpoint = values["Anchor"].numpy()[0]
    expected = state[0].astype(float) + np.einsum(
        "bka,k->ba", values["Path"].numpy()[0], x
    )
    np.testing.assert_allclose(endpoint, expected, atol=1e-7, rtol=1e-7)
    A = endpoint[:, 3:].reshape(bodies, 3, 3).transpose(0, 2, 1)
    joint_errors = [
        np.linalg.norm(
            endpoint[b - 1, :3]
            + A[b - 1] @ frames[0, b - 1, 0, :3]
            - endpoint[b, :3]
            - A[b] @ frames[0, b - 1, 1, :3]
        )
        for b in range(1, bodies)
    ]
    assert max(joint_errors) < 2e-7
    published = np.repeat(endpoint[:, :3], 2, axis=0) + np.einsum(
        "bij,bj->bi", np.repeat(A, 2, axis=0), points
    )
    candidate = np.r_[q[:ns] + factors[:, None] * d[0, :ns], published]
    exact_candidate = np.r_[
        q[:ns].astype(float) + factors[:, None].astype(float) * d[0, :ns],
        np.repeat(expected[:, :3], 2, axis=0)
        + np.einsum(
            "bij,bj->bi",
            np.repeat(
                expected[:, 3:].reshape(bodies, 3, 3).transpose(0, 2, 1), 2, axis=0
            ),
            points,
        ),
    ]
    soft_endpoint = candidate[:ns]
    contact_gap = min(
        soft_endpoint[a, 2] - published[b, 2]
        for a in range(ns)
        for b in (len(points) - 2, len(points) - 1)
    )
    assert contact_gap >= -8e-7, contact_gap
    assert published[:, 2].min() >= -8e-7
    paths = values["Path"].numpy()[0].astype(float)
    point_paths = np.repeat(paths[:, :, :3], 2, axis=0) + np.einsum(
        "bkij,bj->bki",
        np.repeat(
            paths[:, :, 3:].reshape(bodies, nq, 3, 3).transpose(0, 1, 3, 2), 2, axis=0
        ),
        points,
    )
    coverage = values["Coverage"].numpy()[0, ns:]
    np.testing.assert_array_equal(values["Curve"].numpy()[0, :, 3], 0.0)
    low = np.minimum(d[0, ns:], 0) - coverage[:, 3, None] / 8
    high = np.maximum(d[0, ns:], 0) + coverage[:, 3, None] / 8
    for corner in range(1 << nq):
        progress = np.array([(corner >> j) & 1 for j in range(nq)])
        motion = np.einsum("bki,k->bi", point_paths, progress)
        assert np.all(motion >= low) and np.all(motion <= high)
    report = dict(
        rows=rows,
        rounds=int(values["Work"].numpy()[0, 0]),
        fractions=x.tolist(),
        soft_fractions=factors.tolist(),
        maximum_row_violation_m=float(max(violation)),
        maximum_joint_error_m=float(max(joint_errors)),
        minimum_published_contact_gap_m=float(contact_gap),
        minimum_published_plane_gap_m=float(published[:, 2].min()),
        coverage_box_corners=1 << nq,
        graph_replay=True,
        independent_endpoint_check=True,
        maximum_endpoint_roundoff_m=float(np.max(np.abs(candidate - exact_candidate))),
    )
    Path("build/abd-complete/dat-live.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(report)

    # A collisionless fixed URDF root is represented by parent=-1. Compare its
    # frozen contact problem against the same tree with an explicit static root.
    block.rigid.anchor.copy_(values["State"])
    block.rigid.trial.copy_(values["Trial"])
    path()
    rows_call()
    expected_count = int(block.Rows.numpy()[0])
    assert expected_count > 0
    expected_path = block.Path.numpy()[:, 1:]
    expected_rows = np.concatenate(
        (block.Raw.numpy()[0, :, :expected_count].T,
         block.Bound.numpy()[0, :expected_count, None],
         block.Soft.numpy()[0, :expected_count]), axis=1
    )
    block.solve()
    expected_x = block.JointPrevious.numpy()
    expected_soft = block.FinalSoft.numpy()
    assert np.any((expected_x > 0) & (expected_x < 1)), expected_x
    publish()
    expected_anchor = block.rigid.anchor.numpy()[:, 1:]

    block.rigid.anchor = gpu.tensor(state[:, 1:])
    block.rigid.trial = gpu.tensor(trial[:, 1:])
    block.Tree = gpu.tensor(np.array([[-1, 0, 0], [0, 1, 1], [1, 2, 2]], np.int32))
    block.Kinds = gpu.tensor(np.array([1, 1, 1], np.int32))
    block.Path = gpu.zeros((1, 3, nq, 12))
    block.ColumnOffset = 1
    world_frames = frames.copy()
    world_frames[0, 0, 0, :3] += state[0, 0, :3]
    block.joint_frames = gpu.tensor(world_frames)
    world_integers = integers.copy()
    owners = world_integers[0, 256 : 256 + n]
    owners[owners == 0] = -1
    owners[owners > 0] -= 1
    block.integration.integers = gpu.tensor(world_integers)
    block.candidates.I = block.integration.integers
    kernels.bind_kernel_path(block)()
    kernels.bind_kernel_rows(block)()
    assert int(block.Rows.numpy()[0]) == expected_count
    actual_rows = np.concatenate(
        (block.Raw.numpy()[0, :, :expected_count].T,
         block.Bound.numpy()[0, :expected_count, None],
         block.Soft.numpy()[0, :expected_count]), axis=1
    )
    # GPU atomic publication may permute rows without changing the LP.
    expected_rows = expected_rows[np.lexsort(expected_rows.T[::-1])]
    actual_rows = actual_rows[np.lexsort(actual_rows.T[::-1])]
    np.testing.assert_allclose(block.Path.numpy(), expected_path, atol=2e-7, rtol=1e-5)
    np.testing.assert_allclose(actual_rows, expected_rows, atol=2e-7, rtol=1e-5)
    block.solve()
    np.testing.assert_allclose(block.JointPrevious.numpy(), expected_x, atol=2e-6, rtol=1e-5)
    np.testing.assert_allclose(block.FinalSoft.numpy(), expected_soft, atol=2e-6, rtol=1e-5)
    kernels.bind_kernel_publish(block)()
    np.testing.assert_allclose(block.rigid.anchor.numpy(), expected_anchor, atol=2e-6, rtol=1e-5)
    print("world-fixed and explicit-root DAT contact rows and publication agree")


if __name__ == "__main__":
    main()
