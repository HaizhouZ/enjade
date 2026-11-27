"""Independent LP oracle for the production joint-local basis solver."""

from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from tests.robot.joint_block_reference import Problem, blocks
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from tests.native import block_fixture


def packed(a, b, nq, worlds=1):
    ns = a.shape[1] - nq
    keep = np.maximum(a, 0).sum(1) > b
    a, b = a[keep], b[keep]
    rows = len(b)
    shape = max(1, rows)
    ids = np.zeros((worlds, shape, 2), np.int32)
    coeff = np.zeros((worlds, shape, 2))
    for r in range(rows):
        cols = np.flatnonzero(a[r, nq:])
        assert len(cols) <= 2
        ids[:, r, : len(cols)] = cols
        coeff[:, r, : len(cols)] = a[r, nq + cols]
    close = np.maximum(a, 0).sum(1)
    share = np.divide(
        np.maximum(a[:, :nq], 0).sum(1), close, out=np.zeros(rows), where=close > 0
    )
    local = np.maximum(a[:, :nq], 0) - share[:, None] * np.maximum(-a[:, :nq], 0)
    scale = np.maximum(abs(local).max(1, initial=0), 1e-30)
    local /= scale[:, None]

    def padded(x, tail=(), transpose=False):
        out = np.zeros((worlds, shape, *tail))
        out[:, :rows] = x
        return gpu.tensor(
            (out.transpose(0, 2, 1) if transpose else out).astype(np.float32).copy()
        )

    i = np.zeros((worlds, 256), np.int32)
    i[:, Field.soft_vertex_count] = ns
    i[:, Field.dat_gamma] = 0
    return dict(
        I=gpu.tensor(i),
        F=gpu.tensor(np.ones((worlds, 1), np.float32)),
        D=gpu.zeros((worlds, max(1, ns), 3)),
        Coefficients=gpu.zeros((worlds, 1, 8)),
        Active=gpu.zeros((worlds, 1), dtype="int32"),
        ActiveCount=gpu.zeros((worlds,), dtype="int32"),
        Caps=gpu.ones((worlds, max(1, ns))),
        Factors=gpu.zeros((worlds, max(1, ns))),
        AcceptedSoft=gpu.zeros((worlds, max(1, ns))),
        Local=padded(local, (nq,), transpose=True),
        Raw=padded(a[:, :nq], (nq,), transpose=True),
        Bound=padded(b),
        SoftId=gpu.tensor(ids),
        Soft=gpu.tensor(coeff.astype(np.float32)),
        Scale=padded(np.column_stack((share / scale, close)), (2,)),
        Budget=gpu.zeros((worlds, shape), dtype="float32"),
        Rows=gpu.tensor(np.full(worlds, rows, np.int32)),
        Work=gpu.zeros((worlds, 4), dtype="int32"),
        Output=gpu.zeros((worlds, 31), dtype="float32"),
        Stats=gpu.zeros((worlds, 12), dtype="float32"),
        Status=gpu.zeros((worlds, 3), dtype="int32"),
        Passes=8,
    )


def frozen_propagation(values, nq, passes):
    """Supply the workspace normally initialized by live narrowphase publication."""
    solve = block_fixture(values, nq, passes).solve
    initial = gpu.tensor(values["Scale"].numpy()[:, :, 0] * values["Bound"].numpy())

    def run():
        values["Budget"].copy_(initial)
        values["SoftA"].zero_()
        if values["SoftB"].numel():
            values["SoftB"].copy_(values["Caps"])
        for name in ("JointPrevious", "JointNext", "RunningB", "Work"):
            values[name].zero_()
        values["RunningA"].fill_(1)
        solve()

    return run


def oracle(problem, passes=8):
    nq = problem.robot.shape[1]
    a, b = problem.matrix, problem.bound
    groups = [np.arange(nq)] + [np.array([i]) for i in range(nq, a.shape[1])]
    prepared = blocks(a, groups)
    x = np.zeros(a.shape[1])
    for _ in range(passes):
        slack = np.maximum(0, b - a @ x)
        updated = x.copy()
        for block in prepared:
            ids, rows = block.indices, block.rows
            rhs = block.matrix @ x[ids] + block.share * slack[rows]
            if len(ids) == 1:
                updated[ids] = min(1, np.min(rhs / block.matrix[:, 0], initial=1))
            else:
                r = linprog(
                    -np.ones(len(ids)),
                    A_ub=block.matrix,
                    b_ub=rhs,
                    bounds=list(zip(x[ids], np.ones(len(ids)))),
                    method="highs",
                    options={
                        "primal_feasibility_tolerance": 1e-9,
                        "dual_feasibility_tolerance": 1e-9,
                    },
                )
                assert r.success, r.message
                updated[ids] = r.x
        x = updated
    return x


def check_contact_fixture(
    path=Path(__file__).with_name("fixtures") / "joint_block_franka_rows.npz",
):
    # Frozen production rows include nearly parallel face constraints and exact
    # inactive columns. Keep GPU normalization, not a CPU re-normalization.
    fixture = np.load(path)
    raw, bound = fixture["Raw"], fixture["Bound"]
    nq, ns = raw.shape[1], len(fixture["Caps"])
    a = np.zeros((len(bound), nq + ns))
    a[:, :nq] = raw
    for row in range(len(bound)):
        for side in range(2):
            a[row, nq + fixture["SoftId"][row, side]] += fixture["Soft"][row, side]
    values = packed(a, bound, nq, worlds=4)
    assert values["Local"].shape[2] == len(bound)
    for field in ("Raw", "Local", "Bound", "Scale", "Soft", "SoftId", "Caps"):
        host = np.broadcast_to(fixture[field], (4, *fixture[field].shape))
        if field in ("Raw", "Local"):
            host = host.transpose(0, 2, 1)
        values[field] = gpu.tensor(host.copy())
    frozen_propagation(values, nq, values["Passes"])()
    assert not values["Status"].numpy().any(), values["Work"].numpy()
    x = np.c_[values["Output"].numpy()[:, :nq], values["AcceptedSoft"].numpy()[:, :ns]]
    error = (
        (nq + 3) * np.finfo(np.float32).eps * (np.abs(x) @ np.abs(a.T) + np.abs(bound))
    )
    assert np.all(x @ a.T - bound <= error)
    assert np.all((x >= 0) & (x <= 1))
    np.testing.assert_array_equal(x, np.broadcast_to(x[:1], x.shape))
    local = values["Local"].numpy()[0].T
    for world, active in enumerate(values["Basis"].numpy()):
        matrix = np.array(
            [
                local[row]
                if row < len(bound)
                else np.eye(nq)[(row - len(bound)) % nq]
                * (1 if row < len(bound) + nq else -1)
                for row in active
            ]
        )
        np.testing.assert_allclose(
            matrix @ values["BasisInverse"].numpy()[world],
            np.eye(nq),
            atol=2e-5,
            rtol=0,
        )
    print(
        path.name,
        len(bound),
        "rows, 4 worlds: geometry, box and saved basis inverse pass",
    )


def check_exact_duplicates():
    base = np.array(
        [[1, 0.4, -0.2, -0.5, 0], [0.2, 1, 0.3, 0, -0.2], [-0.1, 0.2, 1, -0.2, 0]]
    )
    bound = np.array([0.2, 0.15, 0.12])
    a = np.concatenate([np.tile(base, (5, 1)), np.tile(base[:1], (3, 1))])
    b = np.r_[np.tile(bound, 5), 0.19, 0.2, 0.2]
    a[-2, 3] = -0.4
    a[-1, 3:] = [0, -0.5]
    values = packed(a * 1e-3, b * 1e-3, 3, worlds=4)
    run = frozen_propagation(values, 3, 8)
    run()
    np.testing.assert_array_equal(values["Rows"].numpy(), np.full(4, len(b)))
    assert not values["Status"].numpy().any(), values["Work"].numpy()
    first = np.c_[
        values["Output"].numpy()[:, :3], values["AcceptedSoft"].numpy()[:, :2]
    ]
    reference = oracle(
        Problem(a[:, :3], a[:, 3:], b, np.ones(5), np.full(len(b), 1e-8))
    )
    np.testing.assert_allclose(
        first, np.broadcast_to(reference, first.shape), atol=2e-5, rtol=0
    )
    run()
    np.testing.assert_array_equal(values["Output"].numpy()[:, :3], first[:, :3])
    print(
        "All 18 input rows preserved; duplicate and differing-budget rows match oracle"
    )


def check_basis_budget_gate():
    # Only an inactive row relaxes after the soft endpoint moves. The unchanged
    # tight row still certifies the exact optimum; a second solve is redundant.
    a = np.array([[1.0, 0.0], [1.0, -1.0]])
    values = packed(a * 1e-3, np.array([0.2, 0.8]) * 1e-3, 1, worlds=4)
    frozen_propagation(values, 1, 8)()
    assert not values["Status"].numpy().any()
    np.testing.assert_allclose(values["Output"].numpy()[:, 0], 0.2, atol=2e-7)
    np.testing.assert_array_equal(values["Work"].numpy()[:, 1], np.ones(4))
    np.testing.assert_array_equal(values["AcceptedSoft"].numpy()[:, 0], np.ones(4))

    # If the active row itself relaxes, re-solving must allow more movement.
    values = packed(a[1:] * 1e-3, np.array([0.2]) * 1e-3, 1, worlds=4)
    caps = np.array([[0], [0.25], [0.5], [1]], dtype=np.float32)
    values["Caps"].copy_(caps)
    run = frozen_propagation(values, 1, 8)
    run()
    assert not values["Status"].numpy().any()
    expected = np.minimum(1, 0.2 + caps[:, 0])
    np.testing.assert_allclose(values["Output"].numpy()[:, 0], expected, atol=2e-7)
    rounds = values["Work"].numpy()[:, 0]
    assert rounds[0] < rounds[1], rounds
    run()
    np.testing.assert_allclose(values["Output"].numpy()[:, 0], expected, atol=2e-7)
    print("Basis gate: inactive relaxation reuses optimum; active relaxation re-solves")


def check_unused_closure():
    # One row caps the joint at 0.1. The other lets joint and cloth together
    # move 0.8; later rounds return the unused part of the joint share.
    matrix = np.array([[1., 0.], [1., 1.]]) * 1e-3
    bounds = np.array([0.1, 0.8]) * 1e-3
    for passes in (1, 2, 8):
        values = packed(matrix, bounds, 1)
        frozen_propagation(values, 1, passes)()
        assert not values["Status"].numpy().any()
        expected = 0.7 - 0.3 * 0.5 ** (passes - 1)
        np.testing.assert_allclose(values["AcceptedSoft"].numpy(), expected, atol=2e-7)

    # The same unused share can occur between two closing cloth endpoints.
    for passes in (1, 2, 8):
        values = packed(np.zeros((1, 3)), np.ones(1), 1)
        fields = values["I"].numpy()
        fields[0, Field.dat_candidates] = 100
        fields[0, 100:105] = [0, 0, 1, 1, 1]
        values["I"].copy_(fields)
        values["ActiveCount"].fill_(1)
        values["Coefficients"].copy_(np.array([[[0.8]*4 + [-1.0]*4]], np.float32))
        values["Caps"].copy_(np.array([[0.1, 1.0]], np.float32))
        frozen_propagation(values, 1, passes)()
        expected = 0.7 - 0.3 * 0.5 ** (passes - 1)
        assert not values["Status"].numpy().any()
        np.testing.assert_allclose(values["AcceptedSoft"].numpy(), [[0.1, expected]], atol=2e-7)


def check_full_motion_gate():
    # The joint only opens this inequality, while the soft endpoint closes it.
    values = packed(np.array([[-1.0, 1.0]]) * 1e-3, np.array([0.2]) * 1e-3, 1, worlds=4)
    run = frozen_propagation(values, 1, 8)
    values["BasisInverse"].fill_(123)
    run()
    assert not values["Status"].numpy().any()
    np.testing.assert_array_equal(values["Output"].numpy()[:, 0], 1)
    np.testing.assert_array_equal(values["BasisInverse"].numpy(), 123)
    np.testing.assert_array_equal(values["Work"].numpy()[:, 1:3], 0)
    print("Full-motion gate skips unused basis construction and writes")


def check_single_block():
    rng = np.random.default_rng(704)
    for nq in (1, 9, 16, 17, 22, 23, 31):
        a = rng.uniform(-1, 1, (64, nq))
        b = rng.uniform(0.05, 0.4, 64)
        reference = linprog(-np.ones(nq), A_ub=a, b_ub=b, bounds=(0, 1), method="highs")
        assert reference.success
        values = packed(a * 1e-3, b * 1e-3, nq, worlds=4)
        for name in ("Caps", "Factors", "AcceptedSoft"):
            values[name] = gpu.zeros((4, 0))
        run = frozen_propagation(values, nq, 8)
        for name in ("Basis", "BasisInverse", "BasisBudget"):
            values[name].fill_(123)
        run()
        assert not values["Status"].numpy().any(), values["Work"].numpy()
        x = values["Output"].numpy()[:, :nq]
        np.testing.assert_allclose(x, np.broadcast_to(reference.x, x.shape), atol=2e-5)
        np.testing.assert_array_equal(values["Work"].numpy()[:, 0], 1)
        assert np.max(x @ a.T - b) < 2e-5
        for name in ("Basis", "BasisInverse", "BasisBudget"):
            np.testing.assert_array_equal(values[name].numpy(), 123)
        run()
        np.testing.assert_array_equal(values["Output"].numpy()[:, :nq], x)
    print("Single block: one exact solve matches HiGHS; four worlds and replay pass")


def check_graph_gate():
    # Worlds stop at different generations; an inactive world must not stop peers.
    for passes in (1, 2, 3, 5, 8, 16):
        values = packed(
            np.array([[1.0, -1.0]]) * 1e-3, np.array([0.2]) * 1e-3, 1, worlds=4
        )
        values["Caps"].copy_(np.array([[0], [0.25], [0.5], [1]], np.float32))
        run = frozen_propagation(values, 1, passes)
        run()
        fields = ("Output", "Work", "AcceptedSoft", "Status")
        expected = {name: values[name].numpy() for name in fields}
        graph = gpu.Graph()
        with graph.capture():
            run()
        for _ in range(3):
            graph.replay()
            for name in fields:
                np.testing.assert_array_equal(values[name].numpy(), expected[name])
        for failed in (0, 1):
            values["Status"].zero_()
            values["Status"][failed, 2] = 32
            graph.replay()
            others = [world for world in range(4) if world != failed]
            actual = values["Output"].numpy()
            np.testing.assert_array_equal(actual[others], expected["Output"][others])
            np.testing.assert_array_equal(actual[failed], 0)
            np.testing.assert_array_equal(
                values["Work"].numpy()[others], expected["Work"][others]
            )
            assert values["Work"].numpy()[failed, 0] == 0
        values["Status"][:, 2] = 32
        graph.replay()
        np.testing.assert_array_equal(values["Output"].numpy(), 0)
        assert not values["Work"].numpy().any()
    print(
        "Graph gate: unequal world termination, 1/2/3/5/8/16 passes, errors and replay pass"
    )


def check_failed_publication():
    """An error in one world must leave its rigid anchor untouched."""
    from vertex_lab.model.rigid_data import RigidBodyStateData

    values = packed(np.array([[1.0, -1.0, 0.0]]) * 1e-3,
                    np.array([0.2]) * 1e-3, 2, worlds=4)
    block = block_fixture(values, 2, 2)
    path = np.arange(4 * 2 * 12, dtype=np.float32).reshape(4, 1, 2, 12) / 100
    initial = np.arange(4 * 12, dtype=np.float32).reshape(4, 1, 12) / 10
    coefficients = np.array([[0.25, 0.5]] * 4, np.float32)
    block.Path = gpu.tensor(path)
    block.rigid = RigidBodyStateData.__new__(RigidBodyStateData)
    block.rigid.anchor = gpu.tensor(initial)
    block.JointPrevious.copy_(coefficients)
    values["Status"][1, 2] = 32
    publish = block._call_publish
    original = gpu.tensor(initial)
    graph = gpu.Graph()
    with graph.capture():
        block.rigid.anchor.copy_(original)
        publish()
    expected = initial.copy()
    expected[[0, 2, 3]] += np.einsum("wbjc,wj->wbc", path, coefficients)[[0, 2, 3]]
    for _ in range(3):
        graph.replay()
        np.testing.assert_allclose(
            block.rigid.anchor.numpy(), expected, atol=2e-7,
            rtol=2 * np.finfo(np.float32).eps,
        )
        np.testing.assert_array_equal(block.rigid.anchor.numpy()[1], initial[1])
    print("Failed-world joint anchor publication is suppressed under graph replay")


def main():
    check_graph_gate()
    check_failed_publication()
    check_single_block()
    check_full_motion_gate()
    check_basis_budget_gate()
    check_unused_closure()
    check_exact_duplicates()
    check_contact_fixture()
    check_contact_fixture(
        Path(__file__).with_name("fixtures") / "joint_block_basis_reuse.npz"
    )
    rng = np.random.default_rng(193)
    checked = 0
    for nq in (1, 2, 3, 11, 31, 17):
        for case in range(12):
            a = rng.uniform(-1, 1, (40, nq + 5))
            a[rng.uniform(size=a.shape) < 0.6] = 0
            a[:, nq:] = 0
            for r in range(40):
                a[r, nq + r % 5] = rng.uniform(-1, 1)
            b = rng.uniform(0, 0.4, 40)
            problem = Problem(
                a[:, :nq], a[:, nq:], b, np.ones(nq + 5), np.full(40, 1e-8)
            )
            reference = oracle(problem)
            values = packed(a * 1e-3, b * 1e-3, nq, worlds=4)
            frozen_propagation(values, nq, values["Passes"])()
            status = values["Status"].numpy()
            assert not status.any(), (nq, case, values["Work"].numpy())
            x = np.c_[
                values["Output"].numpy()[:, :nq], values["AcceptedSoft"].numpy()[:, :5]
            ]
            error = (
                (nq + 3)
                * np.finfo(np.float32).eps
                * (np.abs(x) @ np.abs(a.T) + np.abs(b))
            )
            assert np.all(x @ a.T - b <= error), np.max(x @ a.T - b)
            # Different optimal local vertices can yield a different finite-pass limit.
            # Each generated fixture has a generic unique joint optimum in each round.
            np.testing.assert_allclose(
                x, np.broadcast_to(reference, x.shape), atol=2e-5, rtol=0
            )
            checked += 1
    print(
        "production basis solver:",
        checked,
        "random mixed LPs, 4 worlds, per-block HiGHS oracle pass",
    )


if __name__ == "__main__":
    main()
