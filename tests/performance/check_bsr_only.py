"""BSR-only entrypoint, free-DOF RF oracle, graph/world isolation and failure gates."""

# ruff: noqa: E402
import argparse
import importlib.abc
import json
import subprocess
import sys
from pathlib import Path

sys.path[:0] = ["src", "tests/body", "tests/grasp"]
import numpy as np
from cutlass import cute
from check_rigid import box
from state_snapshot import restore, snapshot

from enjade.aot.dispatch import runtime_library
from enjade.model.scene import Model, cloth
from enjade.solver.runtime import SolverSettings
from enjade.solver.pcg_step import PCGAlgo
from enjade.solver.runtime import Simulation, SimulationCfg


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("tilelang", "tvm", "tvm_ffi"):
            raise AssertionError("Runtime compiler import: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Runtime compilation or subprocess")


def seed_contact_inputs(solver, response):
    """Synthetic response producers must seed the same assembly view."""
    history = solver.contact.history
    data = solver.assembly.data
    ids = history.ids[0].numpy().T.copy()
    weights = history.weights[0].numpy().T
    normal_tensor = history.data[0, 6:12].numpy().T
    # Float64 intermediates emulate one FP32 multiply-add for these fixtures.
    k = response[:, 4:5].astype(np.float64) * normal_tensor.astype(np.float64)
    k[:, [0, 3, 5]] += response[:, 3:4].astype(np.float64)
    packed = np.zeros((data.cap, 20), np.float32)
    packed[:, :4] = ids.view(np.float32)
    packed[:, 4:8] = weights
    packed[:, 8:11] = response[:, :3]
    packed[:, 11:17] = k.astype(np.float32)
    solver.assembly.contact_inputs[0].copy_(packed)
    count = int(solver.integration.status[0, 1])
    live = history.rows[0, :count].numpy()
    numeric_slots = np.zeros(data.cap + 1, np.int32)
    numeric_counts = np.zeros(data.geometry_n + 1, np.int32)
    active = []
    for slot in live:
        corners = (ids[slot] >= 0) & (ids[slot] < data.soft) & (weights[slot] != 0)
        if np.any(response[slot, :3] != 0) and np.any(corners):
            active.append(slot)
    numeric_slots[: len(active)] = active
    numeric_slots[-1] = len(active)
    history.numeric_slots[0].copy_(numeric_slots)
    history.numeric_counts[0].copy_(numeric_counts)


def matrix(owner, operator=None, *, raw=False):
    operator = owner.assembly if operator is None else operator
    rp = operator.rows.numpy()
    metadata = operator.metadata.numpy()
    cols, refs = metadata[:, 0], metadata[:, 1]
    values, inv = operator.coefficients.numpy(), operator.inverse.numpy()
    A = np.zeros((owner.nodes * 3, owner.nodes * 3))
    M = np.zeros_like(A)
    for row in range(owner.nodes):
        for pos in range(rp[4 * row], rp[4 * row + 1]):
            ref = refs[pos]
            if values.ndim == 1:
                offset = ref >> 2
                if ref & 2:
                    block = values[offset : offset + 6][
                        np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
                    ]
                else:
                    block = values[offset : offset + 9].reshape(3, 3)
            else:
                block = values[ref >> 1].reshape(3, 3)
            A[row * 3 : row * 3 + 3, cols[pos] * 3 : cols[pos] * 3 + 3] = (
                block.T if ref & 1 else block
            )
        if row < operator.soft:
            A[row * 3 : row * 3 + 3, row * 3 : row * 3 + 3] += inv[
                row * 3 : row * 3 + 3, 3:6
            ]
            M[row * 3 : row * 3 + 3, row * 3 : row * 3 + 3] = inv[
                row * 3 : row * 3 + 3, :3
            ]
    for b in range(operator.bodies):
        width = operator.body_dofs
        lo = operator.soft * 3 + b * width
        M[lo : lo + width, lo : lo + width] = inv[lo : lo + width, :width]
    free = np.diag(M) > 0
    if raw:
        return A, M, free
    A[~free, :] = 0
    A[:, ~free] = 0
    return A, M, free


def reference(A, M, f, e, iterations, bodies):
    image = A @ e
    h = e @ image
    x = e * ((e @ f) / h) if e @ e > 0 else np.zeros_like(f)
    r = f - A @ x
    z = M @ r
    threshold = (f @ M @ f) * 2**-40 if bodies else 0
    rho = r @ z
    rho = 0 if rho <= threshold else rho
    gamma = image @ z / h if h > 0 and rho > 0 else 0
    p = z - gamma * e
    for _ in range(iterations):
        ap = A @ p
        curvature = p @ ap
        alpha = rho / curvature if rho > 0 and curvature > 0 else 0
        x += alpha * p
        r -= alpha * ap
        z = M @ r
        newrho = r @ z
        newrho = 0 if newrho <= threshold else newrho
        beta = newrho / rho if rho > 0 and curvature > 0 else 0
        gamma = (image @ z + beta * (image @ p)) / h if h > 0 and newrho > 0 else 0
        p = z + beta * p - gamma * e
        if newrho <= 0:
            p[:] = 0
        rho = newrho
    return x, r


def run():
    sys.meta_path.insert(0, NoCompiler())
    subprocess.Popen = no_process
    cute.compile = no_process
    assert not any(
        name.startswith(
            (
                "tile_local_rf.",
                "tile_local_resident.",
                "solver.local_pcg.local_",
                "tile_body_action.",
            )
        )
        for name in runtime_library().manifest["operations"]
    )
    checks = []
    for rf in (False, True):
        m = cloth(5, height=0.4, pinned=True)
        m.contact.capacity = 256
        s = Simulation(m, cfg=SimulationCfg(sweeps=3), cache_capacity=4096)
        s.solver_options = SolverSettings(inner=5, residual_forwarding=rf)
        p = s.solvers[0].pcg
        assert isinstance(p, PCGAlgo) and not hasattr(p, "base")
        s.step()
        p.initialize()
        A, M, free = matrix(p)
        data = p.assembly
        f = data.rhs.numpy().astype(float)
        e = p.history.numpy().ravel().astype(float)
        expected, _ = reference(A, M, f, e, 4 if rf else 5, False)
        p.solve()
        actual = data.displacement.numpy().ravel()
        relative = float(
            np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-20)
        )
        assert relative < 2e-4, relative
        assert not actual[~free].any()
        assert not p.history.numpy().ravel()[~free].any()
        assert not data.residual.numpy().ravel()[~free].any()
        assert not data.diagnostic.numpy().any()
        # Compression reuses the two original index words; views must alias them.
        assert data.metadata.shape == (data.capacity, 2)
        assert data.metadata[:, 0].data_ptr() == data.metadata.data_ptr()
        assert data.metadata[:, 1].data_ptr() == data.metadata.data_ptr() + 4
        # Cached and direct decoders apply exactly the same frozen operator.
        for cached in (0, 1, p.cache_blocks):
            data.cache_control.fill_(cached)
            p.history.copy_(e.reshape(p.history.shape))
            p.solve()
            np.testing.assert_array_equal(data.displacement.numpy().ravel(), actual)
            assert not data.diagnostic.numpy().any()
        # A rejected assembly must not publish a new solve result.
        data.diagnostic[0, 0] = 1
        data.displacement.fill_(123)
        p.solve()
        assert (data.displacement.numpy() == 123).all()
        p.initialize()
        data.rhs[int(np.flatnonzero(free)[0])] = float("nan")
        s.solvers[0].assembly.call_publish()
        p.solve()
        assert data.diagnostic.numpy().any()
        checks.append(
            dict(
                rf=rf,
                operator_reference_relative=relative,
                fixed_rows_zero=True,
                latched_diagnostic_rejected=True,
                nonfinite_rejected=True,
            )
        )
    # Independent worlds, pure-rigid zero-material launches, graph restoration.
    models = [Model.mesh([], bodies=[box(center=(i * 0.2, 0, 0.5))]) for i in range(8)]
    s = Simulation(models[0], num_envs=len(models), cfg=SimulationCfg(sweeps=3), cache_capacity=4096)
    for i, item in enumerate(models[1:], 1):
        s.replace_world(i, item, None, None)
    s.solver_options = SolverSettings(inner=5, residual_forwarding=True)
    assert len(s.runtime_batches) == 8
    assert all(isinstance(solver.pcg, PCGAlgo) for solver in s.solvers)
    saved = snapshot(s)
    s.step()
    expected = np.array([w.body_pose.numpy() for w in s.worlds])
    restore(s, saved)
    s.enable_graph()
    s.step()
    actual = np.array([w.body_pose.numpy() for w in s.worlds])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(actual[:, 0, 2], 0.5 - 9.81 * s.dt**2, atol=2e-6)
    np.testing.assert_allclose(actual[:, 0, 0], np.arange(8) * 0.2, atol=1e-7)
    checks.append(dict(worlds=8, pure_rigid=True, eager_graph_bitwise=True))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
