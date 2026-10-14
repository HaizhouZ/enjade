"""BSR-only entrypoint, free-DOF RF oracle, graph/world isolation and failure gates."""

# ruff: noqa: E402
import argparse
import importlib.abc
import json
from pathlib import Path
import subprocess
import sys

sys.path[:0] = ["src", "tests/body", "tests/grasp"]
from vertex_lab.aot.dispatch import runtime_library
import numpy as np
import torch
from vertex_lab.model.model import cloth, Model
from vertex_lab.solver.runtime import Simulation
from vertex_lab.solver.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.solver.pcg import PCG
from check_rigid import box
from state_snapshot import snapshot, restore


class NoCompiler(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("tilelang", "tvm"):
            raise AssertionError("Runtime compiler import: " + fullname)


def no_process(*args, **kwargs):
    raise AssertionError("Runtime subprocess")


def seed_contact_inputs(owner):
    """Synthetic response producers must seed the same assembly view."""
    slots = owner.batch.contact_slots
    ids = slots.tensors["ids"][0].cpu().numpy().T.copy()
    weights = slots.tensors["weights"][0].cpu().numpy().T
    response = slots.response[0].cpu().numpy().T
    normal_tensor = slots.tensors["data"][0, 6:12].cpu().numpy().T
    # Float64 intermediates emulate one FP32 multiply-add for these fixtures.
    k = response[:, 4:5].astype(np.float64) * normal_tensor.astype(np.float64)
    k[:, [0, 3, 5]] += response[:, 3:4].astype(np.float64)
    packed = np.zeros((owner.cap, 20), np.float32)
    packed[:, :4] = ids.view(np.float32)
    packed[:, 4:8] = weights
    packed[:, 8:11] = response[:, :3]
    packed[:, 11:17] = k.astype(np.float32)
    owner.arrays["contact_inputs"].copy_(torch.from_numpy(packed).cuda())


def matrix(owner):
    a = owner.arrays
    if hasattr(owner.batch.contact_slots, "inputs"):
        assert (
            a["contact_inputs"].data_ptr()
            == owner.batch.contact_slots.inputs.data_ptr()
        )
        assert "live_bsr_contact_inputs" not in owner.batch.storage
    rp, cols, refs, values, inv = [
        a[k].cpu().numpy()
        for k in ("rowptr", "columns", "refs", "coefficients", "inverse")
    ]
    A = np.zeros((owner.dofs, owner.dofs))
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
        if row < owner.soft:
            A[row * 3 : row * 3 + 3, row * 3 : row * 3 + 3] = inv[
                row * 3 : row * 3 + 3, 3:6
            ]
            M[row * 3 : row * 3 + 3, row * 3 : row * 3 + 3] = inv[
                row * 3 : row * 3 + 3, :3
            ]
    for b in range(owner.bodies):
        lo = owner.soft * 3 + b * 6
        M[lo : lo + 6, lo : lo + 6] = inv[lo : lo + 6]
    free = np.diag(M) > 0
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
    torch.cuda.init()
    sys.meta_path.insert(0, NoCompiler())
    subprocess.Popen = no_process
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
        s = Simulation([m], sweeps=3, cache_capacity=4096)
        install_dual_state_local_pcg(s, 5, residual_forwarding=rf)
        p = s.runtime_batches[0].compact_local.pcg
        assert isinstance(p, PCG) and not hasattr(p, "base")
        s.step()
        p.initialize()
        A, M, free = matrix(p)
        f = p.arrays["rhs"].cpu().numpy().astype(float)
        e = p.history.cpu().numpy().ravel().astype(float)
        expected, _ = reference(A, M, f, e, 4 if rf else 5, False)
        p.solve()
        actual = p.displacement.cpu().numpy().ravel()
        relative = float(
            np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-20)
        )
        assert relative < 2e-4, relative
        assert not actual[~free].any()
        assert not p.history.cpu().numpy().ravel()[~free].any()
        assert not p.residual.cpu().numpy().ravel()[~free].any()
        assert not p.diagnostic.any().item()
        # Compression reuses the two original index words; views must alias them.
        arrays = p.arrays
        assert arrays["metadata"].shape == (p.capacity, 2)
        assert arrays["columns"].data_ptr() == arrays["metadata"].data_ptr()
        assert arrays["refs"].data_ptr() == arrays["metadata"].data_ptr() + 4
        assert "value_offsets" not in arrays
        # Cached and direct decoders apply exactly the same frozen operator.
        for cached in (0, 1, p.cache_blocks):
            arrays["unused"].fill_(cached)
            p.history.copy_(torch.from_numpy(e).to(p.history).reshape_as(p.history))
            p.solve()
            np.testing.assert_array_equal(p.displacement.cpu().numpy().ravel(), actual)
            assert not p.diagnostic.any().item()
        # A missing symbolic capacity rejects before publishing a solve result.
        counts = p.batch.storage["count"]
        counts[0, 2] = 1
        p.initialize()
        assert p.diagnostic.any().item()
        p.displacement.fill_(123)
        p.solve()
        assert (p.displacement == 123).all().item()
        counts[0, 2] = 0
        p.initialize()
        p.arrays["rhs"][int(np.flatnonzero(free)[0])] = float("nan")
        p.solve()
        assert p.diagnostic.any().item()
        checks.append(
            dict(
                rf=rf,
                operator_reference_relative=relative,
                fixed_rows_zero=True,
                overflow_rejected=True,
                nonfinite_rejected=True,
            )
        )
    # Independent worlds, pure-rigid zero-material launches, graph restoration.
    models = [Model.mesh([], bodies=[box(center=(i * 0.2, 0, 0.5))]) for i in range(8)]
    s = Simulation(models, sweeps=3, cache_capacity=4096)
    install_dual_state_local_pcg(s, 5, residual_forwarding=True)
    assert len(s.runtime_batches) == 8
    assert all(isinstance(b.compact_local.pcg, PCG) for b in s.runtime_batches)
    saved = snapshot(s)
    s.step()
    expected = np.array([w.body_pose.cpu().numpy() for w in s.worlds])
    restore(s, saved)
    s.enable_graph()
    s.step()
    actual = np.array([w.body_pose.cpu().numpy() for w in s.worlds])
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
