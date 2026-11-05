"""Independent force integration oracle, including slanted contact normals."""

# ruff: noqa: E402
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np
import tilelang
import tilelang.language as T
from scipy.integrate import quad

from vertex_lab.aot.backend import _compile_flags, _pass_configs
from vertex_lab.solver.soft_linesearch import TrialLineSearchAlgo

search = TrialLineSearchAlgo()


def compile_program(program):
    return tilelang.compile(
        program,
        target={"kind": "cuda", "arch": "sm_89"},
        execution_backend="tvm_ffi",
        compile_flags=_compile_flags,
        pass_configs={**_pass_configs, "tl.disable_thread_storage_sync": True},
    )


from vertex_lab.common import runtime as gpu


def force(x, data, state):
    normal = data[3:6]
    slip = x - data[:3]
    depth = data[15] - normal @ x
    eff = depth if depth < 0 else depth - data[14]
    kn = state[3]
    oldn = state[:3] @ normal
    fn = max(0, oldn + kn * eff)
    ns = normal @ slip
    tangent = state[:3] - normal * oldn - kn * (slip - normal * ns)
    length = np.linalg.norm(tangent)
    if length > data[12] * fn and length > 0:
        tangent *= data[12] * fn / length
    f = normal * fn + tangent
    active = f @ normal > 0
    alpha = kn if active and data[12] > 0 else 0
    beta = (kn if active and data[12] <= 0 else 0) + (
        data[13] if active and ns < 0 else 0
    )
    if active and ns < 0:
        f -= data[13] * ns * normal
    return (f, alpha * np.eye(3) + beta * np.outer(normal, normal))


cases = 512


@T.prim_func
def probe(
    X: T.Tensor((cases, 3), "float32"),
    D: T.Tensor((cases, 3), "float32"),
    Data: T.Tensor((cases, 16), "float32"),
    State: T.Tensor((cases, 4), "float32"),
    Initial: T.Tensor((cases, 3), "float32"),
    H: T.Tensor((cases, 3, 3), "float32"),
    Out: T.Tensor((cases, 9), "float32"),
):
    with T.Kernel(cases, threads=32) as c:
        lane = T.get_thread_binding()
        if lane < 16:
            x = T.alloc_local((3,), "float32")
            d = T.alloc_local((3,), "float32")
            prior = T.alloc_local((3,), "float32")
            normal = T.alloc_local((3,), "float32")
            state = T.alloc_local((3,), "float32")
            initial = T.alloc_local((3,), "float32")
            h = T.alloc_local((3, 3), "float32")
            for k in T.unroll(3):
                x[k], d[k], prior[k], normal[k], state[k], initial[k] = (
                    X[c, k],
                    D[c, k],
                    Data[c, k],
                    Data[c, 3 + k],
                    State[c, k],
                    Initial[c, k],
                )
                for j in T.unroll(3):
                    h[k, j] = H[c, k, j]
            coefficients = T.alloc_local((26,), "float32")
            needed = search.prepare_contact(
                x,
                d,
                prior,
                normal,
                state,
                State[c, 3],
                Data[c, 12],
                Data[c, 13],
                Data[c, 15],
                Data[c, 14],
                initial,
                h,
                T.float32(1),
                coefficients,
            )
            if lane < 9:
                Out[c, lane] = 0
                if needed:
                    Out[c, lane] = search.score_contact(
                        coefficients, T.float32(1) / T.float32(1 << lane)
                    )


rng = np.random.default_rng(916)
x = rng.uniform(-0.001, 0.001, (cases, 3)).astype(np.float32)
d = rng.uniform(-0.001, 0.001, (cases, 3)).astype(np.float32)
d *= 10.0 ** rng.uniform(-5, 1, (cases, 1)).astype(np.float32)
data = np.zeros((cases, 16), np.float32)
data[:, 5] = 1
normals = rng.normal(size=(cases - 8, 3))
normals /= np.linalg.norm(normals, axis=1)[:, None]
data[8:, 3:6] = normals
state = rng.uniform(-0.5, 0.5, (cases, 4)).astype(np.float32)
state[:, 3] = rng.uniform(100, 3000, cases)
data[:, 12] = rng.uniform(0, 1.6, cases)
data[:, 13] = rng.uniform(0, 20, cases)
data[:, 14] = rng.uniform(0, 0.00015, cases)
x[:8] = 0
d[:8] = 0
data[:8, 12:] = 0
state[:8, :3] = 0
state[:8, 3] = 1000
x[:8, 2] = [0.0001, 0.0001, -0.0001, 0, -0.0001, -0.0002, 0.00005, -0.00001]
d[:8, 2] = [0.001, -0.001, 0.001, -0.001, 0.0003, -0.0005, -0.0005, 0.0005]
data[3:8, 12] = 0.7
d[3:8, 0] = 0.0004
state[4:8, 2] = 0.2
data[4:8, 14] = 0.00015
data[5:8, 13] = 20
initial = np.empty_like(x)
h = np.empty((cases, 3, 3), np.float32)
for c in range(cases):
    initial[c], h[c] = force(
        x[c].astype(float), data[c].astype(float), state[c].astype(float)
    )
out = gpu.zeros((cases, 9))
program = compile_program(probe)
program(*(gpu.tensor(a) for a in (x, d, data, state, initial, h)), out)
actual = out.numpy()
expected = np.zeros_like(actual, dtype=float)
for c in range(cases):
    for j in range(9):
        amount = 2.0 ** (-j)
        normal = data[c, 3:6].astype(float)
        depth = -float(normal @ x[c])
        slope = -float(normal @ d[c])
        kn = float(state[c, 3])
        oldn = float(normal @ state[c, :3])
        mu = float(data[c, 12])
        points = []
        if slope:
            points = [
                (-depth) / slope,
                (-oldn / kn - depth) / slope,
                (float(data[c, 14]) - oldn / kn - depth) / slope,
                -depth / slope,
            ]
        tangent = (
            state[c, :3].astype(float)
            - normal * oldn
            - kn * (x[c] - normal * (normal @ x[c]))
        )
        b = -kn * (d[c].astype(float) - normal * (normal @ d[c]))
        for prior in [0, float(data[c, 14])]:
            origin = oldn + kn * (depth - prior)
            normal_slope = kn * slope
            poly = [
                b @ b - mu * mu * normal_slope**2,
                2 * (tangent @ b - mu * mu * origin * normal_slope),
                tangent @ tangent - mu * mu * origin**2,
            ]
            for root in np.roots(np.trim_zeros(poly, "f")):
                if np.isreal(root):
                    points.append(float(np.real(root)))
        points = sorted(set(t for t in points if 0 < t < amount))
        work, _ = quad(
            lambda t: (
                -force(
                    x[c].astype(float) + t * d[c],
                    data[c].astype(float),
                    state[c].astype(float),
                )[0]
                @ d[c]
            ),
            0,
            amount,
            points=points,
            epsabs=1e-12,
            epsrel=1e-9,
            limit=200,
        )
        expected[c, j] = (
            work
            + amount * initial[c] @ d[c]
            - 0.5 * amount * amount * d[c] @ h[c] @ d[c]
        )
error = abs(actual - expected)
report = dict(
    max_error_J=float(error.max()),
    first8_error_J=error[:8].max(axis=1).tolist(),
    max_case=np.unravel_index(error.argmax(), error.shape),
    choice_mismatches=int((actual.argmin(1) != expected.argmin(1)).sum()),
)
report["choice_mismatch_cost_spans_J"] = [
    float(np.ptp(expected[i]))
    for i in np.flatnonzero(actual.argmin(1) != expected.argmin(1))
]
report["max_case"] = list(map(int, report["max_case"]))
Path("build").mkdir(exist_ok=True)
Path("build/trial-linesearch-work.json").write_text(json.dumps(report, indent=2))
print(report, flush=True)
assert error.max() < 1e-7
