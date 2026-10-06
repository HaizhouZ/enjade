"""Compare actual MotoSim spectral projection with IPC's formula and GPU blocks."""

import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path("results/franka-fixture-attribution/membrane-split")
OUT = ROOT / "psd-reference"
MOTO = Path("/home/harper/Documents/moto_sim")


def main():
    OUT.mkdir(exist_ok=True)
    library = OUT / "reference.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            "-I" + str(MOTO / "include"),
            "tests/robot/membrane_psd_reference.cpp",
            "-o",
            str(library),
        ],
        check=True,
    )
    function = ctypes.CDLL(str(library.resolve())).membrane_reference
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    function.argtypes = [array, ctypes.c_double, ctypes.c_double, array, array, array]
    function.restype = ctypes.c_int
    old, new = [np.load(ROOT / (v + ".npz")) for v in ("old", "new")]
    normal_abs = np.load(ROOT / "abs-normal-new-tangent.npz")
    mu, lam = 2.0, 3.0
    masks = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    jacobian = np.zeros((6, 9))
    for axis in range(3):
        for column in range(2):
            for corner in range(3):
                jacobian[2 * axis + column, 3 * corner + axis] = masks[corner, column]
    rows = []
    for i, x in enumerate(old["x"].astype(float)):
        f = np.ascontiguousarray((x[1:] - x[:1]).T)
        p, exact, projected = np.zeros(6), np.zeros((6, 6)), np.zeros((6, 6))
        assert function(f, mu, lam, p, exact, projected) == 0
        values, vectors = np.linalg.eigh(exact)
        # IPC Toolkit CLAMP and ABS, independently evaluated in FP64 here.
        clamp = (vectors * np.maximum(values, 0)) @ vectors.T
        absolute = (vectors * np.abs(values)) @ vectors.T
        np.testing.assert_allclose(projected, clamp, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            -0.5 * (jacobian.T @ p), new["force"][i].ravel(), rtol=2e-5, atol=2e-6
        )
        matrix = 0.5 * jacobian.T @ projected @ jacobian
        normal = np.cross(f[:, 0], f[:, 1])
        normal /= np.linalg.norm(normal)
        normal_basis = np.kron(np.eye(3), normal[:, None])
        actual = normal_basis.T @ new["matrix"][i] @ normal_basis
        target = normal_basis.T @ matrix @ normal_basis
        np.testing.assert_allclose(actual, target, rtol=2e-5, atol=3e-6)
        pn = normal_basis @ normal_basis.T
        absolute_matrix = 0.5 * jacobian.T @ absolute @ jacobian
        expected_abs_normal = (
            new["matrix"][i] - pn @ new["matrix"][i] @ pn + pn @ absolute_matrix @ pn
        )
        np.testing.assert_allclose(
            normal_abs["matrix"][i], expected_abs_normal, rtol=2e-5, atol=3e-6
        )
        np.testing.assert_array_equal(normal_abs["force"][i], new["force"][i])
        rows.append(
            dict(
                case=i,
                rest_case=i % 4 == 0,
                moto_vs_ipc_clamp_max_abs=float(np.abs(projected - clamp).max()),
                current_vs_full_psd_relative=float(
                    np.linalg.norm(new["matrix"][i] - matrix) / np.linalg.norm(matrix)
                ),
                current_vs_full_psd_normal_abs=float(np.abs(actual - target).max()),
                full_psd_normal_norm=float(np.linalg.norm(target)),
                old_normal_norm=float(
                    np.linalg.norm(normal_basis.T @ old["matrix"][i] @ normal_basis)
                ),
                ipc_abs_vs_clamp_relative=float(
                    np.linalg.norm(absolute - clamp) / np.linalg.norm(clamp)
                ),
                minimum_exact_eigenvalue=float(values.min()),
                normal_abs_oracle_error=float(
                    np.abs(normal_abs["matrix"][i] - expected_abs_normal).max()
                ),
            )
        )
    report = dict(
        cases=len(rows),
        rows=rows,
        moto_vs_ipc_clamp_max_abs=max(r["moto_vs_ipc_clamp_max_abs"] for r in rows),
        current_vs_full_psd_max_relative=max(
            r["current_vs_full_psd_relative"] for r in rows
        ),
        current_vs_full_psd_max_normal_abs=max(
            r["current_vs_full_psd_normal_abs"] for r in rows
        ),
        rest_full_psd_normal_norm=max(
            r["full_psd_normal_norm"] for r in rows if r["rest_case"]
        ),
        rest_old_normal_norm=max(r["old_normal_norm"] for r in rows if r["rest_case"]),
        ipc_implementation="Independent NumPy evaluation of verified IPC CLAMP/ABS formula, not IPC runtime",
        moto_headers={
            p: hashlib.sha256(
                (MOTO / "include/motosim/math" / p).read_bytes()
            ).hexdigest()
            for p in ("shell_psd.hpp", "shell_stable_neo_hookean.hpp")
        },
        moto_status="These two local MotoSim headers are untracked working-tree additions.",
    )
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
