"""Actual library reference functions versus isolated GPU PSD adapters."""

# ruff: noqa: E402
import argparse
import ctypes
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path("results/library-psd-comparison")


def reference():
    out = ROOT / "reference"
    out.mkdir(exist_ok=True)
    header = (
        (ROOT / "libuipc/src/library_sources.cuh")
        .read_text()
        .replace("#define UIPC_GENERIC __host__ __device__", "#define UIPC_GENERIC")
    )
    ipc = Path("/tmp/vertex-ipc-toolkit/src/ipc/utils/eigen_ext.tpp").read_text()
    ipc = ipc.replace('#include "eigen_ext.hpp"', "").replace(
        "#include <ipc/utils/logger.hpp>", ""
    )
    header += "\nnamespace ipc { enum class PSDProjectionMethod { NONE, CLAMP, ABS }; inline void log_and_throw_error(const std::string& s) {throw std::runtime_error(s);} }\n"
    code = (
        "#include <stdexcept>\n#include <cstdint>\n"
        + header
        + ipc
        + """
extern "C" void project_reference(const double* raw, int method, double* out) {
    Eigen::Matrix<double,9,9> h;
    for(int i=0;i<9;++i)for(int j=0;j<9;++j)h(i,j)=raw[9*i+j];
    if(method==0)uipc::backend::cuda::make_spd(h);
    else h=ipc::project_to_psd(h,method==1?ipc::PSDProjectionMethod::CLAMP:ipc::PSDProjectionMethod::ABS);
    for(int i=0;i<9;++i)for(int j=0;j<9;++j)out[9*i+j]=h(i,j);
}
"""
    )
    changed = (
        not (out / "reference.cpp").exists()
        or (out / "reference.cpp").read_text() != code
    )
    (out / "reference.cpp").write_text(code)
    if changed or not (out / "reference.so").exists():
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-I/usr/include/eigen3",
                "-shared",
                "-fPIC",
                str(out / "reference.cpp"),
                "-o",
                str(out / "reference.so"),
            ],
            check=True,
        )
    fn = ctypes.CDLL(str((out / "reference.so").resolve())).project_reference
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [array, ctypes.c_int, array]
    fn.restype = None
    return fn


def exact(f, mu=2.0, lam=3.0):
    # Independent energy Hessian by differentiating |f0 cross f1|.
    a, b = f[:, 0], f[:, 1]
    w = np.cross(a, b)
    j = np.linalg.norm(w)
    n = w / j
    dw = np.array(
        [np.cross(e, b) for e in np.eye(3)] + [np.cross(a, e) for e in np.eye(3)]
    )
    g = dw @ n
    hj = (dw @ dw.T - np.outer(g, g)) / j
    for i in range(3):
        for k in range(3):
            hj[i, 3 + k] += n @ np.cross(np.eye(3)[i], np.eye(3)[k])
            hj[3 + k, i] = hj[i, 3 + k]
    s = (lam + mu) * (j - 1) - mu
    return mu * np.eye(6) + (lam + mu) * np.outer(
        g, g
    ) + s * hj, mu * f.T.ravel() + s * g


def main(variant):
    ref = reference()
    source = ROOT / variant / "src"
    sys.path.insert(0, str(source.resolve()))
    import vertex_lab.tile_math  # noqa: F401
    import torch

    spec = importlib.util.spec_from_file_location(
        "geometry_check", "tests/motosim/check_membrane_geometry.py"
    )
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    rng = np.random.default_rng(421)
    rows = []
    for p in (
        np.eye(2),
        np.array([[2.0, -0.8], [0.0, 0.7]]),
        np.array([[0.4, 0.3], [-0.2, 1.1]]),
    ):
        shapes = []
        for _ in range(4):
            rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            for a, b, shear in (
                (1, 1, 0),
                (0.4, 0.8, 0.1),
                (0.8, 1.3, 0.2),
                (1.4, 1.6, 0.3),
            ):
                f = rotation @ np.array([[a, shear], [0, b], [0, 0]])
                shapes.append(np.vstack((np.zeros(3), (f @ np.linalg.inv(p)).T)))
        x = np.asarray(shapes, dtype=np.float32)
        n = len(x)
        out = [
            torch.zeros(shape, device="cuda")
            for shape in ((n, 8, 3), (n, 3, 3), (n, 3, 3, 3), (n, 9, 9), (n, 3, 3, 3))
        ]
        check.make_check(n, tuple(p.ravel()))(torch.from_numpy(x).cuda(), *out)
        _, force, diagonal, matrix, _ = [v.cpu().numpy() for v in out]
        m = np.vstack((-p.sum(axis=0), p))
        B = np.zeros((6, 9))
        for c in range(3):
            for a in range(2):
                for k in range(3):
                    B[3 * a + k, 3 * c + k] = m[c, a]
        for k, vertices in enumerate(x.astype(float)):
            f = (vertices[1:] - vertices[:1]).T @ p
            h, g = exact(f)
            hx = B.T @ h @ B
            hx = np.ascontiguousarray((hx + hx.T) * 0.5)
            native = [np.zeros((9, 9)) for _ in range(3)]
            for method in range(3):
                ref(hx, method, native[method])
            np.testing.assert_allclose(native[0], native[1], rtol=1e-11, atol=1e-11)
            eig, vec = np.linalg.eigh(hx)
            for method in range(3):
                v = np.abs(eig) if method == 2 else np.maximum(eig, 0)
                np.testing.assert_allclose(
                    native[method], (vec * v) @ vec.T, rtol=1e-10, atol=1e-10
                )
            if variant.startswith("motosim"):
                eig, vec = np.linalg.eigh(h)
                expected = 0.5 * B.T @ ((vec * np.maximum(eig, 0)) @ vec.T) @ B
            else:
                expected = 0.5 * native[2 if variant.startswith("ipc-abs") else 0]
            scale = max(np.linalg.norm(expected), 1.0)
            error = np.linalg.norm(matrix[k] - expected) / scale
            assert error < 2e-5, (variant, k, error)
            np.testing.assert_allclose(
                force[k].ravel(), -0.5 * B.T @ g, rtol=3e-5, atol=2e-5
            )
            np.testing.assert_allclose(matrix[k], matrix[k].T, rtol=3e-5, atol=2e-5)
            for c in range(3):
                np.testing.assert_allclose(
                    diagonal[k, c],
                    matrix[k, 3 * c : 3 * c + 3, 3 * c : 3 * c + 3],
                    rtol=3e-5,
                    atol=2e-5,
                )
            assert np.linalg.eigvalsh(matrix[k]).min() > -2e-5 * scale
            null = np.tile(np.eye(3), (3, 1))
            assert np.linalg.norm(matrix[k] @ null) < 2e-5 * scale
            # Directional finite difference is independent of the Hessian formula.
            direction = rng.normal(size=(3, 2))
            eps = 1e-6
            _, gp = exact(f + eps * direction)
            _, gm = exact(f - eps * direction)
            np.testing.assert_allclose(
                (gp - gm) / (2 * eps), h @ direction.T.ravel(), rtol=1e-6, atol=1e-6
            )
            rows.append(
                dict(
                    relative_matrix_error=float(error),
                    libuipc_ipc_error=float(np.max(abs(native[0] - native[1]))),
                )
            )
    result = dict(
        variant=variant,
        cases=len(rows),
        max_relative_error=max(r["relative_matrix_error"] for r in rows),
        libuipc_ipc_max_abs=max(r["libuipc_ipc_error"] for r in rows),
        passed=True,
    )
    (ROOT / variant / "verification.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(__doc__)
    p.add_argument(
        "variant",
        choices=(
            "motosim",
            "motosim-structured",
            "libuipc",
            "libuipc-structured",
            "libuipc-analytic",
            "ipc-abs",
            "ipc-abs-structured",
            "ipc-abs-analytic",
        ),
    )
    a = p.parse_args()
    main(a.variant)
