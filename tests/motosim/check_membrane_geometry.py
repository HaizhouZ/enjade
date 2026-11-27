from vertex_lab.solver.data import AssemblyData, IntegrationData
from vertex_lab.assembly.local_step import CompactLocalData
from vertex_lab.assembly.plan import CompactMaterialData

# ruff: noqa: E402
"""Production membrane force/action versus FP64 area and energy derivatives."""

import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np
import cutlass
from cutlass import cute

from cutlass.cute import jit
from vertex_lab.assembly.bsr.runtime import factor_add, membrane_factors, inverse_row, membrane_geometry
from vertex_lab.common import runtime as rt


def material_context(elements, aligned, factors, forces, prior):
    state = AssemblyData(factors=factors, forces=forces)
    history = CompactLocalData.__new__(CompactLocalData)
    history.plan = CompactMaterialData.__new__(CompactMaterialData)
    history.plan.elements = elements
    history.integration = IntegrationData(aligned=aligned)
    history.prior0 = prior
    return state, history


@jit
def make_check(count, rest_inverse=(1.0, 0.0, 0.0, 1.0), mu=2.0, lam=3.0):
    @cute.kernel
    def main(
        X: cute.Tensor,
        Geo: cute.Tensor,
        Force: cute.Tensor,
        Diagonal: cute.Tensor,
        Matrix: cute.Tensor,
        Inverse: cute.Tensor,
    ):
        block = cute.arch.block_idx()[0]
        for lane in range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
            sample = block * 32 + lane
            if sample < count:
                x = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
                p = cute.make_rmem_tensor(cute.make_ordered_layout((4,), order=(0,)), cutlass.Float32)
                coefficients = cute.make_rmem_tensor(cute.make_ordered_layout((5,), order=(0,)), cutlass.Float32)
                geometry = cute.make_rmem_tensor(cute.make_ordered_layout((8, 3), order=(1, 0)), cutlass.Float32)
                for c in cutlass.range_constexpr(3):
                    for k in cutlass.range_constexpr(3):
                        x[c, k] = X[sample, c, k]
                p[0], p[1] = rest_inverse[0], rest_inverse[1]
                p[2], p[3] = rest_inverse[2], rest_inverse[3]
                coefficients[0], coefficients[1], coefficients[2] = mu, lam, 0
                coefficients[3], coefficients[4] = mu + lam, 1.0 + mu / (mu + lam)
                membrane_geometry(x, p, geometry)
                elements = cute.make_rmem_tensor(cute.make_ordered_layout((1, 17), order=(1, 0)), cutlass.Int32)
                aligned = cute.make_rmem_tensor(cute.make_ordered_layout((3, 1, 4), order=(2, 1, 0)), cutlass.Float32)
                factors = cute.make_rmem_tensor(cute.make_ordered_layout((32, 1), order=(1, 0)), cutlass.Float32)
                forces = cute.make_rmem_tensor(cute.make_ordered_layout((9, 1), order=(1, 0)), cutlass.Float32)
                prior = cute.make_rmem_tensor(cute.make_ordered_layout((1, 1, 4), order=(2, 1, 0)), cutlass.Float32)
                for k in cutlass.range_constexpr(17):
                    elements[0, k] = 0
                for c in cutlass.range_constexpr(3):
                    elements[0, c] = c
                    for k in cutlass.range_constexpr(4):
                        aligned[c, 0, k] = X[sample, c, k] if k < 3 else 0
                elements[0, 6] = 1
                for k in cutlass.range_constexpr(4):
                    elements[0, 7 + k] = (p[k]).bitcast(cutlass.Int32)
                    prior[0, 0, k] = 0
                for k in cutlass.range_constexpr(5):
                    elements[0, 11 + k] = (coefficients[k]).bitcast(cutlass.Int32)
                elements[0, 16] = cutlass.Float32(0.5).bitcast(cutlass.Int32)
                state, history = material_context(elements, aligned, factors, forces, prior)
                membrane_factors(state, history, 0, 0.01)
                for i in cutlass.range_constexpr(8):
                    for j in cutlass.range_constexpr(3):
                        if (
                            i < 2
                            or i == 3
                            or i == 4
                            or i == 6
                            or (i == 7 and j == 0)
                        ):
                            Geo[sample, i, j] = geometry[i, j]
                for corner in cutlass.range_constexpr(3):
                    hessian = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            hessian[i, j] = 0
                    factor_add(factors, 0, corner, corner, hessian, 1)
                    for i in cutlass.range_constexpr(3):
                        Force[sample, corner, i] = forces[3 * corner + i, 0]
                        for j in cutlass.range_constexpr(3):
                            Diagonal[sample, corner, i, j] = hessian[i, j]
                    inverse = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
                    for i in cutlass.range_constexpr(3):
                        hessian[i, i] += 1.0
                    for axis in cutlass.range_constexpr(3):
                        inverse_row(hessian, inverse, 0, axis)
                    for i in cutlass.range_constexpr(3):
                        for j in cutlass.range_constexpr(3):
                            Inverse[sample, corner, i, j] = inverse[i, j]
                    for peer in cutlass.range_constexpr(3):
                        block = cute.make_rmem_tensor(cute.make_ordered_layout((3, 3), order=(1, 0)), cutlass.Float32)
                        for i in cutlass.range_constexpr(3):
                            for j in cutlass.range_constexpr(3):
                                block[i, j] = 0
                        factor_add(factors, 0, corner, peer, block, 1)
                        for i in cutlass.range_constexpr(3):
                            for j in cutlass.range_constexpr(3):
                                Matrix[sample, 3 * corner + i, 3 * peer + j] = (
                                    block[i, j]
                                )

    return main


def energy(x):
    f = x[1:] - x[0]
    area = np.linalg.norm(np.cross(f[0], f[1]))
    return 0.5 * (np.sum(f * f) + 2.5 * (area - 1.4) ** 2)


def main():
    rng = np.random.default_rng(630)
    shapes = [
        np.array([[0, 0, 0], [1, 0, 0], [1, e, 0]])
        for e in (1, 1e-2, 1e-4, 1e-6, 1e-8, 0)
    ]
    # Rotated nearly collinear inputs; the FP64 oracle starts from the same FP32 positions.
    for _ in range(24):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        for e in (0.01, 1e-4, 1e-6):
            shapes.append(np.array([[0, 0, 0], [1, 0, 0], [1, e, 0]]) @ rotation)
        shapes.append(rng.normal(size=(3, 3)))
    rest_cases = []
    for _ in range(12):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rest_cases.append(len(shapes))
        for scale in ((1, 1), (0.4, 0.8), (0.8, 1.3), (1.4, 1.6)):
            shapes.append(
                np.array([[0, 0, 0], [scale[0], 0, 0], [0, scale[1], 0]]) @ rotation
            )
    exact_start = len(shapes)
    for _ in range(64):
        direction = rng.normal(size=3).astype(np.float32)
        shapes.append(np.array([np.zeros(3), direction, 2 * direction]))
    x = np.array(shapes, dtype=np.float32)
    n = len(x)
    out = [
        rt.zeros(shape, device="cuda")
        for shape in ((n, 8, 3), (n, 3, 3), (n, 3, 3, 3), (n, 9, 9), (n, 3, 3, 3))
    ]
    make_check(n)(rt.tensor(x), *out)
    geo, force, diagonal, matrix, inverse = [v.numpy() for v in out]
    for v in (geo, force, diagonal, matrix, inverse):
        assert np.isfinite(v).all()
    np.testing.assert_array_equal(geo[exact_start:, 7, 0], np.float32(1e-10))
    np.testing.assert_array_equal(geo[exact_start:, 3:5], 0)
    area_errors, force_errors, fd_errors, normal_errors = [], [], [], []
    for s, positions in enumerate(x.astype(float)):
        f = positions[1:] - positions[0]
        cross = np.cross(f[0], f[1])
        area = max(np.linalg.norm(cross), 1e-10)
        grad = np.array([np.cross(f[1], cross / area), np.cross(cross / area, f[0])])
        stress = 2 * f + 5 * (area - 1.4) * grad
        expected = 0.5 * np.array([stress.sum(0), -stress[0], -stress[1]])
        # FP32 input quantization/operation error scales as epsilon / sin(angle).
        tolerance = max(3e-6, 6e-8 / area) if 6 <= s < exact_start else 3e-6
        np.testing.assert_allclose(geo[s, 7, 0], area, rtol=tolerance, atol=1e-10)
        np.testing.assert_allclose(geo[s, 3:5], grad, rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(
            force[s], expected, rtol=tolerance, atol=10 * tolerance
        )
        np.testing.assert_allclose(matrix[s], matrix[s].T, rtol=2e-5, atol=2e-5)
        normal = cross / area
        stress_area = 5 * (area - 1.4)
        projected = 0.5 * (max(2 + stress_area, 0) + max(2 - stress_area, 0))
        cofactor = np.array(
            [
                [np.dot(f[1], f[1]), -np.dot(f[0], f[1])],
                [-np.dot(f[0], f[1]), np.dot(f[0], f[0])],
            ]
        )
        normal_correction = (projected - 2) * np.eye(2) - max(
            stress_area, 0
        ) / area * cofactor
        for c, shape_gradient in enumerate(([-1, -1], [1, 0], [0, 1])):
            b = np.asarray(shape_gradient, dtype=float)
            area_gradient = b @ grad
            expected_diagonal = 0.5 * (
                projected * np.dot(b, b) * np.eye(3)
                + 5 * np.outer(area_gradient, area_gradient)
                - (b @ normal_correction @ b) * np.outer(normal, normal)
            )
            np.testing.assert_allclose(
                diagonal[s, c],
                expected_diagonal,
                rtol=max(2e-5, tolerance),
                atol=max(2e-5, 10 * tolerance),
            )
            np.testing.assert_allclose(
                diagonal[s, c],
                matrix[s, 3 * c : 3 * c + 3, 3 * c : 3 * c + 3],
                rtol=2e-5,
                atol=2e-5,
            )
            np.testing.assert_allclose(
                inverse[s, c],
                np.linalg.inv(diagonal[s, c].astype(float) + np.eye(3)),
                rtol=2e-5,
                atol=2e-5,
            )
        assert np.linalg.eigvalsh(matrix[s].astype(float)).min() >= -1e-4
        if area > 1e-3:
            # Independent FP64 oracle for the selected old normal approximation.
            normal = cross / area
            a, b, c = np.dot(f[0], f[0]), np.dot(f[1], f[1]), np.dot(f[0], f[1])
            normal_h = 2 * np.eye(2) + max(5 * (area - 1.4), 0) / area * np.array(
                [[b, -c], [-c, a]]
            )
            masks = np.array([[-1, -1], [1, 0], [0, 1]])
            expected_normal = 0.5 * masks @ normal_h @ masks.T
            directions = np.kron(np.eye(3), normal[:, None])
            actual_normal = directions.T @ matrix[s] @ directions
            np.testing.assert_allclose(
                actual_normal, expected_normal, rtol=3e-5, atol=3e-5
            )
            normal_errors.append(float(np.max(np.abs(actual_normal - expected_normal))))
            if s in rest_cases:
                np.testing.assert_allclose(actual_normal, masks @ masks.T, atol=3e-6)

                # The corrected tangent-plane restriction still matches the
                # energy Hessian, including cross-vertex terms.
                def gradient(q):
                    f = q[1:] - q[0]
                    cross = np.cross(f[0], f[1])
                    area = np.linalg.norm(cross)
                    n = cross / area
                    g = np.array([np.cross(f[1], n), np.cross(n, f[0])])
                    stress = 2 * f + 5 * (area - 1.4) * g
                    return 0.5 * np.array([-stress.sum(0), stress[0], stress[1]])

                true_h = np.zeros((9, 9))
                for column in range(9):
                    plus, minus = positions.copy(), positions.copy()
                    plus.flat[column] += 1e-5
                    minus.flat[column] -= 1e-5
                    true_h[:, column] = (
                        (gradient(plus) - gradient(minus)) / 2e-5
                    ).ravel()
                tangent = np.eye(9) - directions @ directions.T
                np.testing.assert_allclose(
                    tangent @ matrix[s] @ tangent,
                    tangent @ true_h @ tangent,
                    rtol=1e-5,
                    atol=5e-6,
                )
                np.testing.assert_allclose(
                    tangent @ matrix[s] @ directions, 0, atol=5e-6
                )
        area_errors.append(abs(float(geo[s, 7, 0]) - area))
        force_errors.append(
            np.linalg.norm(force[s] - expected) / max(1, np.linalg.norm(expected))
        )
        if area > 1e-3:
            numeric = np.zeros((3, 3))
            step = 1e-6
            for c in range(3):
                for k in range(3):
                    plus, minus = positions.copy(), positions.copy()
                    plus[c, k] += step
                    minus[c, k] -= step
                    numeric[c, k] = -(energy(plus) - energy(minus)) / (2 * step)
            np.testing.assert_allclose(force[s], numeric, rtol=2e-4, atol=2e-4)
            fd_errors.append(float(np.max(np.abs(force[s] - numeric))))
    # The old FP32 Gram expression collapses this nonzero triangle's area.
    f = x[3, 1:]
    gram = np.dot(f[0], f[0]) * np.dot(f[1], f[1]) - np.dot(f[0], f[1]) ** 2
    assert gram == 0 and geo[3, 7, 0] > 0.9e-6
    result = dict(
        status="pass",
        cases=n,
        exact_rotated_collinear_cases=n - exact_start,
        area_max_abs_error=max(area_errors),
        force_max_relative_error=max(force_errors),
        energy_fd_max_abs_error=max(fd_errors),
        old_gram_area=0.0,
        corrected_area=float(geo[3, 7, 0]),
        max_action=float(np.max(np.abs(matrix))),
        normal_curvature_max_abs_error=max(normal_errors),
        rotated_rest_cases=len(rest_cases),
    )
    Path("results/membrane-geometry-check.json").write_text(
        json.dumps(result, indent=2)
    )
    print(result)


if __name__ == "__main__":
    main()
