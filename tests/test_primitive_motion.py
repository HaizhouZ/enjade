"""Whole-primitive final DAT bounds independent of the surface triangulation."""

import cutlass
import numpy as np
import pytest
from numpy.typing import NDArray

from enjade.backend import runtime as gpu
from enjade.backend.aot.dispatch import solver_kernels
from enjade.core.layout.body_model import BodyModel
from enjade.core.layout.primitive import Primitive
from enjade.execution.settings import SolverComparison, SolverSettings
from enjade.solver.hybrid_dat.admission.spec import ROWS_PER_SHAPE
from enjade.solver.hybrid_dat.analytic import (
    motion_shapes,
)
from enjade.solver.hybrid_dat.dat_joint import RowLaunch


def test_primitive_motion_scope():
    with pytest.raises(ValueError, match="spatial"):
        SolverSettings(
            hybrid_dat_coordinates="unit",
            comparison=SolverComparison(
                analytic_motion_bounds=True, analytic_scalar_final=True
            ),
        )
    body = BodyModel(
        primitives=(Primitive.capsule(0.1, 0.5), Primitive.sphere(0.1)),
        triangles=np.empty((0, 3), np.int32),
        mass=1.0,
        inertia=np.eye(3),
        points=np.array([[0, 0, 0.6]], np.float32),
    )
    shapes, owners = motion_shapes([body])
    assert owners == [0, 0]
    np.testing.assert_allclose(np.array(shapes)[:, 4:], [[0, 0, 0.5], [0, 0, 0]])
    body.points[0] = [0.2, 0, 0]
    with pytest.raises(ValueError, match="outside"):
        motion_shapes([body])


def motion_inequalities(dx: float, modes: NDArray[np.float64], half_axis: list[float]):
    q = gpu.tensor(np.zeros(12, np.float32))
    shape = gpu.tensor(np.array([0.0, 0.0, 0.0, 0.125, *half_axis], np.float64))
    owner = gpu.zeros(1, dtype="int32")
    scratch = gpu.zeros(1, dtype="float64")
    owners = gpu.empty(2 * ROWS_PER_SHAPE, dtype="int32")
    vals = gpu.empty(14 * ROWS_PER_SHAPE, dtype="float64")
    bounds = gpu.empty(ROWS_PER_SHAPE, dtype="float64")
    trial = np.zeros(12, np.float32)
    trial[0] = dx
    trial[3:] = modes.sum(0).T.ravel()
    ties = gpu.zeros(1, dtype="int32")
    kernel = RowLaunch(
        solver_kernels().hybrid_dat.admission.kernel.pack_spatial,
        q,
        gpu.tensor(trial),
        gpu.tensor(modes.ravel()),
        scratch,
        owner,
        owner,
        scratch,
        scratch,
        owners,
        vals,
        bounds,
        cutlass.Int32(0),
        cutlass.Int32(0),
        cutlass.Int32(ROWS_PER_SHAPE),
        shape,
        owner,
        cutlass.Int32(ROWS_PER_SHAPE),
        ties,
        blocks=1,
    )
    kernel()
    rows = vals.numpy(expected=np.float64).reshape(14, ROWS_PER_SHAPE).T
    h = bounds.numpy(expected=np.float64)
    assert not rows[:, 7:].any()
    return rows[:, :7], h, int(ties.numpy(expected=np.int32)[0])


@pytest.mark.parametrize("half_axis", [[0, 0, 0], [0, 0.24, 0.32]])
def test_support_rows(half_axis: list[float]):
    # A rotation about +z makes the x displacement depend on the entire y extent.
    # Include both signs, a stationary axis and a trial that reverses inside the solid.
    modes = np.zeros((4, 3, 3))
    modes[2, 0, 1] = -1
    modes[2, 1, 0] = 1
    for dx in (-1.0, 0.05, 1.0):
        A, h, tied = motion_inequalities(dx, modes, half_axis)
        # y changes sign for every translation. A crossing on x adds its
        # two rotation modes and its nonzero translation to the same cycle.
        assert tied == ((1 << 3) | (1 << 5) | (0 if abs(dx) == 1 else (1 << 4) | 1))
        # Uniform scaling is always feasible.
        assert np.all(A @ np.ones(7) <= h + 1e-12)
        assert (h >= 0).all()
        if abs(dx) == 1:
            # Tight translation/rotation limit at the cap, including its radius.
            extent = abs(half_axis[1]) + 0.125
            x = np.ones(7)
            x[0] = extent
            assert np.all(A @ x <= h + 1e-12)
            x[0] -= 0.01
            assert (A @ x > h).any()
        else:
            x = np.ones(7)
            x[5] = 0.5
            assert (A @ x > h).any()


def test_cancelling_modes_keep_translation_independent():
    # A spin and a strain cancel on the x axis. Separate radius bounds
    # would incorrectly infer a sign change and tie x translation to rotation.
    modes = np.zeros((4, 3, 3))
    modes[2, 0, 1] = -1
    modes[2, 1, 0] = 1
    modes[3, 0, 1] = 1
    modes[3, 1, 0] = 1
    A, h, tied = motion_inequalities(0.0625, modes, [0, 0.25, 0])
    assert not (tied & 1)
    x = np.ones(7)
    x[0] = 0.5
    assert np.all(A @ x <= h + 1e-12)
    # Unequal spin and strain now reverse the displacement at one end.
    x[5] = 0.0
    assert (A @ x > h).any()


def test_crossing_motion_does_not_constrain_zero_translation():
    modes = np.zeros((4, 3, 3))
    modes[2, 0, 1] = -1
    modes[2, 1, 0] = 1
    A, _, tied = motion_inequalities(0.0, modes, [0, 0.25, 0])
    assert not A[:, :3].any()
    assert tied == (1 << 3) | (1 << 4) | (1 << 5)
