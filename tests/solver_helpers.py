"""Shared independent solver references and model fixtures."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from enjade.model.body_model import BodyModel


def box(mode="dynamic", center=(0, 0, 0.5), angular=(0, 0, 0)):
    points = np.array(
        [
            [x, y, z]
            for x in (-0.02, 0.02)
            for y in (-0.02, 0.02)
            for z in (-0.02, 0.02)
        ],
        np.float32,
    )
    tri = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ],
        np.int32,
    )
    return BodyModel(
        points,
        tri,
        0.1,
        np.eye(3) * (0.1 * 0.04**2 / 6),
        mode=mode,
        translation=center,
        angular_velocity=angular,
    )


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


def make_scene(rf=False, planes=False):
    from enjade.model.scene import cloth
    from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings
    m = cloth(3, height=2.0, ground=planes)
    # A fixed soft sheet keeps the retained material path present while isolating
    # rigid free-flight in the same joint solver.
    m.data.particle_flags[:] = 0
    m.contact.capacity = 256
    m = m.with_bodies(
        [
            box(angular=(0.2, 0.3, 0.1)),
            box("kinematic", center=(0.2, 0, 0.5)),
            box("static", center=(-0.2, 0, 0.5)),
        ]
    )
    return Simulation(m, cfg=SimulationCfg(dt=1/120, sweeps=3, solver=SolverSettings(inner=5, residual_forwarding=rf)), cache_capacity=4096)


@lru_cache(maxsize=1)
def probe_library():
    from cutlass.runtime import load_module

    return load_module(str(Path(__file__).resolve().parents[1] / "build/native/unit_probes.so"))


def joint_scene(worlds=1, mode=True, passes=8):
    from enjade.model.joints import JointModel
    from enjade.model.scene import cloth
    from enjade.solver.runtime import Simulation, SimulationCfg, SolverSettings
    model = cloth(9, size=0.4, height=0.10, pinned=False)
    for index in (0, 8, 72, 80):
        model.data.particle_flags[index] = 0
    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16))]
    bodies[1].angular_velocity[:] = [0, 0, 0.2]
    joint = JointModel(
        0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0]
    )
    model = model.with_bodies(bodies).with_joints([joint])
    model.contact.capacity = 4096
    sim = Simulation(
        model, num_envs=worlds,
        cfg=SimulationCfg(dt=1 / 120, sweeps=5, solver=SolverSettings(
            inner=5, affine_bodies=True, joint_dat=mode, dat_max_passes=passes
        )),
    cache_capacity=8192,
        )
    return sim, joint


def assert_affine_transfer(before, after):
    """Check the symmetric rate and all three spin components for every point."""

    def moments(m):
        x = m.x.numpy().astype(float)
        g = m.G.numpy().reshape(-1, 3, 3).astype(float)
        phase = (x / m.settings.spacing - 0.5) % 1.0
        # Direct sum over the two possible centers and their two corners per axis.
        D = np.zeros_like(x)
        for center, weight in ((0, 1 - phase), (1, phase)):
            for corner in (-0.5, 0.5):
                D += 0.5 * weight * (center + corner - phase) ** 2
        B = g * D[:, None, :]
        return x, g, g + g.swapaxes(1, 2), B - B.swapaxes(1, 2)

    x, g, rate, spin = moments(before)
    y, h, new_rate, new_spin = moments(after)
    same = np.all(x == y, axis=1)
    np.testing.assert_array_equal(g[same], h[same])
    np.testing.assert_array_equal(
        np.diagonal(g, axis1=1, axis2=2), np.diagonal(h, axis1=1, axis2=2)
    )
    # Allow rounding of the two independently stored float32 entries.
    bound = np.finfo(np.float32).eps * (abs(h) + abs(h.swapaxes(1, 2)))
    assert np.all(abs(new_rate - rate) <= bound)
    assert np.all(abs(new_spin - spin) <= bound)
    np.testing.assert_array_equal(after.initial_G.numpy(), after.G.numpy())
