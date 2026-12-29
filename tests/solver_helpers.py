"""Shared independent solver references and model fixtures."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from enjade.model.body_model import BodyModel


@contextmanager
def resident_arrays(monkeypatch, *arrays):
    """Forbid host snapshots of live solver arrays, including their sliced views."""
    from enjade.common import runtime as gpu

    spans = [(a.data_ptr(), a.data_ptr() + a.numel()*a.element_size()) for a in arrays if a.numel()]
    read = gpu.Tensor.numpy

    def resident(t):
        if t.numel():
            first = t.data_ptr()
            assert all(first >= end or first + t.numel()*t.element_size() <= start for start, end in spans), t.shape
        return read(t)

    with monkeypatch.context() as patch:
        patch.setattr(gpu.Tensor, "numpy", resident)
        yield


def grid_sim(m, model=None, **mesh):
    from enjade import Model, Simulation, SimulationCfg

    cfg = SimulationCfg(dt=m.settings.dt, gravity=m.settings.gravity, sweeps=m.settings.sweeps)
    return Simulation(Model.mesh([], mpm=m, **mesh) if model is None else model, cfg=cfg)


def apic_spin(x, G, mass, spacing):
    """Per-particle angular momentum carried by the APIC velocity gradient."""
    # A trilinear distribution on cell centers followed by equal weights
    # on the eight corners has diagonal second moment D. The corner term
    # is h^2/4, independent of the subcell phase.
    phase = (x / spacing - 0.5) % 1
    D = spacing**2 * (0.25 + phase * (1 - phase))
    B = G * D[..., None, :]
    spin = (B - B.swapaxes(-1, -2))[..., [2, 0, 1], [1, 2, 0]]
    return mass[:, None] * spin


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


def dat_pair(left, right, modes=("dynamic", "dynamic")):
    """Equal lateral extents make the initial gap independent of representation."""
    from enjade.model.primitive import ConvexPolyhedron, Primitive

    bodies = [box(mode=m, center=(x, 0., .3)) for m, x in zip(modes, (0., .0402), strict=True)]
    shapes = dict(sphere=Primitive.sphere(.02), capsule=Primitive.capsule(.02, .01),
                  box=Primitive.box([.02]*3), cylinder=Primitive.cylinder(.02, .02))
    for b, kind in zip(bodies, (left, right), strict=True):
        if kind == "convex":
            b.convex_parts = (ConvexPolyhedron(b.points, b.triangles),)
        elif kind != "mesh":
            b.primitives = (shapes[kind],)
    return bodies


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


def assert_surface(shape, points):
    """Independent boundary residual in body coordinates."""
    from scipy.spatial import ConvexHull

    from enjade.model.primitive import ConvexPolyhedron

    if isinstance(shape, ConvexPolyhedron):
        planes = ConvexHull(shape.vertices).equations
        residual = (points @ planes[:, :3].T + planes[:, 3]).max(1)
    else:
        x = (points - shape.translation) @ shape.rotation
        r = shape.size[0]
        if shape.kind == "box":
            residual = (abs(x) - shape.size).max(1)
        elif shape.kind == "cylinder":
            residual = np.maximum(np.linalg.norm(x[:, :2], axis=1) - r, abs(x[:, 2]) - shape.size[1])
        else:
            if shape.kind == "capsule":
                x[:, 2] -= np.clip(x[:, 2], -shape.size[1], shape.size[1])
            residual = np.linalg.norm(x, axis=1) - r
    np.testing.assert_allclose(residual, 0., atol=2e-6)


def shape_distance(w, pose, points, ids, *, reductions=False):
    from enjade.common import runtime as gpu

    n = len(ids)
    canonical = ids.shape[1] == 6
    args = [gpu.tensor(x) for x in (pose, points, ids)] + [
        gpu.zeros((n, 1, 11 if canonical else 7)), gpu.zeros((n, 1, 8 if canonical else 2), dtype=gpu.int32), gpu.zeros((n, 1, 3))]
    probe_library()["shape_distance"](w.integers.as_cute(), w.scalars.as_cute(),
        *(v.as_cute() for v in args), gpu.current_stream().native_handle)
    result, status, direction = (v.numpy()[:, 0] for v in args[-3:])
    if canonical:
        _check_feature(w, points, ids, result, status, reductions)
    return result[:, :7], status[:, :2], direction


def _check_feature(w, points, query, result, status, reductions):
    from enjade.common.fields import Field, ShapeField

    data = w.integers.numpy().ravel()
    edge, face, shape = data[data[Field.contact_features]:][:3]
    proxies = data[data[data[Field.shape_geometry] + ShapeField.proxies]:]
    keys, ids, weights = status[:, 2:4], status[:, 4:], result[:, 7:]
    np.testing.assert_array_equal(keys[:, 0], shape + query[:, 0])
    np.testing.assert_array_equal(ids[:, 0], proxies[query[:, 0]])
    np.testing.assert_array_equal(weights[:, 0], 1.)
    np.testing.assert_allclose(weights[:, 1:].sum(1), -1., atol=2e-6)
    assert (weights[:, 1:] <= 0).all(), weights[:, 1:].max()
    np.testing.assert_array_equal(weights[ids < 0], 0.)
    if query[0, 1] >= 0:
        np.testing.assert_array_equal(keys[:, 1], shape + query[:, 1])
        np.testing.assert_array_equal(ids[:, 1], proxies[query[:, 1]])
        np.testing.assert_array_equal(ids[:, 2:], -1)
        return
    live = status[:, 0] == 1
    assert (keys[:, 1] <= query[:, 5]).all()
    if reductions and query[0, 5] >= edge:
        assert (keys[live, 1] < edge).any()
    if reductions and query[0, 5] >= face:
        assert ((keys[live, 1] >= edge) & (keys[live, 1] < face)).any()
    # Decode the published key independently of the kernel, then reconstruct
    # the mesh point at which a unit contact force would act.
    for key, row in zip(keys[:, 1], ids[:, 1:], strict=True):
        if key < edge:
            expected = [key]
        elif key < face:
            base = data[Field.surface_edge_indices] + 4 * (key - edge)
            expected = sorted(data[base+2:base+4])
        else:
            base = data[Field.surface_tri_indices] + 3 * (key - face)
            expected = data[base:base+3].tolist()
        assert row.tolist() == expected + [-1]*(3-len(expected))
    span = points[np.arange(len(ids))[:, None], ids[:, 1:]]
    witness = np.einsum("ijk,ij->ik", span, -weights[:, 1:])
    np.testing.assert_allclose(witness[live], result[live, 4:7], atol=2e-7)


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
