"""Shared independent solver references and model fixtures."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

import enjade as ej
from enjade.api import _compile
from enjade.core.layout.body_model import BodyModel

if TYPE_CHECKING:
    from enjade.api.model import Model
    from enjade.api.simulation import Simulation
    from enjade.api.world import World
    from enjade.backend.runtime import Tensor
    from enjade.core.data import AssemblyData
    from enjade.core.layout.joints import JointModel
    from enjade.core.layout.primitive import ConvexPolyhedron, Primitive
    from enjade.domains.mpm.particles import MPMAlgo, MPMMaterial
    from enjade.solver.pcg.pcg_step import PCGAlgo


def grid_masses(sim: Simulation):
    """Mass on active rows as consumed by the resident solver."""
    from enjade.core.fields.spec import Field

    world = sim.world
    start = int(world.integers.numpy()[Field.particle_mass])
    assembly = sim.execution.solvers[0].mpm_assembly
    assert assembly is not None
    count = int(assembly.grid.layout.numpy(expected=np.int32)[0])
    return world.scalars[start : start + count].numpy().astype(float)


def gap_target(target: str, h: float, bulk: MPMMaterial | None = None):
    """Centred gap for both particle and tool probes, with lower surface depth."""
    from enjade import MPMCfg, MPMPaper, MPMRod

    shape = {"bulk": (2, 2, 2), "sheet": (4, 4, 1), "rod": (4, 1, 1)}[target]
    xyz = np.indices(shape).reshape(3, -1).T
    xyz = (xyz - (np.array(shape) - 1) / 2) * h + [0.04, 0.04, 0.05]
    if target == "bulk":
        return MPMCfg(positions=xyz, rest_volumes=h**3, material=bulk), h
    if target == "sheet":
        paper = MPMPaper(young=30000.0, thickness=0.001)
        return MPMCfg(
            positions=xyz, rest_volumes=h * h * paper.thickness, material=paper
        ), paper.thickness / 2
    rod = MPMRod(young=30000.0, radius=0.0007)
    return rod.sample(xyz), rod.radius


def grid_sim(m: MPMAlgo, model: Model | None = None) -> tuple[MPMAlgo, Simulation]:
    from enjade import Simulation, SimulationCfg

    cfg = SimulationCfg(
        dt=m.settings.dt, gravity=m.settings.gravity, sweeps=m.settings.sweeps
    )
    sim = Simulation(_compile.mesh([], mpm=m) if model is None else model, cfg=cfg)
    particles = sim.mpm
    assert particles is not None
    return particles, sim


def apic_spin(
    x: np.ndarray, G: np.ndarray, mass: np.ndarray, spacing: float
) -> np.ndarray:
    """Per-particle angular momentum carried by the APIC velocity gradient."""
    # A trilinear distribution on cell centers followed by equal weights
    # on the eight corners has diagonal second moment D. The corner term
    # is h^2/4, independent of the subcell phase.
    phase = (x / spacing - 0.5) % 1
    D = spacing**2 * (0.25 + phase * (1 - phase))
    B = G * D[..., None, :]
    spin = (B - B.swapaxes(-1, -2))[..., [2, 0, 1], [1, 2, 0]]
    return mass[:, None] * spin


def box(
    mode: str = "dynamic",
    center: npt.NDArray[np.generic] | tuple[float, float, float] = (0, 0, 0.5),
    angular: npt.NDArray[np.generic] | tuple[float, float, float] = (0, 0, 0),
) -> BodyModel:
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
        translation=np.asarray(center, dtype=np.float32),
        angular_velocity=angular,
    )


def dat_pair(
    left: str, right: str, modes: tuple[str, str] = ("dynamic", "dynamic")
) -> list[BodyModel]:
    """Equal lateral extents make the initial gap independent of representation."""
    from enjade.core.layout.primitive import ConvexPolyhedron, Primitive

    bodies = [
        box(mode=m, center=(x, 0.0, 0.3))
        for m, x in zip(modes, (0.0, 0.0402), strict=True)
    ]
    shapes = {
        "sphere": Primitive.sphere(0.02),
        "capsule": Primitive.capsule(0.02, 0.01),
        "box": Primitive.box([0.02] * 3),
        "cylinder": Primitive.cylinder(0.02, 0.02),
    }
    for b, kind in zip(bodies, (left, right), strict=True):
        if kind == "convex":
            b.convex_parts = (
                ConvexPolyhedron(
                    b.points,
                    tuple(np.asarray(face, dtype=np.int32) for face in b.triangles),
                ),
            )
        elif kind != "mesh":
            b.primitives = (shapes[kind],)
    return bodies


def matrix(
    owner: PCGAlgo, operator: AssemblyData[Tensor] | None = None, *, raw: bool = False
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    operator = owner.assembly if operator is None else operator
    rp = operator.rows.numpy(expected=np.int32)
    metadata = operator.metadata.numpy(expected=np.int32)
    cols, refs = metadata[:, 0], metadata[:, 1]
    values = operator.coefficients.numpy(expected=np.float32)
    inv = operator.inverse.numpy(expected=np.float32)
    A = np.zeros((owner.nodes * 3, owner.nodes * 3))
    M = np.zeros_like(A)
    for row in range(owner.nodes):
        for pos in range(rp[4 * row], rp[4 * row + 1]):
            ref = int(refs[pos])
            if values.ndim == 1:
                offset = ref >> 2
                if ref & 2:
                    block = values[offset : offset + 6][
                        np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])
                    ]
                else:
                    block = values[offset : offset + 9].reshape(3, 3)
            else:
                block = np.take(values, ref >> 1, axis=0).reshape(3, 3)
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


def reference(
    A: npt.NDArray[np.float64],
    M: npt.NDArray[np.float64],
    f: npt.NDArray[np.float64],
    e: npt.NDArray[np.float64],
    iterations: int,
    bodies: bool,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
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


def make_scene(rf: bool = False, planes: bool = False) -> Simulation:
    from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings

    m = cloth(3, height=2.0, ground=planes)
    # A fixed soft sheet keeps the retained material path present while isolating
    # rigid free-flight in the same joint solver.
    m.data.particle_flags[:] = 0
    m.contact.capacity = 256
    m = _compile.attach_bodies(
        m,
        [
            box(angular=(0.2, 0.3, 0.1)),
            box("kinematic", center=(0.2, 0, 0.5)),
            box("static", center=(-0.2, 0, 0.5)),
        ],
    )
    return Simulation(
        m,
        cfg=SimulationCfg(
            dt=1 / 120, sweeps=3, solver=SolverSettings(inner=5, residual_forwarding=rf)
        ),
        cache_capacity=4096,
    )


@lru_cache(maxsize=1)
def probe_library():
    from cutlass.runtime import load_module

    return load_module(
        str(Path(__file__).resolve().parents[1] / "build/native/unit_probes.so")
    )


def assert_surface(
    shape: ConvexPolyhedron | Primitive, points: npt.NDArray[np.float64 | np.float32]
):
    """Independent boundary residual in body coordinates."""
    from scipy.spatial import ConvexHull

    from enjade.core.layout.primitive import ConvexPolyhedron

    def row_norm(vectors: np.ndarray) -> npt.NDArray[np.float64]:
        return np.linalg.norm(vectors, axis=1)

    if isinstance(shape, ConvexPolyhedron):
        planes = ConvexHull(shape.vertices).equations
        residual = (points @ planes[:, :3].T + planes[:, 3]).max(1)
    else:
        x = (points - shape.translation) @ shape.rotation
        r = shape.size[0]
        if shape.kind == "box":
            residual = (abs(x) - shape.size).max(1)
        elif shape.kind == "cylinder":
            residual = np.maximum(row_norm(x[:, :2]) - r, abs(x[:, 2]) - shape.size[1])
        else:
            if shape.kind == "capsule":
                x[:, 2] -= np.clip(x[:, 2], -shape.size[1], shape.size[1])
            residual = row_norm(x) - r
    np.testing.assert_allclose(residual, 0.0, atol=2e-6)


def shape_distance(
    w: World[Tensor],
    pose: np.ndarray,
    points: np.ndarray,
    ids: np.ndarray,
    *,
    reductions: bool = False,
):
    from enjade.backend import runtime as gpu

    n = len(ids)
    canonical = ids.shape[1] == 6
    args = [gpu.tensor(x) for x in (pose, points, ids)] + [
        gpu.zeros((n, 1, 11 if canonical else 7)),
        gpu.zeros((n, 1, 8 if canonical else 2), dtype=gpu.int32),
        gpu.zeros((n, 1, 3)),
    ]
    probe_library()["shape_distance"](
        w.integers.as_cute(),
        w.scalars.as_cute(),
        *(v.as_cute() for v in args),
        gpu.current_stream().native_handle,
    )
    result = args[-3].numpy(expected=np.float32)[:, 0]
    status = args[-2].numpy(expected=np.int32)[:, 0]
    direction = args[-1].numpy(expected=np.float32)[:, 0]
    if canonical:
        _check_feature(w, points, ids, result, status, reductions)
    return result[:, :7], status[:, :2], direction


def _check_feature(
    w: World[Tensor],
    points: np.ndarray,
    query: np.ndarray,
    result: np.ndarray,
    status: np.ndarray,
    reductions: bool,
):
    from enjade.core.fields.spec import Field, ShapeField

    data = w.integers.numpy(expected=np.int32).ravel()
    edge, face, shape = data[data[Field.contact_features] :][:3]
    proxies = data[data[data[Field.shape_geometry] + ShapeField.proxies] :]
    keys, ids, weights = status[:, 2:4], status[:, 4:], result[:, 7:]
    np.testing.assert_array_equal(keys[:, 0], shape + query[:, 0])
    np.testing.assert_array_equal(ids[:, 0], proxies[query[:, 0]])
    np.testing.assert_array_equal(weights[:, 0], 1.0)
    np.testing.assert_allclose(weights[:, 1:].sum(1), -1.0, atol=2e-6)
    assert (weights[:, 1:] <= 0).all(), weights[:, 1:].max()
    np.testing.assert_array_equal(weights[ids < 0], 0.0)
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
            expected = sorted(data[base + 2 : base + 4])
        else:
            base = data[Field.surface_tri_indices] + 3 * (key - face)
            expected = data[base : base + 3].tolist()
        assert row.tolist() == expected + [-1] * (3 - len(expected))
    span = points[np.arange(len(ids))[:, None], ids[:, 1:]]
    witness = np.einsum("ijk,ij->ik", span, -weights[:, 1:])
    np.testing.assert_allclose(witness[live], result[live, 4:7], atol=2e-7)


def joint_scene(
    worlds: int = 1, mode: bool = True, passes: int = 8
) -> tuple[Simulation, JointModel]:
    from enjade.api.simulation import Simulation, SimulationCfg, SolverSettings
    from enjade.core.layout.joints import JointModel

    model = cloth(9, size=0.4, height=0.10, pinned=False)
    for index in (0, 8, 72, 80):
        model.data.particle_flags[index] = 0
    bodies = [box(center=(-0.04, 0, 0.16)), box(center=(0.04, 0, 0.16))]
    assert isinstance(bodies[1].angular_velocity, np.ndarray)
    bodies[1].angular_velocity[:] = [0, 0, 0.2]
    joint = JointModel(
        0, 1, "revolute", parent_position=[0.04, 0, 0], child_position=[-0.04, 0, 0]
    )
    model = _compile.attach_joints(_compile.attach_bodies(model, bodies), [joint])
    model.contact.capacity = 4096
    sim = Simulation(
        model,
        num_envs=worlds,
        cfg=SimulationCfg(
            dt=1 / 120,
            sweeps=5,
            solver=SolverSettings(
                inner=5, affine_bodies=True, joint_dat=mode, dat_max_passes=passes
            ),
        ),
        cache_capacity=8192,
    )
    return sim, joint


def cloth(
    resolution: int = 9,
    size: float = 0.24,
    height: float = 0.2,
    pinned: bool = True,
    ground: bool = True,
    thickness: float = 1e-3,
) -> Model:
    """Build a square cloth with resolution vertices per side. Lengths are in metres."""
    from enjade.core.layout.mesh import grid

    if resolution < 2 or size <= 0:
        raise ValueError("Expected positive size and at least two nodes")
    q, faces = grid((-size / 2, -size / 2, height), resolution, size, alternating=False)

    return ej.SceneCfg(
        fem=ej.MeshCfg(
            positions=q,
            triangles=faces,
            mass=0.02 / len(q),
            collision_thickness=0.5 * thickness,
            pinned=[0, resolution - 1] if pinned else [],
        ),
        name="cloth",
        planes={"ground": ej.PlaneCfg()} if ground else {},
    ).to_model()


def tetrahedron(height: float = 0.15):
    """Build a single tetrahedral element above a horizontal plane."""
    q = np.array(
        [[0, 0, height], [0.06, 0, height], [0, 0.06, height], [0, 0, height + 0.06]],
        np.float32,
    )

    return ej.SceneCfg(
        fem=ej.MeshCfg(
            positions=q,
            triangles=[(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
            tets=[(0, 1, 2, 3)],
            mass=0.005,
            membrane=(0, 0, 0),
            bending=(0, 0),
        ),
        name="tet",
        planes={"ground": ej.PlaneCfg()},
    ).to_model()
