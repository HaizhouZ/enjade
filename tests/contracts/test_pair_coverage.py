"""Cross-domain VT/EE completeness against independent double-precision geometry."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from solver_helpers import box

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.backend import runtime as gpu
from enjade.core.fields.spec import Field

from .scenes import groups, mixed

if TYPE_CHECKING:
    from enjade.execution.runtime_dat import DATRefinementAlgo

type FloatArray = NDArray[np.float64]
type IndexArray = NDArray[np.int32] | NDArray[np.int64]
type PairKey = tuple[object, ...]


def dot(a: FloatArray, b: FloatArray) -> FloatArray:
    return np.einsum("ij,ij->i", a, b)


def point_segment(p: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    d = b - a
    t = np.clip(dot(p - a, d) / dot(d, d), 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * d, axis=1)


def distance(
    kind: int, p: FloatArray, a: FloatArray, b: FloatArray, c: FloatArray
) -> FloatArray:
    # The minimum lies on a boundary or at the unconstrained plane/line projection.
    u, v = (a - p, c - b) if kind else (b - a, c - a)
    r = b - p if kind else p - a
    n = np.cross(u, v)
    det = dot(n, n)
    s, t = dot(np.cross(r, v), n), dot(np.cross(u, r), n)
    if kind:
        t = -t
        inside = (s <= det) & (t <= det)
        boundary = [
            point_segment(x, y, z)
            for x, y, z in ((p, b, c), (a, b, c), (b, p, a), (c, p, a))
        ]
    else:
        inside = s + t <= det
        boundary = [point_segment(p, x, y) for x, y in ((a, b), (b, c), (c, a))]
    interior = inside & (s >= 0) & (t >= 0) & (det > 0)
    h = np.full(len(p), np.inf)
    h[interior] = np.abs(dot(r, n)[interior]) / np.sqrt(det[interior])
    return np.minimum.reduce([h, *boundary])


def key(kind: int, p: int, a: int, b: int, c: int) -> PairKey:
    if kind:
        return ("EE", *sorted((tuple(sorted((p, a))), tuple(sorted((b, c))))))
    return ("VT", p, tuple(sorted((a, b, c))))


def required(
    q: FloatArray,
    step: FloatArray,
    margin: float,
    faces: IndexArray,
    edges: IndexArray,
    left: IndexArray,
    right: IndexArray,
) -> set[PairKey]:
    expected: set[PairKey] = set()
    # Exhaust all inter-object features. Only pairs close at a sampled time
    # are mandatory. Extra conservative candidates are allowed.
    for kind, l, r in ((0, left, right), (0, right, left), (1, left, right)):
        a = edges[np.isin(edges[:, 0], l)] if kind else l[:, None]
        b = edges if kind else faces
        b = b[np.isin(b[:, 0], r)]
        for time in (0.0, 0.5, 1.0):
            y = q + time * step
            # Cartesian comparison of primitive boxes, independent of GPU BVH and bins.
            lo, hi = y[a], y[b]
            gap = np.maximum(
                lo.min(1)[:, None] - hi.max(1), hi.min(1) - lo.max(1)[:, None]
            )
            i, j = np.nonzero((gap < margin).all(2))
            ids = np.column_stack((a[i], b[j]))
            dist = distance(kind, *y[ids].transpose(1, 0, 2))
            expected.update(
                key(kind, *row) for row in ids[dist < margin - 1e-7].tolist()
            )
    return expected


def observed(
    dat: DATRefinementAlgo, faces: IndexArray, edges: IndexArray
) -> dict[str, set[PairKey]]:
    search = dat.search_data
    sizes = search.Sizes.numpy(expected=np.int32)[0]
    vt, ee = int(sizes[0]), int(sizes[1])
    queue = search.Queue.numpy(expected=np.int32)[0]
    assert 0 <= vt and 0 <= ee and vt + ee <= len(queue)
    broad: set[PairKey] = set()
    for vertex, face in queue[:vt]:
        triangle = faces[int(face) : int(face) + 1].reshape(3)
        broad.add(
            key(0, int(vertex), int(triangle[0]), int(triangle[1]), int(triangle[2]))
        )
    for a, b in queue[len(queue) - ee :]:
        left = edges[int(a) : int(a) + 1].reshape(2)
        right = edges[int(b) : int(b) + 1].reshape(2)
        broad.add(key(1, int(left[0]), int(left[1]), int(right[0]), int(right[1])))
    count, _, error = dat.integration.status.numpy(expected=np.int32)[0]
    assert not error and 0 <= count <= search.capacity
    packed = dat.candidates.I.numpy(expected=np.int32)[0]
    start = packed[Field.dat_candidates]
    rows = packed[start : start + 5 * count].reshape(-1, 5)
    return {"search": broad, "DAT": {key(*row) for row in rows.tolist()}}


@settings(max_examples=10, deadline=None, print_blob=True)
@given(
    angle=st.floats(-np.pi, np.pi),
    travel=st.floats(0.002, 0.006),
    hit=st.sampled_from((0.5, 1.0)),
)
@example(angle=0.0, travel=0.0, hit=1.0)
@example(angle=0.4, travel=0.004, hit=0.5)
def test_pair_coverage(angle: float, travel: float, hit: float):
    scene = mixed()
    scene.fluids = {}
    scene.obstacles = (box(mode="static"),)
    names = {
        name
        for group in groups(scene).values()
        if isinstance(group, Mapping)
        for name in group
    }
    sim = Simulation(
        scene,
        cfg=SimulationCfg(
            dt=0.002, solver=SolverSettings(hybrid_dat_coordinates="unit")
        ),
    )
    model = sim.world.model
    (solver,) = sim.execution.solvers
    solver.prepare_frame()
    dat = solver.dat
    state = dat.integration
    q = state.positions.numpy(expected=np.float32)[0]
    assert isinstance(model.surface_triangles, gpu.Tensor)
    assert isinstance(model.surface_edges, gpu.Tensor)
    faces = model.surface_triangles.numpy(expected=np.int32)
    edges = model.surface_edges.numpy(expected=np.int32)[:, 2:]
    # Keep the packed IDs for queue lookup. Only active edges enter the reference.
    live = edges[edges[:, 0] != edges[:, 1]]
    # Derive the edge set from triangle connectivity so missing GPU edges cannot hide.
    sides = np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    np.testing.assert_array_equal(
        np.unique(np.sort(sides, axis=1), axis=0),
        np.unique(np.sort(live, axis=1), axis=0),
    )
    assert model.assets is not None
    assert set(model.assets) == names
    domains = {
        k: np.arange(len(q))[model.material_slice(k)]
        for k in sorted(set(model.assets.values()))
    }
    domains["body"] = np.arange(model.soft_vertex_count, len(q))
    assert not np.isin(faces, domains["mpm"]).any()
    margin = model.contact.packed(
        2 * model.max_collision_thickness, model.units_per_meter
    )[1]
    c, s = np.cos(angle), np.sin(angle)
    assert all(len(ids) for ids in domains.values())
    for (a, left), (b, right) in combinations(domains.items(), 2):
        x = q.copy()
        x[left, :2] = x[left, :2] @ [[c, -s], [s, c]]
        top = left[int(np.argmax(x[left, 2]))]
        bottom = right[int(np.argmin(x[right, 2]))]
        x[left] += x[bottom] - x[top] - [0, 0, travel + margin / 2]
        step = np.zeros_like(x)
        step[left, 2] = travel / hit
        expected = required(
            x.astype(float), step.astype(float), margin, faces, live, left, right
        )
        kinds = {"VT"} if "mpm" in (a, b) else {"VT", "EE"}
        assert {k[0] for k in expected} == kinds, (a, b)
        state.positions[0].copy_(x)
        state.displacement[0].copy_(step)
        dat.search_chord(True)
        for stage, actual in observed(dat, faces, edges).items():
            missing = expected - actual
            assert not missing, (a, b, stage, len(missing), min(missing))
