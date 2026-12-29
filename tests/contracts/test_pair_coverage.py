"""Cross-domain VT/EE completeness against independent double-precision geometry."""

from collections.abc import Mapping
from itertools import combinations

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st
from solver_helpers import box

from enjade import Simulation, SimulationCfg, SolverSettings
from enjade.common.fields import Field

from .scenes import groups, mixed


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def point_segment(p, a, b):
    d = b - a
    t = np.clip(dot(p - a, d) / dot(d, d), 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * d, axis=1)


def distance(kind, p, a, b, c):
    # The minimum lies on a boundary or at the unconstrained plane/line projection.
    u, v = (a - p, c - b) if kind else (b - a, c - a)
    r = b - p if kind else p - a
    n = np.cross(u, v)
    det = dot(n, n)
    s, t = dot(np.cross(r, v), n), dot(np.cross(u, r), n)
    if kind:
        t = -t
        inside = (s <= det) & (t <= det)
        boundary = [point_segment(x, y, z) for x, y, z in ((p, b, c), (a, b, c), (b, p, a), (c, p, a))]
    else:
        inside = s + t <= det
        boundary = [point_segment(p, x, y) for x, y in ((a, b), (b, c), (c, a))]
    interior = inside & (s >= 0) & (t >= 0) & (det > 0)
    h = np.full(len(p), np.inf)
    h[interior] = np.abs(dot(r, n)[interior]) / np.sqrt(det[interior])
    return np.minimum.reduce([h, *boundary])


def key(kind, p, a, b, c):
    if kind:
        return ("EE", *sorted((tuple(sorted((p, a))), tuple(sorted((b, c))))))
    return ("VT", p, tuple(sorted((a, b, c))))


def required(q, step, margin, faces, edges, left, right):
    expected = set()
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
            gap = np.maximum(lo.min(1)[:, None] - hi.max(1), hi.min(1) - lo.max(1)[:, None])
            i, j = np.nonzero((gap < margin).all(2))
            ids = np.column_stack((a[i], b[j]))
            dist = distance(kind, *y[ids].transpose(1, 0, 2))
            expected.update(key(kind, *row) for row in ids[dist < margin - 1e-7].tolist())
    return expected


def observed(dat, faces, edges):
    search = dat.search_data
    vt, ee = search.Sizes.numpy()[0].tolist()
    queue = search.Queue.numpy()[0]
    assert 0 <= vt and 0 <= ee and vt + ee <= len(queue)
    broad = {key(0, v, *faces[f].tolist()) for v, f in queue[:vt].tolist()}
    broad.update(key(1, *edges[a].tolist(), *edges[b].tolist()) for a, b in queue[len(queue) - ee :].tolist())
    count, _, error = dat.integration.status.numpy()[0]
    assert not error and 0 <= count <= search.capacity
    packed = dat.candidates.I.numpy()[0]
    start = packed[Field.dat_candidates]
    rows = packed[start : start + 5 * count].reshape(-1, 5)
    return {"search": broad, "DAT": {key(*row) for row in rows.tolist()}}


@settings(max_examples=4, deadline=None, print_blob=True)
@given(
    angle=st.floats(-np.pi, np.pi),
    travel=st.floats(0.002, 0.006),
    reserve=st.booleans(),
    hit=st.sampled_from((0.5, 1.0)),
)
@example(angle=0.0, travel=0.0, reserve=False, hit=1.0)
@example(angle=0.4, travel=0.004, reserve=True, hit=0.5)
def test_pair_coverage(angle, travel, reserve, hit):
    scene = mixed()
    scene.fluids = {}
    scene.obstacles = (box(mode="static"),)
    names = {name for group in groups(scene).values() if isinstance(group, Mapping) for name in group}
    sim = Simulation(scene, cfg=SimulationCfg(dt=0.002, solver=SolverSettings(hybrid_dat_coordinates="unit")))
    if reserve:
        from enjade.model.fem_topology import reserve_fem
        reserve_fem(sim, 0)
    model = sim.world.model
    (solver,) = sim._solvers
    solver._prepare_frame()
    dat = solver.dat
    state = dat.integration
    q = state.positions.numpy()[0]
    faces = model.surface_triangles.numpy()
    edges = model.surface_edges.numpy()[:, 2:]
    # Keep the packed IDs for queue lookup. Only active edges enter the reference.
    live = edges[edges[:, 0] != edges[:, 1]]
    # Derive the edge set from triangle connectivity so missing GPU edges cannot hide.
    sides = np.vstack([faces[:, [i, (i + 1) % 3]] for i in range(3)])
    np.testing.assert_array_equal(
        np.unique(np.sort(sides, axis=1), axis=0), np.unique(np.sort(live, axis=1), axis=0)
    )
    assert set(model.assets) == names
    domains = {k: np.arange(len(q))[model.material_slice(k)] for k in sorted(set(model.assets.values()))}
    if model.fem_spares:
        domains["fem"] = domains["fem"][:-model.fem_spares]
    domains["body"] = np.arange(model.soft_vertex_count, len(q))
    margin = model.contact.packed(2 * model.max_collision_thickness, model.units_per_meter)[1]
    c, s = np.cos(angle), np.sin(angle)
    assert all(len(ids) for ids in domains.values())
    for (a, left), (b, right) in combinations(domains.items(), 2):
        x = q.copy()
        x[left, :2] = x[left, :2] @ [[c, -s], [s, c]]
        top, bottom = left[x[left, 2].argmax()], right[x[right, 2].argmin()]
        x[left] += x[bottom] - x[top] - [0, 0, travel + margin / 2]
        step = np.zeros_like(x)
        step[left, 2] = travel / hit
        expected = required(x.astype(float), step.astype(float), margin, faces, live, left, right)
        assert {k[0] for k in expected} == {"VT", "EE"}, (a, b)
        state.positions[0].copy_(x)
        state.displacement[0].copy_(step)
        dat.search_chord(True)
        for stage, actual in observed(dat, faces, edges).items():
            missing = expected - actual
            assert not missing, (a, b, stage, len(missing), min(missing))
