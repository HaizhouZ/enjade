# ruff: noqa: E402, E741
"""Replay the actual rigid grasp locking primitives through geometry production."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np
from cutlass import cute
import cuda.bindings.driver as cuda

from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as rt
from vertex_lab.common.fields import Field


def main():
    root = Path(tempfile.mkdtemp(prefix="vertex-separating-plane-"))
    cases = json.loads(
        (Path(__file__).parent / "fixtures/dat-lock-primitives.json").read_text()
    )["cases"]
    data = dict(
        positions=np.array([c["points"] for c in cases], np.float32).reshape(-1, 3),
        pairs=np.column_stack(
            [
                np.array([c["kind"] for c in cases]),
                np.arange(4 * len(cases)).reshape(-1, 4),
            ]
        ).astype(np.int32),
        geom=np.array([c["old_normal"] for c in cases], np.float32),
    )
    count = len(data["pairs"])
    n = len(data["positions"])
    tri_start = 128
    edge_start = tri_start + 3 * count
    body_start = edge_start + 8 * count
    candidate_start = body_start + n
    I = np.zeros(candidate_start + 5 * count, np.int32)
    I[Field.vertex_count] = n
    I[Field.body_count] = n
    I[Field.vertex_body] = body_start
    I[body_start:body_start+n] = np.arange(n, dtype=np.int32)
    I[Field.surface_tri_indices] = tri_start
    I[Field.surface_edge_indices] = edge_start
    I[Field.dat_candidates] = candidate_start
    I[Field.reference] = 0
    I[Field.collision_thickness] = 3 * n
    I[Field.dat_gamma] = 4 * n
    I[Field.length_scale] = 4 * n + 1
    I[Field.dat_eps] = 4 * n + 2
    queue_items = []
    for row, (kind, a, b, c, d) in enumerate(data["pairs"]):
        if kind == 0:
            I[tri_start + 3 * row:tri_start + 3 * row + 3] = (b, c, d)
            queue_items.append((int(kind), int(a), row))
        else:
            I[edge_start + 8 * row:edge_start + 8 * row + 8] = (-1, -1, a, b, -1, -1, c, d)
            queue_items.append((int(kind), 2 * row, 2 * row + 1))
    F = np.r_[data["positions"].ravel(), np.zeros(n, np.float32), np.float32(.85), np.float32(1), np.float32(1e-6)].astype(np.float32)
    integers, scalars = rt.tensor(I[None]), rt.tensor(F[None])
    positions = rt.tensor(data["positions"][None])
    anchor = rt.zeros((1, n, 12))
    curve = rt.zeros((1, n, 5))
    motion = rt.zeros((1, n, 12))
    displacement = rt.zeros((1, n, 3))
    factors = rt.ones((1, n))
    keys = rt.zeros((1, count, 2), dtype="int32")
    settings = rt.zeros((1, 2))
    settings[:, 1] = 1e3
    geometry = rt.zeros((1, count, 10))
    coefficients = rt.zeros((1, count, 8))
    status = rt.zeros((1, 3), dtype="int32")
    active = rt.zeros((1, count), dtype="int32")
    active_count = rt.zeros((1,), dtype="int32")
    previous, next_ = rt.zeros((1, 2*n)), rt.ones((1, 2*n))
    queue = rt.zeros((1, 1, 2), dtype="int32")
    sizes = rt.zeros((1, 2), dtype="int32")
    search_motion = rt.zeros((1, n))
    scan = programs().contact.dat_refine.scan_geometry
    for kind, left, right in queue_items:
        sizes.zero_()
        sizes[:, kind] = 1
        queue[:, 0, :] = np.array([[left, right]], np.int32)
        scan(kind, False)(
            cute.runtime.from_dlpack(anchor).mark_layout_dynamic(leading_dim=anchor.ndim - 1),
            cute.runtime.from_dlpack(curve).mark_layout_dynamic(leading_dim=curve.ndim - 1),
            cute.runtime.from_dlpack(motion).mark_layout_dynamic(leading_dim=motion.ndim - 1),
            cute.runtime.from_dlpack(active).mark_layout_dynamic(leading_dim=active.ndim - 1),
            cute.runtime.from_dlpack(active_count).mark_layout_dynamic(leading_dim=active_count.ndim - 1),
            cute.runtime.from_dlpack(coefficients).mark_layout_dynamic(leading_dim=coefficients.ndim - 1),
            cute.runtime.from_dlpack(geometry).mark_layout_dynamic(leading_dim=geometry.ndim - 1),
            cute.runtime.from_dlpack(integers).mark_layout_dynamic(leading_dim=integers.ndim - 1),
            cute.runtime.from_dlpack(displacement).mark_layout_dynamic(leading_dim=displacement.ndim - 1),
            cute.runtime.from_dlpack(factors).mark_layout_dynamic(leading_dim=factors.ndim - 1),
            cute.runtime.from_dlpack(keys).mark_layout_dynamic(leading_dim=keys.ndim - 1),
            cute.runtime.from_dlpack(positions).mark_layout_dynamic(leading_dim=positions.ndim - 1),
            cute.runtime.from_dlpack(scalars).mark_layout_dynamic(leading_dim=scalars.ndim - 1),
            cute.runtime.from_dlpack(settings).mark_layout_dynamic(leading_dim=settings.ndim - 1),
            cute.runtime.from_dlpack(status).mark_layout_dynamic(leading_dim=status.ndim - 1),
            cute.runtime.from_dlpack(next_).mark_layout_dynamic(leading_dim=next_.ndim - 1),
            cute.runtime.from_dlpack(previous).mark_layout_dynamic(leading_dim=previous.ndim - 1),
            cute.runtime.from_dlpack(queue).mark_layout_dynamic(leading_dim=queue.ndim - 1),
            cute.runtime.from_dlpack(sizes).mark_layout_dynamic(leading_dim=sizes.ndim - 1),
            cute.runtime.from_dlpack(search_motion).mark_layout_dynamic(leading_dim=search_motion.ndim - 1),
            0, cuda.CUstream(rt.current_stream().cuda_stream),
        )
    assert not status.numpy()[:, 2].any(), status.numpy()
    assert status.numpy()[0, 0] == count
    geom = geometry.numpy()[0]
    positions = np.array([c["points"] for c in cases], np.float32).reshape(-1, 3)
    pair_indices = np.column_stack((np.array([c["kind"] for c in cases]), np.arange(4 * count).reshape(-1, 4))).astype(np.int32)
    xyz = positions[pair_indices[:, 1:]].astype(float)
    front = np.where(
        data["pairs"][:, 0, None] == 0,
        np.arange(4)[None, :] == 0,
        np.arange(4)[None, :] < 2,
    )

    def gap(normals):
        p = np.sum(normals[:, None, :] * xyz, axis=2)
        return np.min(np.where(front, p, np.inf), axis=1) - np.max(
            np.where(~front, p, -np.inf), axis=1
        )

    old = gap(data["geom"][:, :3].astype(float))
    new = gap(geom[:, :3].astype(float))
    assert np.sum(old < -1e-7) > 0
    assert np.all(new[geom[:, 9] == 0] >= 0), new.min()
    result = dict(
        status="pass",
        candidates=count,
        old_invalid_planes=int(np.sum(old < 0)),
        new_invalid_planes=int(np.sum(new < 0)),
        old_min_gap=float(old.min()),
        new_min_gap=float(new.min()),
    )
    (root / "separating-plane.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
