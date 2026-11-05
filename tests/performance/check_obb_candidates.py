"""Isolated discrete OBB leaf-filter feasibility on captured live swept queries."""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")
import numpy as np
import tilelang.language as T

from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def rotations():
    result = [np.eye(3)]
    # Paper's 13 hemisphere axes and eight signed 22.5-degree increments.
    axes = [
        a
        for a in itertools.product((-1, 0, 1), repeat=3)
        if any(a) and next(x for x in a if x) > 0
    ]
    for axis in axes:
        x = np.array(axis, float)
        x /= np.linalg.norm(x)
        cross = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
        for step in (-4, -3, -2, -1, 1, 2, 3, 4):
            angle = step * np.pi / 8
            result.append(
                np.cos(angle) * np.eye(3)
                + (1 - np.cos(angle)) * np.outer(x, x)
                + np.sin(angle) * cross
            )
    return np.asarray(result, np.float32)


def build_program(vertices, primitives, width, rotations):
    @T.prim_func
    def main(
        Q: T.Tensor((vertices, 3), "float32"),
        D: T.Tensor((vertices, 4), "float32"),
        Ids: T.Tensor((primitives, width), "int32"),
        R: T.Tensor((rotations, 3, 3), "float32"),
        Boxes: T.Tensor((primitives, 2, 3), "float32"),
        Choice: T.Tensor((primitives,), "int32"),
    ):
        with T.Kernel(T.ceildiv(primitives, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < primitives:
                    score = T.alloc_var("float32", init=T.infinity("float32"))
                    for rotation in T.serial(rotations):
                        lo = T.alloc_local((3,), "float32")
                        hi = T.alloc_local((3,), "float32")
                        for axis in T.unroll(3):
                            lo[axis] = T.infinity("float32")
                            hi[axis] = -T.infinity("float32")
                            norm = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                norm += T.abs(R[rotation, axis, k])
                            for h in T.unroll(width):
                                v = Ids[p, h]
                                start = T.alloc_var("float32", init=0)
                                end = T.alloc_var("float32", init=0)
                                for k in T.unroll(3):
                                    start += R[rotation, axis, k] * Q[v, k]
                                    end += R[rotation, axis, k] * (Q[v, k] + D[v, k])
                                lo[axis] = T.min(
                                    lo[axis], T.min(start, end) - norm * D[v, 3]
                                )
                                hi[axis] = T.max(
                                    hi[axis], T.max(start, end) + norm * D[v, 3]
                                )
                        area = (
                            (hi[0] - lo[0]) * (hi[1] - lo[1])
                            + (hi[0] - lo[0]) * (hi[2] - lo[2])
                            + (hi[1] - lo[1]) * (hi[2] - lo[2])
                        )
                        if area < score:
                            score = area
                            Choice[p] = rotation
                            for axis in T.unroll(3):
                                Boxes[p, 0, axis] = lo[axis]
                                Boxes[p, 1, axis] = hi[axis]

    return main


def filter_program(vertices, primitives, width, queries, rotations):
    @T.prim_func
    def main(
        Q: T.Tensor((vertices, 3), "float32"),
        D: T.Tensor((vertices, 4), "float32"),
        Ids: T.Tensor((primitives, width), "int32"),
        R: T.Tensor((rotations, 3, 3), "float32"),
        Boxes: T.Tensor((primitives, 2, 3), "float32"),
        Choice: T.Tensor((primitives,), "int32"),
        Pairs: T.Tensor((queries, 2), "int32"),
        Keep: T.Tensor((queries,), "int32"),
        radius: T.float32,
    ):
        with T.Kernel(T.ceildiv(queries, 128), threads=128) as block:
            for lane in T.Parallel(128):
                p = block * 128 + lane
                if p < queries:
                    left, right = Pairs[p, 0], Pairs[p, 1]
                    rotation = Choice[right]
                    live = T.alloc_var("int32", init=1)
                    for axis in T.unroll(3):
                        lo = T.alloc_var("float32", init=T.infinity("float32"))
                        hi = T.alloc_var("float32", init=-T.infinity("float32"))
                        norm = T.alloc_var("float32", init=0)
                        for k in T.unroll(3):
                            norm += T.abs(R[rotation, axis, k])
                        for h in T.unroll(1 if width == 3 else 2):
                            v = left if width == 3 else Ids[left, h]
                            start = T.alloc_var("float32", init=0)
                            end = T.alloc_var("float32", init=0)
                            for k in T.unroll(3):
                                start += R[rotation, axis, k] * Q[v, k]
                                end += R[rotation, axis, k] * (Q[v, k] + D[v, k])
                            lo = T.min(lo, T.min(start, end) - norm * D[v, 3])
                            hi = T.max(hi, T.max(start, end) + norm * D[v, 3])
                        pad = radius * norm + 4e-6 * T.max(
                            1, T.max(T.abs(lo), T.abs(hi))
                        )
                        if (
                            lo > Boxes[right, 1, axis] + pad
                            or hi < Boxes[right, 0, axis] - pad
                        ):
                            live = 0
                    Keep[p] = live

    return main


def elapsed(call):
    graph = gpu.Graph()
    with graph.capture():
        for _ in range(100):
            call()
    for _ in range(3):
        graph.replay()
    gpu.synchronize()
    values = []
    for _ in range(5):
        start = time.perf_counter()
        graph.replay()
        gpu.synchronize()
        values.append((time.perf_counter() - start) * 10)
    return float(np.median(values))


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("capture", type=Path)
    ap.add_argument("--kind", type=int, choices=[0, 1], required=True)
    ap.add_argument("--profile", action="store_true")
    a = ap.parse_args()
    x = np.load(a.capture)
    integers = x["AllI"][0]
    Q = x["AllQ"][0]
    D = x["Delta"][0]
    pairs = x["pairs"].copy()
    tree = x["AllTree"][0]
    width = 3 if a.kind == 0 else 2
    total = (len(tree) + 1) // 2
    start = integers[
        Field.surface_tri_indices if a.kind == 0 else Field.surface_edge_indices
    ]
    ids = integers[start : start + total * (3 if a.kind == 0 else 4)].reshape(total, -1)
    if a.kind:
        ids = ids[:, 2:]
        pairs = tree[pairs, 3]
    assert D.shape[1] == 4 and not x["predict"]
    R = rotations()
    radius = float(x["Physical"][0, 1] + 2 * x["slack"])
    args = [gpu.tensor(v.copy()) for v in [Q, D, ids, R]]
    boxes = gpu.empty((len(ids), 2, 3))
    choice = gpu.empty(len(ids), dtype=gpu.int32)
    keep = gpu.empty(len(pairs), dtype=gpu.int32)
    build = jit(build_program)(len(Q), len(ids), width, len(R))
    filter_ = jit(filter_program)(len(Q), len(ids), width, len(pairs), len(R))
    inputs = (*args, boxes, choice)
    pair_data = gpu.tensor(pairs)
    build(*inputs)
    filter_(*inputs, pair_data, keep, radius)
    chosen = choice.numpy()
    actual = keep.numpy().astype(bool)
    # Independent FP64 motion-envelope oracle, including every candidate.
    rotations_chosen = R[chosen[pairs[:, 1]]].astype(float)

    def projected(vertices):
        q = Q[vertices].astype(float)
        d = D[vertices].astype(float)
        lo = np.einsum("pij,phj->phi", rotations_chosen, q)
        hi = np.einsum("pij,phj->phi", rotations_chosen, q + d[:, :, :3])
        pad = d[:, :, 3, None] * abs(rotations_chosen).sum(2)[:, None, :]
        return (np.minimum(lo, hi) - pad).min(1), (np.maximum(lo, hi) + pad).max(1)

    left = pairs[:, :1] if a.kind == 0 else ids[pairs[:, 0]]
    lo, hi = projected(left)
    rlo, rhi = projected(ids[pairs[:, 1]])
    pad = radius * abs(rotations_chosen).sum(2) + 4e-6 * np.maximum(
        1, np.maximum(abs(lo), abs(hi))
    )
    oracle = np.all((lo <= rhi + pad) & (hi >= rlo - pad), axis=1)
    assert np.all(actual[oracle]), "OBB rejected an overlapping swept projection"
    build_ms = elapsed(lambda: build(*inputs))
    filter_ms = elapsed(lambda: filter_(*inputs, pair_data, keep, radius))
    # Refit AABB from exactly the same envelopes: separate orientation gains
    # from merely tightening retained/grown bounds.
    identity = gpu.tensor(R[:1].copy())
    aabb_build = jit(build_program)(len(Q), len(ids), width, 1)
    aabb_filter = jit(filter_program)(len(Q), len(ids), width, len(pairs), 1)
    aabb_inputs = (*args[:3], identity, boxes, choice)
    aabb_build(*aabb_inputs)
    aabb_filter(*aabb_inputs, pair_data, keep, radius)
    aabb_count = int(keep.numpy().sum())
    aabb_build_ms = elapsed(lambda: aabb_build(*aabb_inputs))
    aabb_filter_ms = elapsed(lambda: aabb_filter(*aabb_inputs, pair_data, keep, radius))
    if a.profile:
        gpu.synchronize()
        gpu.profiler(True)
        for label, call in (
            ("obb/build", lambda: build(*inputs)),
            ("obb/filter", lambda: filter_(*inputs, pair_data, keep, radius)),
            ("aabb/build", lambda: aabb_build(*aabb_inputs)),
            ("aabb/filter", lambda: aabb_filter(*aabb_inputs, pair_data, keep, radius)),
        ):
            with gpu.trace(label):
                call()
        gpu.synchronize()
        gpu.profiler(False)
    result = dict(
        capture=str(a.capture),
        kind=a.kind,
        candidates=len(pairs),
        refit_aabb_retained=aabb_count,
        reduction_vs_refit_aabb=float(1 - actual.sum() / aabb_count)
        if aabb_count
        else 0,
        aabb_build_ms=aabb_build_ms,
        aabb_filter_ms=aabb_filter_ms,
        retained=int(actual.sum()),
        rejected=int((~actual).sum()),
        reduction=float(1 - actual.mean()),
        build_ms=build_ms,
        filter_ms=filter_ms,
        combined_ms=build_ms + filter_ms,
        additional_bytes=len(ids) * 28 + R.nbytes,
        oracle_false_rejections=int(np.sum(oracle & ~actual)),
        scope="GPU discrete leaf OBB filter on existing AABB output; exhaustive rotation selection; not full DOBB-BVH traversal",
    )
    a.capture.with_suffix(".obb-profile.json" if a.profile else ".obb.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
