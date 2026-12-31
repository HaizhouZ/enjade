"""Build the standalone native compliance fixture alongside the unit tests."""

import sys
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from kCuteDSL.core import GMemRead

from enjade.core.fields.spec import Field
from enjade.core.fields.spec import ShapeField as S
from enjade.core.geometry.distance.common import pair_distance
from enjade.core.geometry.features.common import feature_ids
from enjade.core.geometry.features.components import (
    PackedShapeIntegers,
    PackedShapeScalars,
    ShapeStateData,
)
from enjade.core.geometry.features.spec import ShapeTableSpec
from enjade.core.geometry.queries.common import canonical_distance
from enjade.interactions.contact.evaluation_ops.common import normal_compliance


@cute.kernel
def _distance(
    I: cute.Tensor,
    F: cute.Tensor,
    pose: cute.Tensor,
    points: cute.Tensor,
    queries: cute.Tensor,
    result: cute.Tensor,
    status: cute.Tensor,
    normal: cute.Tensor,
):
    w = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
    if w < cute.size(queries, mode=[0]):
        state = ShapeStateData.from_packed(
            GMemRead(I, alignment_bytes=4),
            GMemRead(F, alignment_bytes=4),
            GMemRead(pose, alignment_bytes=4),
            cute.size(pose, mode=[2]),
            positions=GMemRead(points, alignment_bytes=4),
        )
        ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
        for i in cutlass.range_constexpr(4):
            ids[i] = queries[w, i + 1]
        a, b = queries[w, 0], queries[w, 1]
        if cute.size(queries, mode=[1]) == 5:
            pair_distance(state, result, status, w, 0, a, b, normal, ids)
        else:
            packed = cute.make_tensor(
                I.iterator,
                cute.make_layout((1, cute.size(I)), stride=(cute.size(I), 1)),
            )
            key = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Int32)
            weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            shapes = I[I[Field.contact_features] + 2]
            key[0], key[1] = shapes + a, queries[w, 5] if b < 0 else shapes + b
            feature_ids(
                0,
                key[0],
                key[1],
                ids,
                analytic=True,
                source_integers=GMemRead(packed, alignment_bytes=4),
            )
            canonical_distance(
                state,
                result,
                status,
                w,
                a,
                b,
                normal,
                (GMemRead(packed, alignment_bytes=4), 0, key, ids, weights),
            )
            for h in cutlass.range_constexpr(2):
                status[w, 0, 2 + h] = key[h]
            for h in cutlass.range_constexpr(4):
                status[w, 0, 4 + h] = ids[h]
                result[w, 0, 7 + h] = weights[h]


@cute.jit
def distance_probe(
    I: cute.Tensor,
    F: cute.Tensor,
    pose: cute.Tensor,
    points: cute.Tensor,
    queries: cute.Tensor,
    result: cute.Tensor,
    status: cute.Tensor,
    normal: cute.Tensor,
    stream: cuda.CUstream,
):
    _distance(I, F, pose, points, queries, result, status, normal).launch(
        grid=[cute.ceil_div(cute.size(queries, mode=[0]), 32), 1, 1],
        block=[32, 1, 1],
        stream=stream,
    )


@cute.kernel
def _box_probe(
    pose: cute.Tensor,
    shapes: cute.Tensor,
    data: cute.Tensor,
    points: cute.Tensor,
    faces: cute.Tensor,
    result: cute.Tensor,
    status: cute.Tensor,
    normal: cute.Tensor,
):
    w = cute.arch.block_idx()[0]
    if cute.arch.thread_idx()[0] == 0:
        shape_flat = cute.make_tensor(
            shapes.iterator,
            cute.make_layout((cute.size(shapes, mode=[0]) * shapes.stride[0],)),
        )
        data_flat = cute.make_tensor(
            data.iterator,
            cute.make_layout((cute.size(data, mode=[0]) * data.stride[0],)),
        )
        face_flat = cute.make_tensor(
            faces.iterator,
            cute.make_layout((cute.size(faces, mode=[0]) * faces.stride[0],)),
        )
        state = ShapeStateData(
            GMemRead(pose, alignment_bytes=4),
            PackedShapeIntegers(
                ShapeTableSpec(S.shape_stride),
                GMemRead(shape_flat, alignment_bytes=4),
                cutlass.Int32(0),
                shapes.stride[0],
            ),
            PackedShapeScalars(
                ShapeTableSpec(S.data_stride),
                GMemRead(data_flat, alignment_bytes=4),
                cutlass.Int32(0),
                data.stride[0],
            ),
            cute.size(pose, mode=[2]),
            cute.size(faces, mode=[0]),
            positions=GMemRead(points, alignment_bytes=4),
            triangles=PackedShapeIntegers(
                ShapeTableSpec(3),
                GMemRead(face_flat, alignment_bytes=4),
                cutlass.Int32(0),
                faces.stride[0],
            ),
        )
        pair_distance(state, result, status, w, 0, 0, -1, normal)


@cute.jit
def box_probe(
    pose: cute.Tensor,
    shapes: cute.Tensor,
    data: cute.Tensor,
    points: cute.Tensor,
    faces: cute.Tensor,
    result: cute.Tensor,
    status: cute.Tensor,
    normal: cute.Tensor,
    stream: cuda.CUstream,
):
    _box_probe(pose, shapes, data, points, faces, result, status, normal).launch(
        grid=[cute.size(pose, mode=[0]), 1, 1], block=[32, 1, 1], stream=stream
    )


@cute.kernel
def _probe(
    dofs: cutlass.Constexpr,
    I: cute.Tensor,
    Bulk: cute.Tensor,
    Pose: cute.Tensor,
    Basis: cute.Tensor,
    Trial: cute.Tensor,
    IDs: cute.Tensor,
    X: cute.Tensor,
    Out: cute.Tensor,
):
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    for lane in cutlass.range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        row = block * 32 + lane
        if row < cute.size(IDs, mode=[0]):
            ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
            weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
            points = cute.make_rmem_tensor(
                cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32
            )
            material = cute.make_rmem_tensor(
                cute.make_ordered_layout((4, 3), order=(1, 0)), cutlass.Float32
            )
            for c in cutlass.range_constexpr(4):
                ids[c], weights[c] = IDs[row, c], X[row, c]
                for k in cutlass.range_constexpr(3):
                    points[c, k] = X[row, 7 + 3 * c + k]
                    material[c, k] = X[row, 19 + 3 * c + k]
            for k in cutlass.range_constexpr(3):
                normal[k] = X[row, 4 + k]
            Out[world, row] = normal_compliance(
                world,
                ids,
                weights,
                normal,
                points,
                material,
                dofs,
                arg_assembly_data_bulk_diagonal=GMemRead(Bulk, alignment_bytes=4),
                arg_body_basis=GMemRead(Basis, alignment_bytes=4),
                arg_body_trial=GMemRead(Pose, alignment_bytes=4),
                arg_integration_integers=GMemRead(I, alignment_bytes=4),
                arg_integration_trial=GMemRead(Trial, alignment_bytes=4),
                trial_extent1=cute.size(Trial, mode=[1]),
            )


@cute.jit
def _launch_probe(
    dofs: cutlass.Constexpr,
    I: cute.Tensor,
    Bulk: cute.Tensor,
    Pose: cute.Tensor,
    Basis: cute.Tensor,
    Trial: cute.Tensor,
    IDs: cute.Tensor,
    X: cute.Tensor,
    Out: cute.Tensor,
    stream: cuda.CUstream,
):
    _probe(dofs, I, Bulk, Pose, Basis, Trial, IDs, X, Out).launch(
        grid=[cute.ceil_div(cute.size(IDs, mode=[0]), 32), cute.size(I, mode=[0]), 1],
        block=[32, 1, 1],
        stream=stream,
    )


from kCuteDSL.core import GMemReadWrite
from enjade.solver.assembly.bsr.numeric.kernel import arena_release, arena_take


@cute.kernel
def main(
    Tree: cute.Tensor,
    Requests: cute.Tensor,
    Results: cute.Tensor,
    pool: cutlass.Int32,
    unit: cutlass.Int32,
):
    if cute.arch.thread_idx()[0] == 0:
        result = cute.make_rmem_tensor(
            cute.make_ordered_layout((1,), order=(0,)), cutlass.Int32
        )
        for at in range(cute.size(Requests, mode=[0])):
            if Requests[at, 0] == 0:
                arena_take(GMemReadWrite(Tree,alignment_bytes=1), pool, unit, Requests[at, 1], result)
                Results[at] = result[0]
            else:
                arena_release(GMemReadWrite(Tree,alignment_bytes=1), pool, unit, Requests[at, 1], Requests[at, 2])
                Results[at] = -2


@cute.jit
def launch(
    tree: cute.Tensor,
    requests: cute.Tensor,
    results: cute.Tensor,
    pool: cutlass.Int32,
    unit: cutlass.Int32,
    stream: cuda.CUstream,
):
    main(tree, requests, results, pool, unit).launch(
        grid=[1, 1, 1], block=[32, 1, 1], stream=stream
    )


def tensor(dtype, rank):
    shape = tuple(cute.sym_int32() for _ in range(rank))
    strides = tuple(cute.sym_int64() for _ in range(rank - 1)) + (1,)
    return cute.runtime.make_fake_tensor(dtype, shape, strides)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(parents=True, exist_ok=True)
    i, f = cutlass.Int32, cutlass.Float32
    geometry = [
        tensor(t, n)
        for t, n in ((f, 3), (i, 2), (f, 2), (f, 3), (i, 2), (f, 3), (i, 3), (f, 3))
    ]
    cute.compile(
        box_probe,
        *geometry,
        cute.runtime.make_fake_stream(),
        options=f"--gpu-arch {sys.argv[2]} --opt-level 2",
    ).export_to_c(str(dest), "box_mesh")
    cute.compile(
        distance_probe,
        tensor(i, 1),
        tensor(f, 1),
        geometry[0],
        *geometry[3:],
        cute.runtime.make_fake_stream(),
        options=f"--gpu-arch {sys.argv[2]} --opt-level 2",
    ).export_to_c(str(dest), "shape_distance")
    args = [
        tensor(t, n)
        for t, n in ((i, 2), (f, 2), (f, 3), (f, 4), (f, 3), (i, 2), (f, 2), (f, 2))
    ]
    for dofs in (0, 6, 12):
        cute.compile(
            _launch_probe,
            dofs,
            *args,
            cute.runtime.make_fake_stream(),
            options=f"--gpu-arch {sys.argv[2]} --opt-level 2",
        ).export_to_c(str(dest), f"probe_{dofs}")
    cute.compile(
        launch,
        tensor(cutlass.Int8, 1),
        tensor(i, 2),
        tensor(i, 1),
        i(0),
        i(0),
        cute.runtime.make_fake_stream(),
        options=f"--gpu-arch {sys.argv[2]} --opt-level 2",
    ).export_to_c(str(dest), "row_arena")
