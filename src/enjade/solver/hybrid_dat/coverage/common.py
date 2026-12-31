"""Affine bounds common to vertex and segment coverage."""

from cutlass.cute import Float, Integer
from kCuteDSL.core import GMemRead, GMemReadWrite, GMemWrite, common_kernel
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, I32, CuteTensorLike

from enjade.backend.aot.backend.common import set_conditional
from enjade.backend.device.components import StatusFlags
from enjade.core.fields.spec import Field
from enjade.core.geometry.distance.common import vertex_extent
from enjade.core.geometry.features.components import ShapeStateData
from enjade.solver.hybrid_dat.coverage.spec import PublishSpec


@common_kernel
@cute.jit
def affine_sweep(
    state: ShapeStateData, world: Integer, body: int | Integer, shape: int | Integer
) -> tuple[Float, Float]:
    assert state.motion is not None and state.radii is not None
    # The capsule axis already follows A. Bound the transformed ball by
    # sqrt(||A^T A||_inf) * radius and the displacement of every material
    # point by ||delta A||_F * its maximum distance from the body origin.
    stretch2 = cutlass.Float32(0)
    motion2 = cutlass.Float32(0)
    for i in cutlass.range_constexpr(3):
        row = cutlass.Float32(0)
        for j in cutlass.range_constexpr(3):
            entry = cutlass.Float32(0)
            for k in cutlass.range_constexpr(3):
                entry += state.pose.load(
                    (world, body, 3 + 3 * i + k)
                ) * state.pose.load((world, body, 3 + 3 * j + k))
            row += abs(entry)
            delta = state.motion.load((world, body, 3 + 3 * i + j))
            motion2 += delta * delta
        stretch2 = max(stretch2, row)
    return cute.math.sqrt(stretch2), state.radii.load(shape) * cute.math.sqrt(motion2)


@common_kernel
@cute.jit
def proxy_motion(
    I: CuteTensorLike, vertex: Integer, length: float | Float, stretch: float | Float
) -> float | Float:
    # local_pair_radius adds the rest extent. Include any expansion of
    # the offset from the proxy to the shape under the affine map.
    return length + max(0.0, stretch - 1.0) * vertex_extent(
        GMemRead(I, alignment_bytes=4), vertex
    )


@common_kernel
@cute.jit
def publish_coverage(
    world: int | Integer,
    tid: int | Integer,
    any_changed: int | Integer,
    forced: int | Integer,
    arg_data_Counts: GMemWrite[I32],
    arg_data_DependencyMask: GMemWrite[I32],
    arg_data_control: GMemReadWrite[I32],
    arg_data_saved_settings: GMemReadWrite[F32],
    arg_data_vertex_dirty: GMemReadWrite[I32],
    arg_history_control: GMemReadWrite[I32],
    arg_integration_integers: GMemReadWrite[I32],
    arg_integration_settings: GMemRead[F32],
    arg_integration_status: GMemWrite[I32],
    force: int | Integer,
    prepared: int | Integer,
    arg_data_query_sizes: GMemWrite[I32] | None,
    arg_data_rebuild_stats: GMemReadWrite[I32] | None,
    arg_data_State: GMemReadWrite[I32] | None,
    arg_data_Sizes: GMemReadWrite[I32] | None,
    page_limit: int | Integer,
    handle: int | Integer,
    segments: bool,
    flags: StatusFlags[PublishSpec],
    arg_data_vertex_dirty_extent1: int | Integer,
    arg_data_counts_extent1: int | Integer,
) -> None:
    if tid < 14 and forced != 0:
        arg_data_saved_settings.store(
            arg_integration_settings.load((world, tid)), (world, tid)
        )
    if tid == 0:
        if cutlass.const_expr(arg_data_rebuild_stats is not None):
            assert (
                arg_data_query_sizes is not None and arg_data_rebuild_stats is not None
            )
            if any_changed == 0:
                arg_data_query_sizes.store(0, world)
            arg_data_rebuild_stats.store(
                arg_data_rebuild_stats.load((world, any_changed)) + 1,
                (world, any_changed),
            )
            if cutlass.const_expr(segments):
                arg_data_control.store(force, (world, 6))
            route = any_changed
            if (segments or page_limit > 0) and any_changed == 0:
                assert arg_data_Sizes is not None and arg_data_State is not None
                arg_data_Sizes.store(0, (world, 0))
                arg_data_Sizes.store(0, (world, 1))
                live = arg_data_State.load((world, 2 if segments else 1))
                if live > page_limit:
                    route = cutlass.Int32(2)
                    arg_data_rebuild_stats.store(
                        arg_data_rebuild_stats.load((world, 2)) + 1, (world, 2)
                    )
            if handle != 0:
                set_conditional(cutlass.Uint64(handle), cutlass.Uint32(route))
        arg_data_control.store(any_changed, (world, 0))
        if segments and force != 0 and (any_changed != 0):
            forced = cutlass.Int32(1)
        arg_data_control.store(forced, (world, 5))
        if any_changed != 0:
            arg_data_control.store(
                0 if forced != 0 else cutlass.Int32(arg_data_control.load((world, 1))),
                (world, 4),
            )
            arg_data_control.store(0, (world, 1))
            arg_data_control.store(1, (world, 2))
            arg_data_control.store(
                1 if force != 0 else arg_data_control.load((world, 3)) + 1, (world, 3)
            )
    if any_changed != 0:
        vertices = arg_data_vertex_dirty_extent1
        for bucket in cutlass.range(tid, 1024, cute.arch.block_dim()[0]):
            dirty = cutlass.Int32(0)
            for v in cutlass.range(
                cute.ceil_div(bucket * vertices, 1024),
                cute.ceil_div((bucket + 1) * vertices, 1024),
            ):
                dirty |= arg_data_vertex_dirty.load((world, v))
            bits = cutlass.Uint32(cute.arch.vote_ballot_sync(dirty != 0))
            if tid % 32 == 0:
                arg_data_DependencyMask.store(
                    cutlass.Int32(bits), (world, bucket // 32)
                )
        for g in cutlass.range(tid, arg_data_counts_extent1, cute.arch.block_dim()[0]):
            arg_data_Counts.store(0, (world, g))
    if tid == 0 and prepared != 0:
        arg_integration_status.store(0, (world, 0))
        arg_integration_status.store(0, (world, 1))
        if cutlass.Int32(arg_history_control.load((world, 0))) < 2147483647:
            arg_history_control.store(
                cutlass.Int32(arg_history_control.load((world, 0))) + 1, (world, 0)
            )
        else:
            flags.set(world, cutlass.Int32(2))
        arg_history_control.store(0, (world, 2))
        arg_history_control.store(0, (world, 3))
        arg_integration_integers.store(0, (world, Field.dat_vertex_count))
