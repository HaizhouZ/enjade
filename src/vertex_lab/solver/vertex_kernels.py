"""Native CuTe kernels for vertex completion."""
from __future__ import annotations
from typing import Optional
import cutlass
from cutlass import cute
from cutlass.utils import SmemAllocator
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.fields import ShapeField as S
from vertex_lab.common.math import dot, nextafter
from vertex_lab.common.views import local_arrays, view
from vertex_lab.contact import response
from vertex_lab.contact.response import warmstart_force, plane_boundary
from vertex_lab.contact.geometry import plane_sample, transform_point
from vertex_lab.model.body import _update_point
from vertex_lab.model.affine import _update_affine
from vertex_lab.model.data import BodyPhase

@cute.jit
def _predict_axis(world, vertex, axis, *, arg_integration_displacement: cute.Tensor, arg_integration_force: cute.Tensor, arg_integration_gravity: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_target: cute.Tensor, arg_integration_velocity: cute.Tensor):
    I, F = arg_integration_integers, arg_integration_scalars
    dt = cutlass.Float32(F[world, cutlass.Int32(I[world, Field.dt])])
    position = cutlass.Float32(arg_integration_positions[world, vertex, axis])
    F[world, cutlass.Int32(I[world, Field.old_q]) + vertex * 3 + axis] = position
    F[world, cutlass.Int32(I[world, Field.reference]) + vertex * 3 + axis] = position
    value = cutlass.Float32(arg_integration_target[world, vertex, axis])
    mass = cutlass.Float32(F[world, cutlass.Int32(I[world, Field.particle_mass]) + vertex])
    if cutlass.Int32(I[world, cutlass.Int32(I[world, Field.particle_flags]) + vertex]) & 1 != 0 and mass > 0:
        value = (
            position
            + dt * cutlass.Float32(arg_integration_velocity[world, vertex, axis])
            + dt
            * dt
            * (cutlass.Float32(arg_integration_gravity[world, axis]) + cutlass.Float32(arg_integration_force[world, vertex, axis]) / mass)
        )
    F[world, cutlass.Int32(I[world, Field.inertia]) + vertex * 3 + axis] = value
    arg_integration_displacement[world, vertex, axis] = value - position



@cute.jit
def _complete_plane(layout, prediction, position, vertex, world, live_planes, pose, prior, *, arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_plane_active: cute.Tensor, arg_plane_depth: cute.Tensor, arg_plane_previous_normals: cute.Tensor, arg_plane_recovered: cute.Tensor, arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor):
    I, F = (arg_integration_integers, arg_integration_scalars)
    Pose = pose
    Prior = prior
    if cutlass.const_expr(Pose is not None):
        assert Prior is not None
    planes = cute.size(arg_plane_table, mode=[1])
    live_planes[0] = 0
    eligible = cutlass.Boolean(cutlass.Int32(layout[Field.collision_vertex_mask]) == 0
        or cutlass.Int32(I[world, cutlass.Int32(layout[Field.collision_vertex_mask]) + vertex]) != 0)
    shape = cutlass.Int32(-1)
    if cutlass.const_expr(Pose is not None):
        meta = cutlass.Int32(I[world, Field.shape_geometry])
        shape = cutlass.Int32(I[world, cutlass.Int32(I[world, meta + S.plane_map]) + 2 * vertex])
        eligible = (eligible if shape == -1 else shape >= 0)
    if eligible:
        for plane in cutlass.range(planes):
            st = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
            was_active = cutlass.Int32(arg_plane_active[plane, vertex, world])
            for k in cutlass.range_constexpr(4):
                st[k] = cutlass.Float32(arg_plane_state[plane, vertex, k, world])
            body = cutlass.Int32(-1)
            point, previous, local = local_arrays(3)
            for k in cutlass.range_constexpr(3):
                point[k] = cutlass.Float32(position[k])
                previous[k] = cutlass.Float32(F[world, cutlass.Int32(layout[Field.old_q]) + 3 * vertex + k])
            if cutlass.const_expr(Pose is not None):
                if shape >= 0:
                    body = cutlass.Int32(I[world, cutlass.Int32(layout[Field.vertex_body]) + vertex])
                    if cutlass.Float32(arg_plane_state[plane, vertex, 7, world]) > 0:
                        for k in cutlass.range_constexpr(3):
                            local[k] = cutlass.Float32(arg_plane_state[plane, vertex, 4 + k, world])
                        transform_point(Pose, world, body, local, point)
                        transform_point(Prior, world, body, local, previous)
            if not prediction:
                table, active, depth_history = (
                    arg_plane_table,
                    arg_plane_active,
                    arg_plane_depth,
                )
                if vertex == 0:
                    for k in cutlass.range_constexpr(3):
                        arg_plane_previous_normals[world, plane, k] = cutlass.Float32(table[
                            world, plane, k
                        ])
                if cutlass.Int32(active[plane, vertex, world]) != 0:
                    dual_normal, lam = local_arrays(2)
                    for k in cutlass.range_constexpr(3):
                        dual_normal[k] = cutlass.Float32(table[world, plane, k])
                        lam[k] = cutlass.Float32(st[k])
                    penetration = (plane_boundary(table, world, plane, vertex, layout[Field.soft_vertex_count]) + cutlass.Float32(F[world, cutlass.Int32(layout[Field.collision_thickness]) + vertex])) - dot(dual_normal, point)
                    # Penalty growth never supplies the force written to history.
                    if dot(lam, dual_normal) + cutlass.Float32(st[3]) * penetration > 0:
                        st[3] += cutlass.Float32(table[world, plane, 11]) * max(penetration, 0.0)
                    for k in cutlass.range_constexpr(3):
                        st[k] = cutlass.Float32(arg_plane_recovered[plane, vertex, k, world])
                        if not abs(cutlass.Float32(st[k])) < cutlass.Float32(float("inf")):
                            cute.arch.atomic_or(arg_integration_status.iterator + (world) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
                    if not abs(cutlass.Float32(st[3])) < cutlass.Float32(float("inf")):
                        cute.arch.atomic_or(arg_integration_status.iterator + (world) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
            sample_live = cutlass.Boolean(eligible)
            if cutlass.const_expr(Pose is not None):
                if shape >= 0:
                    ii = view(I, (cute.size(I, mode=[1]),), offset=world * cute.get(I.stride, mode=[0]), dtype=cutlass.Int32)
                    ff = view(F, (cute.size(F, mode=[1]),), offset=world * cute.get(F.stride, mode=[0]))
                    normal = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                    available = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                    for k in cutlass.range_constexpr(3):
                        normal[k] = cutlass.Float32(arg_plane_table[world, plane, k])
                    plane_sample(ii, ff, Pose, world, vertex, normal, local, available)
                    sample_live = cutlass.Int32(available[0]) > 0
                    arg_plane_state[plane, vertex, 7, world] = cutlass.Float32(available[0])
                    if sample_live:
                        for k in cutlass.range_constexpr(3):
                            arg_plane_state[plane, vertex, 4 + k, world] = cutlass.Float32(local[k])
                        transform_point(Pose, world, body, local, point)
                        transform_point(Prior, world, body, local, previous)
            table, active, depth_history = (
                arg_plane_table,
                arg_plane_active,
                arg_plane_depth,
            )
            thickness = cutlass.Float32(F[world, cutlass.Int32(layout[Field.collision_thickness]) + vertex])
            boundary = plane_boundary(table, world, plane, vertex, layout[Field.soft_vertex_count]) + thickness
            admission = cutlass.Float32(0.)
            if cutlass.const_expr(response.CLOTH_FB):
                dist = -boundary
                if vertex >= layout[Field.soft_vertex_count]:
                    admission = cutlass.Float32(0.0005)
            else:
                # A resting point can round one FP32 spacing outside the plane.
                dist = -nextafter(boundary, cutlass.Float32(float("inf")))
            for k in cutlass.range_constexpr(3):
                current_position = cutlass.Float32(point[k]) if Pose is not None else cutlass.Float32(position[k])
                dist += cutlass.Float32(table[world, plane, k]) * current_position
            contact_eligible = (
                cutlass.Int32(layout[Field.collision_vertex_mask]) == 0
                or cutlass.Int32(I[world, cutlass.Int32(layout[Field.collision_vertex_mask]) + vertex]) != 0
            )
            if cutlass.const_expr(Pose is not None):
                contact_eligible = sample_live
            live = (
                contact_eligible
                and (
                    cutlass.Int32(I[world, cutlass.Int32(layout[Field.particle_flags]) + vertex]) & 1 != 0
                    or (
                        cutlass.Int32(layout[Field.body_count]) > 0
                        and vertex >= cutlass.Int32(layout[Field.soft_vertex_count])
                    )
                )
                and (dist <= admission or (not prediction and was_active != 0))
            )
            if live:
                live_planes[0] += 1
                old, refresh_normal = local_arrays(2)
                for k in cutlass.range_constexpr(3):
                    old[k] = (cutlass.Float32(table[world, plane, 4 + k]) if prediction != 0 else cutlass.Float32(table[world, plane, k]))
                    refresh_normal[k] = cutlass.Float32(table[world, plane, k])
                stiff = warmstart_force(
                    st,
                    old,
                    refresh_normal,
                    cutlass.Int32(active[plane, vertex, world]) != 0,
                    prediction == 1,
                    (
                        cutlass.Float32(table[world, plane, 8]),
                        cutlass.Float32(table[world, plane, 10]),
                        cutlass.Float32(table[world, plane, 12]),
                        cutlass.Float32(table[world, plane, 13]),
                    ),
                    st,
                    cutlass.Int32(layout[Field.preserve_contact_force]) != 0,
                )
                st[3] = stiff
                depth_history[plane, vertex, world] = 0.0
                active[plane, vertex, world] = 1
            else:
                active[plane, vertex, world] = 0
            if (
                not prediction
                and was_active != 0
                or cutlass.Int32(arg_plane_active[plane, vertex, world]) != 0
            ):
                for k in cutlass.range_constexpr(4):
                    arg_plane_state[plane, vertex, k, world] = cutlass.Float32(st[k])



@cute.jit
def _update_block(with_bodies: cutlass.Constexpr, mode: cutlass.Constexpr, world, job, retain_trial=cutlass.Boolean(False), *, arg_body_data_committed: Optional[cute.Tensor], arg_body_data_prior: Optional[cute.Tensor], arg_body_data_anchor: Optional[cute.Tensor], arg_body_data_trial: Optional[cute.Tensor], arg_body_data_target: Optional[cute.Tensor], arg_body_data_inertia: Optional[cute.Tensor], arg_body_data_velocity: Optional[cute.Tensor], arg_body_data_force: Optional[cute.Tensor], arg_body_data_params: Optional[cute.Tensor], arg_body_data_rdot: Optional[cute.Tensor], arg_body_data_mode: Optional[cute.Tensor], arg_body_data_factor: Optional[cute.Tensor], arg_body_data_motion: Optional[cute.Tensor], arg_body_data_parameters: Optional[cute.Tensor], arg_body_data_basis: Optional[cute.Tensor], arg_body_assembly_displacement: Optional[cute.Tensor], arg_body_assembly_diagnostic: Optional[cute.Tensor], arg_integration_integers: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_gravity: cute.Tensor):
    if cutlass.const_expr(with_bodies != 0):
        assert arg_body_data_committed is not None
        assert arg_body_data_prior is not None
        assert arg_body_data_anchor is not None
        assert arg_body_data_trial is not None
        assert arg_body_data_target is not None
        assert arg_body_data_inertia is not None
        assert arg_body_data_velocity is not None
        assert arg_body_data_force is not None
        assert arg_body_data_mode is not None
        assert arg_body_data_factor is not None
        assert arg_body_data_motion is not None
        assert arg_body_assembly_displacement is not None
        assert arg_body_assembly_diagnostic is not None
        for lane in cutlass.range(cute.arch.thread_idx()[0], 128, cute.arch.block_dim()[0]):
            body = job * 128 + lane
            if body < cute.size(arg_body_data_mode, mode=[0]):
                if cutlass.const_expr(with_bodies == 12):
                    assert arg_body_data_parameters is not None and arg_body_data_basis is not None
                    _update_affine(mode, world, body, arg_body_data_committed, arg_body_data_prior, arg_body_data_anchor, arg_body_data_trial, arg_body_data_target, arg_body_data_velocity, arg_body_data_inertia, arg_body_data_force, arg_body_data_parameters, arg_body_data_mode, arg_body_data_basis, arg_body_data_factor, arg_body_data_motion, arg_integration_integers, arg_integration_scalars, arg_integration_status, arg_integration_gravity, arg_body_assembly_displacement, arg_body_assembly_diagnostic, retain_trial)
                else:
                    assert arg_body_data_params is not None and arg_body_data_rdot is not None
                    _update_point(mode, body, world, arg_body_data_committed, arg_body_data_prior, arg_body_data_anchor, arg_body_data_trial, arg_body_data_target, arg_body_data_inertia, arg_body_data_velocity, arg_body_data_force, arg_body_data_params, arg_body_data_rdot, arg_body_data_mode, arg_body_data_factor, arg_body_data_motion, arg_integration_integers, arg_integration_scalars, arg_integration_status, arg_integration_gravity, arg_body_assembly_displacement, arg_body_assembly_diagnostic, retain_trial)

@cute.kernel
def _health(tile: cutlass.Constexpr, arg_integration_positions: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_velocity: cute.Tensor):
    vertices = cute.size(arg_integration_positions, mode=[1])
    block = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    for lane in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        vertex = block * tile + lane
        if vertex < vertices:
            for axis in cutlass.range_constexpr(3):
                if not abs(cutlass.Float32(arg_integration_positions[world, vertex, axis])) < cutlass.Float32(float("inf")) or not abs(
                    cutlass.Float32(arg_integration_velocity[world, vertex, axis])
                ) < cutlass.Float32(float("inf")):
                    cute.arch.atomic_or(arg_integration_status.iterator + (world) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))




@variants((256,))
@cute.jit
def health(
    tile: cutlass.Constexpr,
    arg_integration_positions: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_velocity: cute.Tensor,
    stream: cuda.CUstream,
):
    _health(tile, arg_integration_positions, arg_integration_status, arg_integration_velocity).launch(grid=[cute.ceil_div(cute.size(arg_integration_positions, mode=[1]), tile), cute.size(arg_integration_positions, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _vertex_complete(prediction: cutlass.Constexpr, tile: cutlass.Constexpr, analytic: cutlass.Constexpr, with_bodies: cutlass.Constexpr, arg_body_assembly_diagnostic: Optional[cute.Tensor], arg_body_assembly_displacement: Optional[cute.Tensor], arg_body_data_anchor: Optional[cute.Tensor], arg_body_data_basis: Optional[cute.Tensor], arg_body_data_committed: Optional[cute.Tensor], arg_body_data_factor: Optional[cute.Tensor], arg_body_data_force: Optional[cute.Tensor], arg_body_data_inertia: Optional[cute.Tensor], arg_body_data_mode: Optional[cute.Tensor], arg_body_data_motion: Optional[cute.Tensor], arg_body_data_parameters: Optional[cute.Tensor], arg_body_data_params: Optional[cute.Tensor], arg_body_data_prior: Optional[cute.Tensor], arg_body_data_rdot: Optional[cute.Tensor], arg_body_data_target: Optional[cute.Tensor], arg_body_data_trial: Optional[cute.Tensor], arg_body_data_velocity: Optional[cute.Tensor], arg_cursor: cute.Tensor, arg_degrees: cute.Tensor, arg_integration_aligned: cute.Tensor, arg_integration_anchor: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_gravity: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_local_error: cute.Tensor, arg_plane_active: cute.Tensor, arg_plane_counts: cute.Tensor, arg_plane_depth: cute.Tensor, arg_plane_previous_normals: cute.Tensor, arg_plane_recovered: cute.Tensor, arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor):
    if cutlass.const_expr(with_bodies != 0):
        assert arg_body_data_trial is not None and arg_body_data_prior is not None
    error_ptr = arg_local_error.iterator
    assert isinstance(error_ptr, cute.Pointer)
    n = cute.size(arg_integration_positions, mode=[1])
    ni = cute.size(arg_integration_integers, mode=[1])
    jobs = cute.ceil_div(cute.size(arg_body_data_trial, mode=[1]), 128) if with_bodies and not prediction else 0
    layout = view(arg_integration_integers, (ni,), dtype=cutlass.Int32)
    task = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    if with_bodies and task < jobs:
        _update_block(with_bodies, BodyPhase.MOTION.value,
            world,
            task, arg_body_assembly_diagnostic=arg_body_assembly_diagnostic, arg_body_assembly_displacement=arg_body_assembly_displacement, arg_body_data_anchor=arg_body_data_anchor, arg_body_data_basis=arg_body_data_basis, arg_body_data_committed=arg_body_data_committed, arg_body_data_factor=arg_body_data_factor, arg_body_data_force=arg_body_data_force, arg_body_data_inertia=arg_body_data_inertia, arg_body_data_mode=arg_body_data_mode, arg_body_data_motion=arg_body_data_motion, arg_body_data_parameters=arg_body_data_parameters, arg_body_data_params=arg_body_data_params, arg_body_data_prior=arg_body_data_prior, arg_body_data_rdot=arg_body_data_rdot, arg_body_data_target=arg_body_data_target, arg_body_data_trial=arg_body_data_trial, arg_body_data_velocity=arg_body_data_velocity, arg_integration_gravity=arg_integration_gravity, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_status=arg_integration_status)
    else:
        bx = task - jobs
        plane_totals = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((tile, 1), order=(1, 0)))
        plane_sum = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_ordered_layout((1,), order=(0,)))
        for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
            vertex = bx * tile + j
            plane_totals[j, 0] = 0
            if vertex < n:
                if vertex == 0 and cutlass.Int32(arg_local_error[0]) != 0:
                    cute.arch.atomic_or(arg_integration_status.iterator + (world) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
                position = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                encoded = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
                if prediction and cutlass.Int32(arg_integration_status[world, 2]) == 0:
                    scale = cutlass.Float32(arg_integration_factors[world, vertex])
                    for k in cutlass.range_constexpr(3):
                        position[k] = cute.math.fma(
                            cutlass.Float32(arg_integration_displacement[
                                world, vertex, k
                            ]),
                            scale,
                            cutlass.Float32(arg_integration_scalars[
                                world, cutlass.Int32(layout[Field.reference]) + vertex * 3 + k
                            ]),
                        )
                    for k in cutlass.range_constexpr(3):
                        arg_integration_positions[world, vertex, k] = (
                            cutlass.Float32(position[k])
                        )
                        encoded[k] = cutlass.Float32(position[k])
                        if (cutlass.Float32(encoded[k])).bitcast(cutlass.Uint32) & cutlass.Uint32(
                            2139095040
                        ) == cutlass.Uint32(2139095040):
                            cute.arch.atomic_max(error_ptr, cutlass.Int32(1))
                            cute.arch.atomic_or(arg_integration_status.iterator + (world) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
                    encoded[3] = cutlass.Float32(0)
                    for k in cutlass.range_constexpr(4):
                        arg_integration_aligned[vertex, world, k] = (
                            cutlass.Float32(encoded[k])
                        )
                else:
                    for k in cutlass.range_constexpr(3):
                        position[k] = cutlass.Float32(arg_integration_positions[
                            world, vertex, k
                        ])
                arg_integration_factors[world, vertex] = 1.0
                live_planes = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
                _complete_plane(layout,
                    prediction,
                    position,
                    vertex,
                    world,
                    live_planes,
                    arg_body_data_trial
                    if analytic and with_bodies
                    else None,
                    arg_body_data_prior
                    if analytic and with_bodies
                    else None, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_status=arg_integration_status, arg_plane_active=arg_plane_active, arg_plane_depth=arg_plane_depth, arg_plane_previous_normals=arg_plane_previous_normals, arg_plane_recovered=arg_plane_recovered, arg_plane_state=arg_plane_state, arg_plane_table=arg_plane_table)
                plane_totals[j, 0] = cutlass.Int32(live_planes[0])
                for k in cutlass.range_constexpr(3):
                    if not prediction:
                        accepted = cutlass.Float32(arg_integration_anchor[
                            world, vertex, k
                        ])
                        arg_integration_positions[world, vertex, k] = (
                            accepted
                        )
                        arg_integration_scalars[
                            world, cutlass.Int32(layout[Field.reference]) + vertex * 3 + k
                        ] = accepted
                        arg_integration_displacement[
                            world, vertex, k
                        ] = cutlass.Float32(position[k]) - accepted
                        if (accepted).bitcast(cutlass.Uint32) & cutlass.Uint32(
                            2139095040
                        ) == cutlass.Uint32(2139095040):
                            cute.arch.atomic_or(arg_integration_status.iterator + (world) * cute.get(arg_integration_status.stride, mode=[0]) + (2) * cute.get(arg_integration_status.stride, mode=[1]), cutlass.Int32(2))
                    else:
                        arg_integration_scalars[
                            world, cutlass.Int32(layout[Field.reference]) + vertex * 3 + k
                        ] = cutlass.Float32(position[k])
                        arg_integration_displacement[
                            world, vertex, k
                        ] = 0.0
                arg_degrees[world, vertex] = 0
                arg_cursor[world, vertex] = 0
                if vertex == 0:
                    arg_degrees[world, n] = 0
        cute.arch.sync_threads()
        _reduce_stride = (tile) // 2
        while _reduce_stride > 0:
            _reduce_lane = cute.arch.thread_idx()[0]
            if _reduce_lane < _reduce_stride:
                plane_totals[_reduce_lane, 0] = cutlass.Int32(plane_totals[_reduce_lane, 0]) + cutlass.Int32(plane_totals[_reduce_lane + _reduce_stride, 0])
            cute.arch.sync_threads()
            _reduce_stride //= 2
        if cute.arch.thread_idx()[0] == 0:
            plane_sum[0] = cutlass.Int32(plane_totals[0, 0])
        cute.arch.sync_threads()
        for once in cutlass.range(cute.arch.thread_idx()[0], 1, cute.arch.block_dim()[0]):
            if cutlass.Int32(plane_sum[0]) != 0:
                cute.arch.atomic_add(arg_plane_counts.iterator + (world) * cute.get(arg_plane_counts.stride, mode=[0]), cutlass.Int32(plane_sum[0]))



@variants((True, 128, False, 0), (True, 128, False, 1), (True, 128, False, 12), (True, 128, True, 0), (True, 128, True, 1), (True, 128, True, 12), (False, 128, False, 0), (False, 128, False, 1), (False, 128, False, 12), (False, 128, True, 0), (False, 128, True, 1), (False, 128, True, 12), (2, 128, False, 0), (2, 128, False, 1), (2, 128, False, 12), (2, 128, True, 0), (2, 128, True, 1), (2, 128, True, 12))
@cute.jit
def vertex_complete(
    prediction: cutlass.Constexpr,
    tile: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    with_bodies: cutlass.Constexpr,
    arg_body_assembly_diagnostic: Optional[cute.Tensor],
    arg_body_assembly_displacement: Optional[cute.Tensor],
    arg_body_data_anchor: Optional[cute.Tensor],
    arg_body_data_basis: Optional[cute.Tensor],
    arg_body_data_committed: Optional[cute.Tensor],
    arg_body_data_factor: Optional[cute.Tensor],
    arg_body_data_force: Optional[cute.Tensor],
    arg_body_data_inertia: Optional[cute.Tensor],
    arg_body_data_mode: Optional[cute.Tensor],
    arg_body_data_motion: Optional[cute.Tensor],
    arg_body_data_parameters: Optional[cute.Tensor],
    arg_body_data_params: Optional[cute.Tensor],
    arg_body_data_prior: Optional[cute.Tensor],
    arg_body_data_rdot: Optional[cute.Tensor],
    arg_body_data_target: Optional[cute.Tensor],
    arg_body_data_trial: Optional[cute.Tensor],
    arg_body_data_velocity: Optional[cute.Tensor],
    arg_cursor: cute.Tensor,
    arg_degrees: cute.Tensor,
    arg_integration_aligned: cute.Tensor,
    arg_integration_anchor: cute.Tensor,
    arg_integration_displacement: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_integration_gravity: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_local_error: cute.Tensor,
    arg_plane_active: cute.Tensor,
    arg_plane_counts: cute.Tensor,
    arg_plane_depth: cute.Tensor,
    arg_plane_previous_normals: cute.Tensor,
    arg_plane_recovered: cute.Tensor,
    arg_plane_state: cute.Tensor,
    arg_plane_table: cute.Tensor,
    stream: cuda.CUstream,
):
    if cutlass.const_expr(with_bodies != 0):
        assert arg_body_data_trial is not None
    _vertex_complete(prediction, tile, analytic, with_bodies, arg_body_assembly_diagnostic, arg_body_assembly_displacement, arg_body_data_anchor, arg_body_data_basis, arg_body_data_committed, arg_body_data_factor, arg_body_data_force, arg_body_data_inertia, arg_body_data_mode, arg_body_data_motion, arg_body_data_parameters, arg_body_data_params, arg_body_data_prior, arg_body_data_rdot, arg_body_data_target, arg_body_data_trial, arg_body_data_velocity, arg_cursor, arg_degrees, arg_integration_aligned, arg_integration_anchor, arg_integration_displacement, arg_integration_factors, arg_integration_gravity, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_status, arg_local_error, arg_plane_active, arg_plane_counts, arg_plane_depth, arg_plane_previous_normals, arg_plane_recovered, arg_plane_state, arg_plane_table).launch(grid=[cute.ceil_div(cute.size(arg_integration_positions, mode=[1]), tile) + (cute.ceil_div(cute.size(arg_body_data_trial, mode=[1]), 128) if cutlass.const_expr(with_bodies != 0 and not prediction) else 0), cute.size(arg_integration_positions, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@cute.kernel
def _predict_planes(tile: cutlass.Constexpr, with_bodies: cutlass.Constexpr, arg_body_assembly_diagnostic: Optional[cute.Tensor], arg_body_assembly_displacement: Optional[cute.Tensor], arg_body_data_anchor: Optional[cute.Tensor], arg_body_data_basis: Optional[cute.Tensor], arg_body_data_committed: Optional[cute.Tensor], arg_body_data_factor: Optional[cute.Tensor], arg_body_data_force: Optional[cute.Tensor], arg_body_data_inertia: Optional[cute.Tensor], arg_body_data_mode: Optional[cute.Tensor], arg_body_data_motion: Optional[cute.Tensor], arg_body_data_parameters: Optional[cute.Tensor], arg_body_data_params: Optional[cute.Tensor], arg_body_data_prior: Optional[cute.Tensor], arg_body_data_rdot: Optional[cute.Tensor], arg_body_data_target: Optional[cute.Tensor], arg_body_data_trial: Optional[cute.Tensor], arg_body_data_velocity: Optional[cute.Tensor], arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_force: cute.Tensor, arg_integration_gravity: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor, arg_integration_target: cute.Tensor, arg_integration_velocity: cute.Tensor, arg_plane_counts: cute.Tensor, arg_plane_table: cute.Tensor, swept: cutlass.Boolean, retain_trial: cutlass.Boolean):
    if cutlass.const_expr(with_bodies != 0):
        assert arg_body_data_trial is not None and arg_body_data_prior is not None
    n = cute.size(arg_integration_positions, mode=[1])
    ni = cute.size(arg_integration_integers, mode=[1])
    jobs = cute.ceil_div(cute.size(arg_body_data_trial, mode=[1]), 128) if with_bodies else 0
    layout = view(arg_integration_integers, (ni,), dtype=cutlass.Int32)
    task = cute.arch.block_idx()[0]
    world = cute.arch.block_idx()[1]
    if with_bodies and task < jobs:
        _update_block(with_bodies, BodyPhase.BEGIN.value,
            world,
            task,
            retain_trial, arg_body_assembly_diagnostic=arg_body_assembly_diagnostic, arg_body_assembly_displacement=arg_body_assembly_displacement, arg_body_data_anchor=arg_body_data_anchor, arg_body_data_basis=arg_body_data_basis, arg_body_data_committed=arg_body_data_committed, arg_body_data_factor=arg_body_data_factor, arg_body_data_force=arg_body_data_force, arg_body_data_inertia=arg_body_data_inertia, arg_body_data_mode=arg_body_data_mode, arg_body_data_motion=arg_body_data_motion, arg_body_data_parameters=arg_body_data_parameters, arg_body_data_params=arg_body_data_params, arg_body_data_prior=arg_body_data_prior, arg_body_data_rdot=arg_body_data_rdot, arg_body_data_target=arg_body_data_target, arg_body_data_trial=arg_body_data_trial, arg_body_data_velocity=arg_body_data_velocity, arg_integration_gravity=arg_integration_gravity, arg_integration_integers=arg_integration_integers, arg_integration_scalars=arg_integration_scalars, arg_integration_status=arg_integration_status)
    else:
        bx = task - jobs
        for j in cutlass.range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
            v = bx * tile + j
            if v < n:
                arg_integration_factors[world, v] = 1.0
                for k in cutlass.range_constexpr(3):
                    _predict_axis(world, v, k, arg_integration_displacement=arg_integration_displacement, arg_integration_force=arg_integration_force, arg_integration_gravity=arg_integration_gravity, arg_integration_integers=arg_integration_integers, arg_integration_positions=arg_integration_positions, arg_integration_scalars=arg_integration_scalars, arg_integration_target=arg_integration_target, arg_integration_velocity=arg_integration_velocity)
                point = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
                for axis in cutlass.range_constexpr(3):
                    point[axis] = cutlass.Float32(arg_integration_positions[world, v, axis])
                I, F = arg_integration_integers, arg_integration_scalars
                Table, Counts = (
                    arg_plane_table,
                    arg_plane_counts,
                )
                planes = cute.size(Table, mode=[1])
                if (
                    cutlass.Int32(layout[Field.collision_vertex_mask]) == 0
                    or cutlass.Int32(I[world, cutlass.Int32(layout[Field.collision_vertex_mask]) + v]) != 0
                ):
                    for plane in cutlass.range(planes):
                        dist = cutlass.Float32(-cutlass.Float32(Table[world, plane, 7]))
                        future = cutlass.Float32(-cutlass.Float32(Table[world, plane, 7]))
                        c0 = cutlass.Float32((plane_boundary(Table, world, plane, v, layout[Field.soft_vertex_count]) + cutlass.Float32(F[world, cutlass.Int32(layout[Field.collision_thickness]) + v])))
                        for k in cutlass.range_constexpr(3):
                            coord = (cutlass.Float32(F[world, cutlass.Int32(layout[Field.old_q]) + 3 * v + k]) if cutlass.Float32(Table[world, plane, 15]) != 0 else cutlass.Float32(point[k]))
                            dist += cutlass.Float32(Table[world, plane, k]) * coord
                            future += (
                                cutlass.Float32(Table[world, plane, k])
                                * cutlass.Float32(F[world, cutlass.Int32(layout[Field.inertia]) + 3 * v + k])
                            )
                            c0 -= (
                                cutlass.Float32(Table[world, plane, k])
                                * cutlass.Float32(F[world, cutlass.Int32(layout[Field.old_q]) + 3 * v + k])
                            )
                        if cutlass.Float32(Table[world, plane, 15]) != 0:
                            future = dist
                        live = (
                            cutlass.Int32(I[world, cutlass.Int32(layout[Field.particle_flags]) + v]) & 1 != 0
                            and min(
                                dist, (future if swept != 0 else dist)
                            )
                            < cutlass.Float32(Table[world, plane, 14])
                        )
                        if live:
                            cute.arch.atomic_add(Counts.iterator + (world) * cute.get(Counts.stride, mode=[0]), 1)




@variants((256, 0), (256, 1), (256, 12))
@cute.jit
def predict_planes(
    tile: cutlass.Constexpr,
    with_bodies: cutlass.Constexpr,
    arg_body_assembly_diagnostic: Optional[cute.Tensor],
    arg_body_assembly_displacement: Optional[cute.Tensor],
    arg_body_data_anchor: Optional[cute.Tensor],
    arg_body_data_basis: Optional[cute.Tensor],
    arg_body_data_committed: Optional[cute.Tensor],
    arg_body_data_factor: Optional[cute.Tensor],
    arg_body_data_force: Optional[cute.Tensor],
    arg_body_data_inertia: Optional[cute.Tensor],
    arg_body_data_mode: Optional[cute.Tensor],
    arg_body_data_motion: Optional[cute.Tensor],
    arg_body_data_parameters: Optional[cute.Tensor],
    arg_body_data_params: Optional[cute.Tensor],
    arg_body_data_prior: Optional[cute.Tensor],
    arg_body_data_rdot: Optional[cute.Tensor],
    arg_body_data_target: Optional[cute.Tensor],
    arg_body_data_trial: Optional[cute.Tensor],
    arg_body_data_velocity: Optional[cute.Tensor],
    arg_integration_displacement: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_integration_force: cute.Tensor,
    arg_integration_gravity: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_target: cute.Tensor,
    arg_integration_velocity: cute.Tensor,
    arg_plane_counts: cute.Tensor,
    arg_plane_table: cute.Tensor,
    swept: cutlass.Boolean,
    retain_trial: cutlass.Boolean,
    stream: cuda.CUstream,
):
    if cutlass.const_expr(with_bodies != 0):
        assert arg_body_data_trial is not None
    _predict_planes(tile, with_bodies, arg_body_assembly_diagnostic, arg_body_assembly_displacement, arg_body_data_anchor, arg_body_data_basis, arg_body_data_committed, arg_body_data_factor, arg_body_data_force, arg_body_data_inertia, arg_body_data_mode, arg_body_data_motion, arg_body_data_parameters, arg_body_data_params, arg_body_data_prior, arg_body_data_rdot, arg_body_data_target, arg_body_data_trial, arg_body_data_velocity, arg_integration_displacement, arg_integration_factors, arg_integration_force, arg_integration_gravity, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_status, arg_integration_target, arg_integration_velocity, arg_plane_counts, arg_plane_table, swept, retain_trial).launch(grid=[cute.ceil_div(cute.size(arg_integration_positions, mode=[1]), tile) + (cute.ceil_div(cute.size(arg_body_data_trial, mode=[1]), 128) if cutlass.const_expr(with_bodies != 0) else 0), cute.size(arg_integration_positions, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

def aot_exports():
    for function in (health, vertex_complete, predict_planes):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "solver_vertex_" + function.__name__ + "_" + suffix


def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    layouts = {'arg_integration_positions': (3, 'f'), 'arg_integration_velocity': (3, 'f'), 'arg_integration_status': (2, 'i'), 'arg_integration_integers': (2, 'i'), 'arg_integration_scalars': (2, 'f'), 'arg_integration_target': (3, 'f'), 'arg_integration_force': (3, 'f'), 'arg_integration_gravity': (2, 'f'), 'arg_integration_displacement': (3, 'f'), 'arg_integration_factors': (2, 'f'), 'arg_integration_aligned': (3, 'f'), 'arg_integration_anchor': (3, 'f'), 'arg_plane_table': (3, 'f'), 'arg_plane_active': (3, 'i'), 'arg_plane_state': (4, 'f'), 'arg_plane_depth': (3, 'f'), 'arg_plane_recovered': (4, 'f'), 'arg_plane_previous_normals': (3, 'f'), 'arg_plane_counts': (1, 'i'), 'arg_local_error': (1, 'i'), 'arg_degrees': (2, 'i'), 'arg_cursor': (2, 'i'), 'arg_body_assembly_displacement': (3, 'f'), 'arg_body_assembly_diagnostic': (2, 'i'), 'arg_body_data_committed': (3, 'f'), 'arg_body_data_prior': (3, 'f'), 'arg_body_data_anchor': (3, 'f'), 'arg_body_data_trial': (3, 'f'), 'arg_body_data_target': (3, 'f'), 'arg_body_data_inertia': (3, 'f'), 'arg_body_data_velocity': (3, 'f'), 'arg_body_data_force': (3, 'f'), 'arg_body_data_params': (3, 'f'), 'arg_body_data_rdot': (4, 'f'), 'arg_body_data_mode': (1, 'i'), 'arg_body_data_factor': (2, 'f'), 'arg_body_data_motion': (3, 'f'), 'arg_body_data_parameters': (3, 'f'), 'arg_body_data_basis': (4, 'f')}
    mode = choices[3] if function is vertex_complete else choices[1] if function is predict_planes else 0
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            needed = mode != 0 and (mode == 12 if name in ("arg_body_data_parameters", "arg_body_data_basis") else mode == 1 if name in ("arg_body_data_params", "arg_body_data_rdot") else True)
            if not needed:
                values.append(None)
                continue
            annotation, = (member for member in members if member is not type(None))
        if annotation is cute.Tensor:
            rank, kind = layouts[name]
            values.append(cute.runtime.make_fake_tensor(cutlass.Int32 if kind == "i" else cutlass.Float32, tuple(cute.sym_int32() for _ in range(rank)), (*[cute.sym_int64() for _ in range(rank - 1)], 1)))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            values.append(annotation(0))
    return tuple(values)
