"""Dual trial/anchor lifecycle around the PCG local solver."""

from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream

from enjade.aot.declarations import batched_kernel, kernel_exports, variants
from enjade.common.fields import Field
from enjade.common.views import view
from enjade.contact.contact_area import _finish_point
from enjade.model.affine import _update_affine
from enjade.model.body import _surface_point, _update_point
from enjade.model.body_math import curve_fraction
from enjade.model.data import SurfacePhase, TransitionPhase
from enjade.solver.vertex_kernels import _complete_plane


@cute.jit
def update_point(mode: cutlass.Constexpr, v, w, diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor, integration_displacement: cute.Tensor, integration_factors: cute.Tensor, integration_integers: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, integration_target: cute.Tensor, integration_trial: cute.Tensor, integration_velocity: cute.Tensor, plane_table: cute.Tensor):
    planes = cute.size(plane_table, mode=[1])
    layout = view(integration_integers, (cute.size(integration_integers, mode=[1]),), dtype=cutlass.Int32)
    valid = cutlass.Boolean(cutlass.Int32(integration_status[w, 2]) == 0)
    if mode == TransitionPhase.ANCHOR_ACCEPT.value:
        if (
            valid
            and (
                cutlass.Int32(layout[Field.collision_vertex_mask]) == 0
                or cutlass.Int32(integration_integers[w, cutlass.Int32(layout[Field.collision_vertex_mask]) + v]) != 0
            )
            and (
                cutlass.Int32(layout[Field.body_count]) == 0 or v < cutlass.Int32(layout[Field.soft_vertex_count])
            )
        ):
            # Intersect analytic half-spaces with the mesh DAT
            # fraction before the same endpoint publication.
            for plane in range(planes):
                budget = cutlass.Float32(-cutlass.Float32(plane_table[w, plane, 7]) - cutlass.Float32(integration_scalars[w, cutlass.Int32(layout[Field.collision_thickness]) + v]))
                closing = cutlass.Float32(0)
                for k in cutlass.range_constexpr(3):
                    normal = cutlass.Float32(plane_table[w, plane, k])
                    budget = cute.math.fma(
                        normal,
                        cutlass.Float32(integration_scalars[w, cutlass.Int32(layout[Field.reference]) + 3 * v + k]),
                        budget,
                        rounding=cute.math.RoundingMode.DOWN,
                    )
                    closing = cute.math.fma(
                        -normal,
                        cutlass.Float32(integration_displacement[w, v, k]),
                        closing,
                        rounding=cute.math.RoundingMode.UP,
                    )
                fraction = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Float32)
                curve_fraction(
                    cutlass.Float32(closing),
                    0.0,
                    cutlass.Float32(budget),
                    cutlass.Float32(integration_scalars[w, cutlass.Int32(layout[Field.dat_gamma])]),
                    fraction,
                )
                integration_factors[w, v] = min(cutlass.Float32(integration_factors[w, v]), cutlass.Float32(fraction[0]))
    if mode == TransitionPhase.TRIAL.value:
        # BSR prefix marks the diagnostic on an already rejected step to
        # suppress the solve. Do not report that guard as a second PCG failure.
        failed = (
            cutlass.Int32(diagnostic[w, 0]) != 0
            or cutlass.Int32(diagnostic[w, 1]) != 0
            or cutlass.Int32(diagnostic[w, 2]) != 0
        )
        if v == 0 and valid and failed:
            cute.arch.atomic_or(integration_status.iterator + (w) * cute.get(integration_status.stride, mode=[0]) + (2) * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(16))
        valid = valid and not failed
    packed = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
    for k in cutlass.range_constexpr(3):
        value = cutlass.Float32(integration_positions[w, v, k])
        if mode == TransitionPhase.TRIAL.value:
            if valid:
                value = cutlass.Float32(integration_trial[w, v, k]) + cutlass.Float32(integration_displacement[w, v, k])
                if (
                    cutlass.Int32(integration_integers[w, cutlass.Int32(layout[Field.particle_flags]) + v]) & 1 == 0
                    or cutlass.Float32(integration_scalars[w, cutlass.Int32(layout[Field.particle_mass]) + v]) == 0
                ):
                    value = cutlass.Float32(integration_target[w, v, k])
                integration_trial[w, v, k] = value
        elif mode == TransitionPhase.TRIAL_BIND.value:
            value = cutlass.Float32(integration_trial[w, v, k])
        elif (
            mode == TransitionPhase.ANCHOR_BIND.value
            or mode == TransitionPhase.COMMIT.value
        ):
            value = cutlass.Float32(integration_anchor[w, v, k])
        elif mode == TransitionPhase.ANCHOR_ACCEPT.value:
            value = cutlass.Float32(integration_anchor[w, v, k])
            if valid and (
                cutlass.Int32(layout[Field.body_count]) == 0 or v < cutlass.Int32(layout[Field.soft_vertex_count])
            ):
                value = cute.math.fma(
                    cutlass.Float32(integration_displacement[w, v, k]),
                    cutlass.Float32(integration_factors[w, v]),
                    cutlass.Float32(integration_scalars[w, cutlass.Int32(layout[Field.reference]) + 3 * v + k]),
                )
                integration_anchor[w, v, k] = value
        integration_positions[w, v, k] = value
        if mode in (TransitionPhase.TRIAL_BIND.value, TransitionPhase.COMMIT.value):
            packed[k] = value
        integration_scalars[w, cutlass.Int32(layout[Field.reference]) + 3 * v + k] = value
        integration_displacement[w, v, k] = 0.0
        if mode == TransitionPhase.ANCHOR_BIND.value:
            integration_displacement[w, v, k] = cutlass.Float32(integration_trial[w, v, k]) - value
        if mode == TransitionPhase.COMMIT.value:
            integration_velocity[w, v, k] = (
                value - cutlass.Float32(integration_scalars[w, cutlass.Int32(layout[Field.old_q]) + 3 * v + k])
            ) / cutlass.Float32(integration_scalars[w, cutlass.Int32(layout[Field.dt])])
        if (value).bitcast(cutlass.Uint32) & cutlass.Uint32(0x7F800000) == cutlass.Uint32(
            0x7F800000
        ):
            cute.arch.atomic_or(integration_status.iterator + (w) * cute.get(integration_status.stride, mode=[0]) + (2) * cute.get(integration_status.stride, mode=[1]), cutlass.Int32(2))
    integration_factors[w, v] = 1.0
    if mode in (TransitionPhase.TRIAL_BIND.value, TransitionPhase.COMMIT.value):
        packed[3] = 0.0
        for k in cutlass.range_constexpr(4):
            integration_aligned[v, w, k] = cutlass.Float32(packed[k])


@cute.kernel
def _dual_state(mode: cutlass.Constexpr, tile: cutlass.Constexpr, diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor, integration_displacement: cute.Tensor, integration_factors: cute.Tensor, integration_integers: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, integration_target: cute.Tensor, integration_trial: cute.Tensor, integration_velocity: cute.Tensor, plane_table: cute.Tensor):
    block, world, _ = cute.arch.block_idx()
    for lane in range(cute.arch.thread_idx()[0], tile, cute.arch.block_dim()[0]):
        vertex = block * tile + lane
        if vertex < cute.size(integration_positions, mode=[1]):
            update_point(mode, vertex, world, diagnostic, integration_aligned, integration_anchor, integration_displacement, integration_factors, integration_integers, integration_positions, integration_scalars, integration_status, integration_target, integration_trial, integration_velocity, plane_table)


@variants(*[(1, 128), (5, 128), (2, 128), (3, 128), (4, 128)])
@cute.jit
def dual_state(mode: cutlass.Constexpr, tile: cutlass.Constexpr, diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor, integration_displacement: cute.Tensor, integration_factors: cute.Tensor, integration_integers: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, integration_target: cute.Tensor, integration_trial: cute.Tensor, integration_velocity: cute.Tensor, plane_table: cute.Tensor, stream: cuda.CUstream):
    _dual_state(mode, tile, diagnostic, integration_aligned, integration_anchor, integration_displacement, integration_factors, integration_integers, integration_positions, integration_scalars, integration_status, integration_target, integration_trial, integration_velocity, plane_table).launch(grid=[cute.ceil_div(cute.size(integration_positions, mode=[1]), tile), cute.size(integration_positions, mode=[0]), 1], block=[tile, 1, 1], stream=stream)


@cute.jit
def _transition_body(world, body, mode: cutlass.Constexpr, body_dofs: cutlass.Constexpr, body_transition_assembly_displacement: cute.Tensor, body_transition_data_anchor: cute.Tensor, body_transition_data_basis: cute.Tensor | None, body_transition_data_committed: cute.Tensor, body_transition_data_factor: cute.Tensor, body_transition_data_force: cute.Tensor, body_transition_data_inertia: cute.Tensor, body_transition_data_mode: cute.Tensor, body_transition_data_motion: cute.Tensor, body_transition_data_parameters: cute.Tensor | None, body_transition_data_params: cute.Tensor | None, body_transition_data_prior: cute.Tensor, body_transition_data_rdot: cute.Tensor | None, body_transition_data_target: cute.Tensor, body_transition_data_trial: cute.Tensor, body_transition_data_velocity: cute.Tensor, diagnostic: cute.Tensor, integration_gravity: cute.Tensor, integration_integers: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor):
    if cutlass.const_expr(body_dofs == 12):
        assert body_transition_data_parameters is not None and body_transition_data_basis is not None
        _update_affine(mode, world, body, body_transition_data_committed, body_transition_data_prior, body_transition_data_anchor, body_transition_data_trial, body_transition_data_target, body_transition_data_velocity, body_transition_data_inertia, body_transition_data_force, body_transition_data_parameters, body_transition_data_mode, body_transition_data_basis, body_transition_data_factor, body_transition_data_motion, integration_integers, integration_scalars, integration_status, integration_gravity, body_transition_assembly_displacement, diagnostic)
    else:
        assert body_transition_data_params is not None and body_transition_data_rdot is not None
        _update_point(mode, body, world, body_transition_data_committed, body_transition_data_prior, body_transition_data_anchor, body_transition_data_trial, body_transition_data_target, body_transition_data_inertia, body_transition_data_velocity, body_transition_data_force, body_transition_data_params, body_transition_data_rdot, body_transition_data_mode, body_transition_data_factor, body_transition_data_motion, integration_integers, integration_scalars, integration_status, integration_gravity, body_transition_assembly_displacement, diagnostic)


@cute.kernel
def _dual_transition(mode: cutlass.Constexpr, body_dofs: cutlass.Constexpr, body_transition_assembly_displacement: cute.Tensor, body_transition_data_anchor: cute.Tensor, body_transition_data_basis: cute.Tensor | None, body_transition_data_committed: cute.Tensor, body_transition_data_factor: cute.Tensor, body_transition_data_force: cute.Tensor, body_transition_data_inertia: cute.Tensor, body_transition_data_mode: cute.Tensor, body_transition_data_motion: cute.Tensor, body_transition_data_parameters: cute.Tensor | None, body_transition_data_params: cute.Tensor | None, body_transition_data_prior: cute.Tensor, body_transition_data_rdot: cute.Tensor | None, body_transition_data_target: cute.Tensor, body_transition_data_trial: cute.Tensor, body_transition_data_velocity: cute.Tensor, diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor, integration_displacement: cute.Tensor, integration_factors: cute.Tensor, integration_gravity: cute.Tensor, integration_integers: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, integration_target: cute.Tensor, integration_trial: cute.Tensor, integration_velocity: cute.Tensor, plane_table: cute.Tensor, body_transition_data_curve: cute.Tensor, body_transition_data_points: cute.Tensor, threads: cutlass.Int32):
    world = cute.arch.block_idx()[0]
    soft_threads = cute.ceil_div(cute.size(integration_positions, mode=[1]), 32) * 32
    for lane in range(cute.arch.thread_idx()[0], threads, cute.arch.block_dim()[0]):
        if lane < soft_threads:
            if lane < cute.size(integration_positions, mode=[1]):
                update_point(mode, lane, world, diagnostic, integration_aligned, integration_anchor, integration_displacement, integration_factors, integration_integers, integration_positions, integration_scalars, integration_status, integration_target, integration_trial, integration_velocity, plane_table)
        else:
            body = lane - soft_threads
            if body < cute.size(body_transition_data_trial, mode=[1]):
                _transition_body(world, body, mode, body_dofs, body_transition_assembly_displacement, body_transition_data_anchor, body_transition_data_basis, body_transition_data_committed, body_transition_data_factor, body_transition_data_force, body_transition_data_inertia, body_transition_data_mode, body_transition_data_motion, body_transition_data_parameters, body_transition_data_params, body_transition_data_prior, body_transition_data_rdot, body_transition_data_target, body_transition_data_trial, body_transition_data_velocity, diagnostic, integration_gravity, integration_integers, integration_scalars, integration_status)
    cute.arch.sync_threads()
    if mode != TransitionPhase.COMMIT.value:
        phase = SurfacePhase.TRIAL if mode == TransitionPhase.TRIAL.value else (SurfacePhase.CURVE if mode == TransitionPhase.ANCHOR_BIND.value else SurfacePhase.ANCHOR)
        pose = body_transition_data_trial if phase == SurfacePhase.TRIAL else body_transition_data_anchor
        output = integration_trial if phase == SurfacePhase.TRIAL else integration_anchor
        for point in range(cute.arch.thread_idx()[0], threads, cute.arch.block_dim()[0]):
            if point < cute.size(body_transition_data_points, mode=[0]):
                _surface_point(phase, body_dofs, point, world, body_transition_data_points, pose,
                               body_transition_data_motion, body_transition_data_curve,
                               integration_integers, integration_positions, integration_displacement,
                               integration_aligned, integration_scalars, output)


@variants((1, 6), (2, 6), (3, 6), (4, 6), (1, 12), (2, 12), (3, 12))
@cute.jit
def dual_transition(mode: cutlass.Constexpr, body_dofs: cutlass.Constexpr, body_transition_assembly_displacement: cute.Tensor, body_transition_data_anchor: cute.Tensor, body_transition_data_basis: cute.Tensor | None, body_transition_data_committed: cute.Tensor, body_transition_data_factor: cute.Tensor, body_transition_data_force: cute.Tensor, body_transition_data_inertia: cute.Tensor, body_transition_data_mode: cute.Tensor, body_transition_data_motion: cute.Tensor, body_transition_data_parameters: cute.Tensor | None, body_transition_data_params: cute.Tensor | None, body_transition_data_prior: cute.Tensor, body_transition_data_rdot: cute.Tensor | None, body_transition_data_target: cute.Tensor, body_transition_data_trial: cute.Tensor, body_transition_data_velocity: cute.Tensor, diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor, integration_displacement: cute.Tensor, integration_factors: cute.Tensor, integration_gravity: cute.Tensor, integration_integers: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, integration_target: cute.Tensor, integration_trial: cute.Tensor, integration_velocity: cute.Tensor, plane_table: cute.Tensor, body_transition_data_curve: cute.Tensor, body_transition_data_points: cute.Tensor, threads: cutlass.Int32, stream: cuda.CUstream):
    _dual_transition(mode, body_dofs, body_transition_assembly_displacement, body_transition_data_anchor, body_transition_data_basis, body_transition_data_committed, body_transition_data_factor, body_transition_data_force, body_transition_data_inertia, body_transition_data_mode, body_transition_data_motion, body_transition_data_parameters, body_transition_data_params, body_transition_data_prior, body_transition_data_rdot, body_transition_data_target, body_transition_data_trial, body_transition_data_velocity, diagnostic, integration_aligned, integration_anchor, integration_displacement, integration_factors, integration_gravity, integration_integers, integration_positions, integration_scalars, integration_status, integration_target, integration_trial, integration_velocity, plane_table, body_transition_data_curve, body_transition_data_points, threads).launch(grid=[cute.size(integration_positions, mode=[0]), 1, 1], block=[threads, 1, 1], stream=stream)


@cute.kernel
def _parallel_transition(mode: cutlass.Constexpr, body_dofs: cutlass.Constexpr, body_transition_assembly_displacement: cute.Tensor, body_transition_data_anchor: cute.Tensor, body_transition_data_basis: cute.Tensor | None, body_transition_data_committed: cute.Tensor, body_transition_data_factor: cute.Tensor, body_transition_data_force: cute.Tensor, body_transition_data_inertia: cute.Tensor, body_transition_data_mode: cute.Tensor, body_transition_data_motion: cute.Tensor, body_transition_data_parameters: cute.Tensor | None, body_transition_data_params: cute.Tensor | None, body_transition_data_prior: cute.Tensor, body_transition_data_rdot: cute.Tensor | None, body_transition_data_target: cute.Tensor, body_transition_data_trial: cute.Tensor, body_transition_data_velocity: cute.Tensor, diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor, integration_displacement: cute.Tensor, integration_factors: cute.Tensor, integration_gravity: cute.Tensor, integration_integers: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, integration_target: cute.Tensor, integration_trial: cute.Tensor, integration_velocity: cute.Tensor, plane_table: cute.Tensor):
    block, world, _ = cute.arch.block_idx()
    jobs = cute.ceil_div(cute.size(body_transition_data_trial, mode=[1]), 128)
    if block < jobs:
        lane = cute.arch.thread_idx()[0]
        body = block * 128 + lane
        if body < cute.size(body_transition_data_mode, mode=[0]):
            _transition_body(world, body, mode, body_dofs, body_transition_assembly_displacement, body_transition_data_anchor, body_transition_data_basis, body_transition_data_committed, body_transition_data_factor, body_transition_data_force, body_transition_data_inertia, body_transition_data_mode, body_transition_data_motion, body_transition_data_parameters, body_transition_data_params, body_transition_data_prior, body_transition_data_rdot, body_transition_data_target, body_transition_data_trial, body_transition_data_velocity, diagnostic, integration_gravity, integration_integers, integration_scalars, integration_status)
    else:
        lane = cute.arch.thread_idx()[0]
        vertex = (block - jobs) * 128 + lane
        if vertex < cute.size(integration_positions, mode=[1]):
            update_point(mode, vertex, world, diagnostic, integration_aligned, integration_anchor, integration_displacement, integration_factors, integration_integers, integration_positions, integration_scalars, integration_status, integration_target, integration_trial, integration_velocity, plane_table)


@variants(*[(1, 6), (1, 12), (2, 6), (2, 12), (3, 6), (3, 12), (4, 6), (4, 12)])
@cute.jit
def parallel_transition(mode: cutlass.Constexpr, body_dofs: cutlass.Constexpr, body_transition_assembly_displacement: cute.Tensor, body_transition_data_anchor: cute.Tensor, body_transition_data_basis: cute.Tensor | None, body_transition_data_committed: cute.Tensor, body_transition_data_factor: cute.Tensor, body_transition_data_force: cute.Tensor, body_transition_data_inertia: cute.Tensor, body_transition_data_mode: cute.Tensor, body_transition_data_motion: cute.Tensor, body_transition_data_parameters: cute.Tensor | None, body_transition_data_params: cute.Tensor | None, body_transition_data_prior: cute.Tensor, body_transition_data_rdot: cute.Tensor | None, body_transition_data_target: cute.Tensor, body_transition_data_trial: cute.Tensor, body_transition_data_velocity: cute.Tensor, diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor, integration_displacement: cute.Tensor, integration_factors: cute.Tensor, integration_gravity: cute.Tensor, integration_integers: cute.Tensor, integration_positions: cute.Tensor, integration_scalars: cute.Tensor, integration_status: cute.Tensor, integration_target: cute.Tensor, integration_trial: cute.Tensor, integration_velocity: cute.Tensor, plane_table: cute.Tensor, stream: cuda.CUstream):
    _parallel_transition(mode, body_dofs, body_transition_assembly_displacement, body_transition_data_anchor, body_transition_data_basis, body_transition_data_committed, body_transition_data_factor, body_transition_data_force, body_transition_data_inertia, body_transition_data_mode, body_transition_data_motion, body_transition_data_parameters, body_transition_data_params, body_transition_data_prior, body_transition_data_rdot, body_transition_data_target, body_transition_data_trial, body_transition_data_velocity, diagnostic, integration_aligned, integration_anchor, integration_displacement, integration_factors, integration_gravity, integration_integers, integration_positions, integration_scalars, integration_status, integration_target, integration_trial, integration_velocity, plane_table).launch(grid=[cute.ceil_div(cute.size(body_transition_data_trial, mode=[1]), 128) + cute.ceil_div(cute.size(integration_positions, mode=[1]), 128), cute.size(integration_positions, mode=[0]), 1], block=[128, 1, 1], stream=stream)


@cute.kernel
def _joint_anchor(
    publish: cutlass.Constexpr, rows: cute.Tensor,
    body_transition_data_trial: cute.Tensor, body_transition_data_factor: cute.Tensor,
    fractions: cute.Tensor, path: cute.Tensor, columns: cute.Tensor,
    body_transition_data_anchor: cute.Tensor, body_transition_data_points: cute.Tensor,
    body_transition_data_motion: cute.Tensor, body_transition_data_curve: cute.Tensor,
    diagnostic: cute.Tensor, integration_aligned: cute.Tensor, integration_anchor: cute.Tensor,
    integration_displacement: cute.Tensor, integration_factors: cute.Tensor,
    integration_integers: cute.Tensor, integration_positions: cute.Tensor,
    integration_scalars: cute.Tensor, integration_status: cute.Tensor,
    integration_target: cute.Tensor, integration_trial: cute.Tensor,
    integration_velocity: cute.Tensor, plane_table: cute.Tensor,
):
    from enjade.model.joint_block import publish_coordinate

    # One block owns all body coordinates and surface points of this world.
    w = cute.arch.block_idx()[0]
    lane = cute.arch.thread_idx()[0]
    for at in cutlass.range(lane, 12 * cute.size(path, mode=[1]), 128):
        if cutlass.const_expr(publish):
            publish_coordinate(fractions, path, columns, integration_status,
                               body_transition_data_anchor, w, at)
        else:
            # The maximal path and the affine sweep share a single delta.
            body, k = at // 12, at % 12
            delta = body_transition_data_trial[w, body, k] - body_transition_data_anchor[w, body, k]
            body_transition_data_motion[w, body, k] = delta
            column = columns[body]
            if column >= 0:
                path[w, body, column, k] = delta
            if k == 0:
                body_transition_data_factor[w, body] = 1.0
            if at == 0:
                rows[w] = 0
    cute.arch.sync_threads()
    # Soft vertices precede rigid surface slots. Each lane writes its own
    # anchor after the body coordinate update, including on partial tiles.
    vertices = cute.size(integration_positions, mode=[1])
    soft = vertices - cute.size(body_transition_data_points, mode=[0])
    for v in cutlass.range(lane, vertices, 128):
        if v >= soft:
            phase = SurfacePhase.ANCHOR if publish else SurfacePhase.CURVE
            _surface_point(phase, 12, v - soft, w, body_transition_data_points,
                           body_transition_data_anchor, body_transition_data_motion,
                           body_transition_data_curve, integration_integers, integration_positions,
                           integration_displacement, integration_aligned, integration_scalars,
                           integration_anchor)
        update_point(TransitionPhase.ANCHOR_BIND.value, v, w, diagnostic, integration_aligned,
                     integration_anchor, integration_displacement, integration_factors,
                     integration_integers, integration_positions, integration_scalars,
                     integration_status, integration_target, integration_trial,
                     integration_velocity, plane_table)


joint_anchor = batched_kernel(_joint_anchor, "path", (False,), (True,), tile=None)


@cute.kernel
def _outer_finish(analytic: cutlass.Constexpr, has_bodies: cutlass.Constexpr, arg_complete_cursor: cute.Tensor, arg_complete_degrees: cute.Tensor, arg_complete_local_error: cute.Tensor, arg_complete_plane_active: cute.Tensor, arg_complete_plane_counts: cute.Tensor, arg_complete_plane_depth: cute.Tensor, arg_complete_plane_previous_normals: cute.Tensor, arg_complete_plane_recovered: cute.Tensor, arg_complete_plane_state: cute.Tensor, arg_complete_plane_table: cute.Tensor, arg_contact_history_control: cute.Tensor, arg_contact_history_data: cute.Tensor, arg_contact_history_ids: cute.Tensor, arg_contact_history_previous: cute.Tensor, arg_contact_history_rows: cute.Tensor, arg_contact_history_state: cute.Tensor, arg_contact_history_weights: cute.Tensor, arg_contact_inputs: cute.Tensor, arg_integration_displacement: cute.Tensor, arg_integration_factors: cute.Tensor, arg_integration_integers: cute.Tensor, arg_integration_positions: cute.Tensor, arg_integration_scalars: cute.Tensor, arg_integration_settings: cute.Tensor, arg_integration_status: cute.Tensor, arg_body_pose: Optional[cute.Tensor], arg_body_prior: Optional[cute.Tensor], threads: cutlass.Int32):
    I, F, Q = arg_integration_integers, arg_integration_scalars, arg_integration_positions
    D, Factors, Status = arg_integration_displacement, arg_integration_factors, arg_integration_status
    Error, Degrees, Cursor = arg_complete_local_error, arg_complete_degrees, arg_complete_cursor
    Control, PlaneCounts = arg_contact_history_control, arg_complete_plane_counts
    n, ni = cute.size(Q, mode=[1]), cute.size(I, mode=[1])
    cap = cute.size(arg_contact_history_rows, mode=[1])
    BodyPose = arg_body_pose
    BodyPrior = arg_body_prior
    layout = view(I, (ni,), dtype=cutlass.Int32)
    w = cute.arch.block_idx()[0]
    Positions = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Float32) + threads + 1, cute.make_layout((1, n, 3), stride=(n * 3, 3, 1)))
    # Runtime thread count shares one dynamic allocation with Positions.
    Live = cute.make_tensor(cute.arch.get_dyn_smem(cutlass.Int32), cute.make_layout((threads,)))
    v = cute.arch.thread_idx()[0]
    live_count = cutlass.Int32(0)
    if v < n:
        if v == 0:
            if (Error)[0] != 0:
                cute.arch.atomic_or(Status.iterator + (w) * cute.get(Status.stride, mode=[0]) + (2) * cute.get(Status.stride, mode=[1]), cutlass.Int32(2))
            (Degrees)[w, n] = 0
        position = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        for k in cutlass.range_constexpr(3):
            position[k] = (Q)[w, v, k]
            Positions[0, v, k] = position[k]
        (Factors)[w, v] = 1.0
        live = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        _complete_plane(
            layout, False, position, v, w, live, BodyPose, BodyPrior,
            arg_integration_integers=arg_integration_integers,
            arg_integration_scalars=arg_integration_scalars,
            arg_integration_status=arg_integration_status,
            arg_plane_active=arg_complete_plane_active,
            arg_plane_depth=arg_complete_plane_depth,
            arg_plane_previous_normals=arg_complete_plane_previous_normals,
            arg_plane_recovered=arg_complete_plane_recovered,
            arg_plane_state=arg_complete_plane_state,
            arg_plane_table=arg_complete_plane_table,
        )
        live_count = live[0]
        for k in cutlass.range_constexpr(3):
            (F)[w, cutlass.Int32(layout[Field.reference]) + 3 * v + k] = position[k]
            (D)[w, v, k] = 0.0
        (Degrees)[w, v] = 0
        (Cursor)[w, v] = 0
    # Match the original fragment reduction: registers within each warp,
    # then one shared value per warp. Every launch uses full warps.
    for level in cutlass.range_constexpr(5):
        live_count += cute.arch.shuffle_sync_down(live_count, 16 >> level)
    if v % 32 == 0:
        Live[v // 32] = live_count
    cute.arch.sync_threads()
    if v == 0:
        total = cutlass.Int32(0)
        for warp in cutlass.range(threads // 32):
            total += Live[warp]
        PlaneCounts[w] = total
        Control[w, 1] = min(Status[w, 1], cap)
    cute.arch.sync_threads()
    for step in cutlass.range(cute.ceil_div(min((Status)[w, 1], cap), threads)):
        lane = v
        row = step * threads + lane
        if row < min((Status)[w, 1], cap):
            _finish_point(
                w, row, 0, Positions, analytic,
                arg_history_data=arg_contact_history_data,
                arg_history_ids=arg_contact_history_ids,
                arg_history_previous=arg_contact_history_previous,
                arg_history_rows=arg_contact_history_rows,
                arg_history_state=arg_contact_history_state,
                arg_history_weights=arg_contact_history_weights,
                arg_inputs=arg_contact_inputs,
                arg_integration_settings=arg_integration_settings,
                arg_integration_status=arg_integration_status,
                arg_integration_trial=arg_integration_positions,
                arg_trial_pose=BodyPose if analytic else arg_integration_positions,
            )



@variants((False, False), (True, False), (True, True))
@cute.jit
def outer_finish(
    analytic: cutlass.Constexpr,
    has_bodies: cutlass.Constexpr,
    arg_complete_cursor: cute.Tensor,
    arg_complete_degrees: cute.Tensor,
    arg_complete_local_error: cute.Tensor,
    arg_complete_plane_active: cute.Tensor,
    arg_complete_plane_counts: cute.Tensor,
    arg_complete_plane_depth: cute.Tensor,
    arg_complete_plane_previous_normals: cute.Tensor,
    arg_complete_plane_recovered: cute.Tensor,
    arg_complete_plane_state: cute.Tensor,
    arg_complete_plane_table: cute.Tensor,
    arg_contact_history_control: cute.Tensor,
    arg_contact_history_data: cute.Tensor,
    arg_contact_history_ids: cute.Tensor,
    arg_contact_history_previous: cute.Tensor,
    arg_contact_history_rows: cute.Tensor,
    arg_contact_history_state: cute.Tensor,
    arg_contact_history_weights: cute.Tensor,
    arg_contact_inputs: cute.Tensor,
    arg_integration_displacement: cute.Tensor,
    arg_integration_factors: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_body_pose: Optional[cute.Tensor],
    arg_body_prior: Optional[cute.Tensor],
    threads: cutlass.Int32,
    stream: cuda.CUstream,
):
    _outer_finish(analytic, has_bodies, arg_complete_cursor, arg_complete_degrees, arg_complete_local_error, arg_complete_plane_active, arg_complete_plane_counts, arg_complete_plane_depth, arg_complete_plane_previous_normals, arg_complete_plane_recovered, arg_complete_plane_state, arg_complete_plane_table, arg_contact_history_control, arg_contact_history_data, arg_contact_history_ids, arg_contact_history_previous, arg_contact_history_rows, arg_contact_history_state, arg_contact_history_weights, arg_contact_inputs, arg_integration_displacement, arg_integration_factors, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, arg_body_pose, arg_body_prior, threads).launch(
        grid=[cute.size(arg_integration_positions, mode=[0]), 1, 1],
        block=[threads, 1, 1],
        smem=4 * (threads + 1) + 12 * cute.size(arg_integration_positions, mode=[1]),
        stream=stream,
    )


@cute.kernel
def _analytic_refresh(
    cached: cutlass.Constexpr,
    diagnostic: cute.Tensor,
    integration_aligned: cute.Tensor,
    integration_anchor: cute.Tensor,
    integration_displacement: cute.Tensor,
    integration_factors: cute.Tensor,
    integration_integers: cute.Tensor,
    integration_positions: cute.Tensor,
    integration_scalars: cute.Tensor,
    integration_status: cute.Tensor,
    integration_target: cute.Tensor,
    integration_trial: cute.Tensor,
    integration_velocity: cute.Tensor,
    plane_table: cute.Tensor,
    active: cute.Tensor,
    arg_assembly_data_contact_ends: cute.Tensor,
    arg_history_control: cute.Tensor,
    arg_plane_data_counts: cute.Tensor,
    arg_search_data_control: Optional[cute.Tensor],
    local_n: cutlass.Int32, local_capacity: cutlass.Int32, handle: cutlass.Int64,
):
    from enjade.aot.backend import set_conditional
    from enjade.contact.dat_refine import _clear_contact_slot

    # One independent graph per world. Decide before any lane resets the
    # history. A reset needs initial columns and old contacts need retirement.
    w = cute.arch.block_idx()[0]
    lane = cute.arch.thread_idx()[0]
    full = cutlass.Boolean(False)
    if cutlass.const_expr(cached):
        full = integration_status[w, 0] != 0 or arg_history_control[w, 0] == 0 or arg_history_control[w, 1] != 0
        cute.arch.sync_threads()
    if not full:
        for v in cutlass.range(lane, local_n + 1, 128):
            _clear_contact_slot(w, v, arg_assembly_data_contact_ends, arg_history_control, integration_integers, integration_status, arg_plane_data_counts, local_n, local_capacity)
            if v < local_n:
                update_point(
                    TransitionPhase.TRIAL_BIND.value, v, w, diagnostic, integration_aligned,
                    integration_anchor, integration_displacement, integration_factors,
                    integration_integers, integration_positions, integration_scalars,
                    integration_status, integration_target, integration_trial,
                    integration_velocity, plane_table,
                )
        # This branch owns the normal PCG diagnostic reset. History
        # initialization still depends on the residual forwarding option.
        # Stable BSR rows need only the prefix's active-list reset and
        # error guard. Later rigid loads report errors into diagnostic.
        cute.arch.sync_threads()
        if lane < 3:
            diagnostic[w, lane] = cutlass.Int32(lane == 0 and integration_status[w, 2] != 0)
        if lane == 0:
            active[0] = 0
    if cutlass.const_expr(cached):
        assert arg_search_data_control is not None
        if lane == 0:
            route = cutlass.Int32(full) * (1 + arg_search_data_control[w, 6])
            set_conditional(cutlass.Uint64(handle), cutlass.Uint32(route))


analytic_refresh = batched_kernel(_analytic_refresh, "integration_integers", (False,), (True,), tile=None, threads=128)


def aot_exports():
    return kernel_exports("solver_dual_state", dual_state, dual_transition, parallel_transition, joint_anchor, outer_finish, analytic_refresh)


def aot_arguments(function, choices):
    import inspect
    from typing import get_args

    layouts = {'diagnostic': (2, 'i'), 'integration_aligned': (3, 'f'), 'integration_anchor': (3, 'f'), 'integration_displacement': (3, 'f'), 'integration_factors': (2, 'f'), 'integration_integers': (2, 'i'), 'integration_positions': (3, 'f'), 'integration_scalars': (2, 'f'), 'integration_status': (2, 'i'), 'integration_target': (3, 'f'), 'integration_trial': (3, 'f'), 'integration_velocity': (3, 'f'), 'plane_table': (3, 'f'), 'body_transition_assembly_displacement': (3, 'f'), 'body_transition_data_anchor': (3, 'f'), 'body_transition_data_committed': (3, 'f'), 'body_transition_data_curve': (3, 'f'), 'body_transition_data_factor': (2, 'f'), 'body_transition_data_force': (3, 'f'), 'body_transition_data_inertia': (3, 'f'), 'body_transition_data_mode': (1, 'i'), 'body_transition_data_motion': (3, 'f'), 'body_transition_data_params': (3, 'f'), 'body_transition_data_points': (3, 'f'), 'body_transition_data_prior': (3, 'f'), 'body_transition_data_rdot': (4, 'f'), 'body_transition_data_target': (3, 'f'), 'body_transition_data_trial': (3, 'f'), 'body_transition_data_velocity': (3, 'f'), 'integration_gravity': (2, 'f'), 'body_transition_data_basis': (4, 'f'), 'body_transition_data_parameters': (3, 'f'), 'arg_complete_cursor': (2, 'i'), 'arg_complete_degrees': (2, 'i'), 'arg_complete_local_error': (1, 'i'), 'arg_complete_plane_active': (3, 'i'), 'arg_complete_plane_counts': (1, 'i'), 'arg_complete_plane_depth': (3, 'f'), 'arg_complete_plane_previous_normals': (3, 'f'), 'arg_complete_plane_recovered': (4, 'f'), 'arg_complete_plane_state': (4, 'f'), 'arg_complete_plane_table': (3, 'f'), 'arg_contact_history_control': (2, 'i'), 'arg_contact_history_data': (3, 'f'), 'arg_contact_history_ids': (3, 'i'), 'arg_contact_history_previous': (2, 'i'), 'arg_contact_history_rows': (2, 'i'), 'arg_contact_history_state': (3, 'f'), 'arg_contact_history_weights': (3, 'f'), 'arg_contact_inputs': (3, 'f'), 'arg_integration_displacement': (3, 'f'), 'arg_integration_factors': (2, 'f'), 'arg_integration_integers': (2, 'i'), 'arg_integration_positions': (3, 'f'), 'arg_integration_scalars': (2, 'f'), 'arg_integration_settings': (2, 'f'), 'arg_integration_status': (2, 'i'), 'arg_body_pose': (3, 'f'), 'arg_body_prior': (3, 'f')}
    layouts.update(rows=(1, "i"), fractions=(2, "f"), path=(4, "f"), columns=(1, "i"))
    if function is analytic_refresh:
        from enjade.contact.views import contact_layout
        layouts["active"] = (1, "i")
        for name in function.arguments._fields:
            if name.startswith("arg_"):
                layouts[name] = contact_layout(name)
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        annotation = parameter.annotation
        if type(None) in get_args(annotation):
            if function in (outer_finish, analytic_refresh):
                needed = choices[0]
            else:
                needed = choices[1] == (12 if name in ("body_transition_data_parameters", "body_transition_data_basis") else 6)
            if not needed:
                values.append(None)
                continue
            annotation = cute.Tensor
        if annotation is cute.Tensor:
            rank, kind = layouts[name]
            values.append(cute.runtime.make_fake_tensor(
                cutlass.Int32 if kind == "i" else cutlass.Float32,
                tuple(cute.sym_int32() for _ in range(rank)),
                (*[cute.sym_int64() for _ in range(rank - 1)], 1),
            ))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        elif annotation is cutlass.Int64:
            values.append(cutlass.Int64(0))
        elif annotation is cutlass.Int32:
            values.append(cutlass.Int32(0))
        else:
            raise TypeError(f"Unsupported AOT argument: {function.__name__}.{name}")
    return tuple(values)
