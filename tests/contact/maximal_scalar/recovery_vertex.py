"""Vertex portion of the mesh-only W1 experiment, with original plane completion."""

import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.common.views import local_arrays, view
from vertex_lab.common.fields import Field
from vertex_lab.model.body import _surface_point
from vertex_lab.model.data import SurfacePhase, TransitionPhase
from vertex_lab.model.affine import _update_affine
from vertex_lab.solver.dual_state_local_pcg import update_point
from vertex_lab.contact.recovery import _point_step
from vertex_lab.solver.vertex_kernels import _complete_plane


@cute.kernel
def _prepare(
    q: cute.Tensor,
    displacement: cute.Tensor,
    factors: cute.Tensor,
    header: cute.Tensor,
    scalars: cute.Tensor,
    status: cute.Tensor,
    cursor: cute.Tensor,
    degrees: cute.Tensor,
    error: cute.Tensor,
    control: cute.Tensor,
    pcount: cute.Tensor,
    active: cute.Tensor,
    depth: cute.Tensor,
    normals: cute.Tensor,
    recovered: cute.Tensor,
    state: cute.Tensor,
    table: cute.Tensor,
    step: cute.Tensor,
    rigid_step: cute.Tensor,
    mode: cute.Tensor,
    pose: cute.Tensor,
    points: cute.Tensor,
    basis: cute.Tensor,
    anchor: cute.Tensor,
    trial: cute.Tensor,
    body_anchor: cute.Tensor,
    motion: cute.Tensor,
    body_factor: cute.Tensor,
    curve: cute.Tensor,
    aligned: cute.Tensor,
    diag: cute.Tensor,
    target: cute.Tensor,
    velocity: cute.Tensor,
    gravity: cute.Tensor,
    committed: cute.Tensor,
    prior: cute.Tensor,
    bt: cute.Tensor,
    bv: cute.Tensor,
    inertia: cute.Tensor,
    force: cute.Tensor,
    parameters: cute.Tensor,
    soft: cutlass.Int32,
    capacity: cutlass.Int32,
):
    v = cute.arch.thread_idx()[0]
    n = cute.size(q, mode=[1])
    layout = view(header, (cute.size(header, mode=[1]),), dtype=cutlass.Int32)
    live = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
    live[0] = 0
    if v < cute.size(pose, mode=[1]):
        _update_affine(
            TransitionPhase.TRIAL.value,
            0,
            v,
            committed,
            prior,
            body_anchor,
            pose,
            bt,
            bv,
            inertia,
            force,
            parameters,
            mode,
            basis,
            body_factor,
            motion,
            header,
            scalars,
            status,
            gravity,
            step,
            diag,
        )
    if v < n:
        update_point(
            TransitionPhase.TRIAL.value,
            v,
            0,
            diag,
            aligned,
            anchor,
            displacement,
            factors,
            header,
            q,
            scalars,
            status,
            target,
            trial,
            velocity,
            table,
        )
    cute.arch.sync_threads()
    if v >= soft and v < n:
        _surface_point(
            SurfacePhase.TRIAL.value,
            12,
            v - soft,
            0,
            points,
            pose,
            motion,
            curve,
            header,
            q,
            displacement,
            aligned,
            scalars,
            trial,
        )
    if v < cute.size(pose, mode=[1]):
        body_factor[0, v] = 1.0
        for j in cutlass.range_constexpr(12):
            motion[0, v, j] = pose[0, v, j] - body_anchor[0, v, j]
    if v < n:
        position, local, delta = local_arrays(3)
        for k in cutlass.range_constexpr(3):
            position[k] = q[0, v, k]
        if v >= soft:
            for k in cutlass.range_constexpr(3):
                local[k] = points[v - soft, k, 0]
            _point_step(
                0, v, position, local, 12, delta, header, q, step, mode, pose, basis
            )
            for k in cutlass.range_constexpr(3):
                rigid_step[v - soft, k] = delta[k]
        if v == 0:
            if error[0] != 0:
                cute.arch.atomic_or(
                    status.iterator + 2 * status.stride[1], cutlass.Int32(2)
                )
            degrees[0, n] = 0
            control[0, 1] = min(status[0, 1], capacity)
        factors[0, v] = 1.0
        _complete_plane(
            layout,
            False,
            position,
            v,
            0,
            live,
            None,
            None,
            arg_integration_integers=header,
            arg_integration_scalars=scalars,
            arg_integration_status=status,
            arg_plane_active=active,
            arg_plane_depth=depth,
            arg_plane_previous_normals=normals,
            arg_plane_recovered=recovered,
            arg_plane_state=state,
            arg_plane_table=table,
        )
        for k in cutlass.range_constexpr(3):
            value = anchor[0, v, k]
            scalars[0, layout[Field.reference] + 3 * v + k] = value
            q[0, v, k] = value
            displacement[0, v, k] = trial[0, v, k] - value
        degrees[0, v], cursor[0, v] = 0, 0
    warp_counts = cute.make_tensor(
        cute.arch.get_dyn_smem(cutlass.Int32), cute.make_layout((8,))
    )
    count = live[0]
    for level in cutlass.range_constexpr(5):
        count += cute.arch.shuffle_sync_down(count, 16 >> level)
    if v % 32 == 0:
        warp_counts[v // 32] = count
    cute.arch.sync_threads()
    if v >= soft and v < n:
        _surface_point(
            SurfacePhase.CURVE.value,
            12,
            v - soft,
            0,
            points,
            body_anchor,
            motion,
            curve,
            header,
            q,
            displacement,
            aligned,
            scalars,
            anchor,
        )
    if v == 0:
        total = cutlass.Int32(0)
        for j in cutlass.range_constexpr(8):
            total += warp_counts[j]
        pcount[0] = total


@cute.jit
def prepare(
    q: cute.Tensor,
    displacement: cute.Tensor,
    factors: cute.Tensor,
    header: cute.Tensor,
    scalars: cute.Tensor,
    status: cute.Tensor,
    cursor: cute.Tensor,
    degrees: cute.Tensor,
    error: cute.Tensor,
    control: cute.Tensor,
    pcount: cute.Tensor,
    active: cute.Tensor,
    depth: cute.Tensor,
    normals: cute.Tensor,
    recovered: cute.Tensor,
    state: cute.Tensor,
    table: cute.Tensor,
    step: cute.Tensor,
    rigid_step: cute.Tensor,
    mode: cute.Tensor,
    pose: cute.Tensor,
    points: cute.Tensor,
    basis: cute.Tensor,
    anchor: cute.Tensor,
    trial: cute.Tensor,
    body_anchor: cute.Tensor,
    motion: cute.Tensor,
    body_factor: cute.Tensor,
    curve: cute.Tensor,
    aligned: cute.Tensor,
    diag: cute.Tensor,
    target: cute.Tensor,
    velocity: cute.Tensor,
    gravity: cute.Tensor,
    committed: cute.Tensor,
    prior: cute.Tensor,
    bt: cute.Tensor,
    bv: cute.Tensor,
    inertia: cute.Tensor,
    force: cute.Tensor,
    parameters: cute.Tensor,
    soft: cutlass.Int32,
    capacity: cutlass.Int32,
    stream: cuda.CUstream,
):
    _prepare(
        q,
        displacement,
        factors,
        header,
        scalars,
        status,
        cursor,
        degrees,
        error,
        control,
        pcount,
        active,
        depth,
        normals,
        recovered,
        state,
        table,
        step,
        rigid_step,
        mode,
        pose,
        points,
        basis,
        anchor,
        trial,
        body_anchor,
        motion,
        body_factor,
        curve,
        aligned,
        diag,
        target,
        velocity,
        gravity,
        committed,
        prior,
        bt,
        bv,
        inertia,
        force,
        parameters,
        soft,
        capacity,
    ).launch(grid=[1, 1, 1], block=[256, 1, 1], smem=32, stream=stream)
