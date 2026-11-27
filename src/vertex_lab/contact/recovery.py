"""Recover contact forces from the completed, frozen primal linear system."""
from __future__ import annotations

from typing import Optional
import cutlass
from cutlass import cute
from cutlass.runtime import make_fake_stream
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants
from vertex_lab.common.fields import Field
from vertex_lab.common.math import dot, sym_index
from vertex_lab.common.views import local_arrays
from vertex_lab.contact.response import projected_force, project_recovered_force
from vertex_lab.contact.geometry import transform_point

CONFIGS = ((0, False), (6, False), (6, True), (12, False), (12, True))

@cute.jit
def _point_step(w, v, point, material, dofs: cutlass.Constexpr, out, integers: cute.Tensor, trial: cute.Tensor, displacement: cute.Tensor, body_mode: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_basis: Optional[cute.Tensor]):
    soft = cute.size(trial, mode=[1])
    if cutlass.const_expr(dofs != 0):
        assert body_mode is not None and body_trial is not None
        soft = cutlass.Int32(integers[w, Field.soft_vertex_count])
    if cutlass.const_expr(dofs == 12):
        assert body_basis is not None
    for k in cutlass.range_constexpr(3):
        out[k] = 0.0
    if v < soft:
        for k in cutlass.range_constexpr(3):
            out[k] = cutlass.Float32(displacement[v, k, w])
    elif cutlass.const_expr(dofs != 0):
        assert body_mode is not None and body_trial is not None
        body = cutlass.Int32(integers[
            w, cutlass.Int32(integers[w, Field.vertex_body]) + v
        ])
        if cutlass.Int32(body_mode[body]) == 0:
            if cutlass.const_expr(dofs == 12):
                assert body_basis is not None
                for k in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(12):
                        coefficient = cutlass.Float32(body_basis[w, body, k, j])
                        for axis in cutlass.range_constexpr(3):
                            coefficient += (
                                cutlass.Float32(body_basis[w, body, 3 + 3 * axis + k, j])
                                * material[axis]
                            )
                        out[k] += (
                            coefficient
                            * displacement[soft + 4 * body + j // 3, j % 3, w]
                        )
            else:
                for k in cutlass.range_constexpr(3):
                    a, b = (k + 1) % 3, (k + 2) % 3
                    out[k] = (
                        cutlass.Float32(displacement[soft + 2 * body, k, w])
                        + cutlass.Float32(displacement[soft + 2 * body + 1, a, w])
                        * (point[b] - body_trial[w, body, b])
                        - cutlass.Float32(displacement[soft + 2 * body + 1, b, w])
                        * (point[a] - body_trial[w, body, a])
                    )


@cute.kernel
def _mesh(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, integers: cute.Tensor, trial: cute.Tensor, displacement: cute.Tensor, status: cute.Tensor, history_rows: cute.Tensor, history_state: cute.Tensor, history_data: cute.Tensor, inputs: cute.Tensor, area_weight: cute.Tensor, body_mode: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_basis: Optional[cute.Tensor]):
    jobs = min(cute.ceil_div(cute.size(history_rows, mode=[1]), 128), max(8, 128 // cute.size(status, mode=[0])))
    if cutlass.const_expr(dofs != 0):
        assert body_points is not None and body_mode is not None and body_trial is not None
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    for chunk in cutlass.range(
        cute.ceil_div(min(cutlass.Int32(status[w, 1]), cute.size(history_rows, mode=[1])), jobs * 128)
    ):
        lane = cute.arch.thread_idx()[0]
        row = (chunk * jobs + block) * 128 + lane
        if row < min(cutlass.Int32(status[w, 1]), cute.size(history_rows, mode=[1])):
            slot = cutlass.Int32(history_rows[w, row])
            if slot >= 0:
                delta, force, normal, point, material, step = local_arrays(
                    6
                )
                soft = cute.size(trial, mode=[1])
                if cutlass.const_expr(dofs != 0):
                    soft = cutlass.Int32(integers[w, Field.soft_vertex_count])
                for k in cutlass.range_constexpr(3):
                    delta[k] = 0.0
                    normal[k] = history_state[w, slot, 4 + k]
                depth = cutlass.Float32(history_data[w, 15, slot])
                for corner in cutlass.range_constexpr(4):
                    v = (cutlass.Float32(inputs[w, slot, corner])).bitcast(cutlass.Int32)
                    if v >= 0:
                        for k in cutlass.range_constexpr(3):
                            point[k] = cutlass.Float32(trial[w, v, k])
                            material[k] = 0.0
                        if cutlass.const_expr(dofs != 0):
                            if v >= soft:
                                assert body_points is not None
                                for k in cutlass.range_constexpr(3):
                                    material[k] = body_points[
                                        v - soft, k, w
                                    ]
                            if cutlass.const_expr(analytic):
                                owner = (
                                    cutlass.Int32(
                                        history_data[
                                            w, 16 + corner, slot
                                        ]
                                    )
                                    - 1
                                )
                                if owner >= 0:
                                    for k in cutlass.range_constexpr(3):
                                        material[k] = history_data[
                                            w, 20 + 3 * corner + k, slot
                                        ]
                                    transform_point(
                                        body_trial,
                                        w,
                                        owner,
                                        material,
                                        point,
                                        dofs == 12,
                                    )
                        depth -= cutlass.Float32(inputs[w, slot, 4 + corner]) * dot(normal, point)
                        _point_step(w, v, point, material, dofs, step, integers, trial, displacement, body_mode, body_trial, body_basis)
                        for k in cutlass.range_constexpr(3):
                            delta[k] += (
                                cutlass.Float32(inputs[w, slot, 4 + corner]) * step[k]
                            )
                for k in cutlass.range_constexpr(3):
                    force[k] = cutlass.Float32(inputs[w, slot, 8 + k])
                    for j in cutlass.range_constexpr(3):
                        force[k] -= (
                            inputs[w, slot, 11 + sym_index(k, j, 3)]
                            * delta[j]
                        )
                project_recovered_force(
                    normal, history_data[w, 12, slot], force
                )
                for k in cutlass.range_constexpr(3):
                    value = cutlass.Float32(0)
                    value = force[k]
                    if (
                        integers[
                            w, Field.contact_area_enabled
                        ]
                        != 0
                    ):
                        value = value / max(
                            cutlass.Float32(area_weight[w, slot]), 1e-30
                        )
                    inputs[w, slot, 17 + k] = value


@cute.kernel
def _planes(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, integers: cute.Tensor, trial: cute.Tensor, displacement: cute.Tensor, scalars: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_compliance: cute.Tensor, plane_tangent: cute.Tensor, plane_recovered: cute.Tensor, body_mode: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_basis: Optional[cute.Tensor], body_prior: Optional[cute.Tensor]):
    if cutlass.const_expr(dofs != 0):
        assert body_points is not None and body_mode is not None and body_trial is not None
    if cutlass.const_expr(analytic):
        assert body_prior is not None
    block = cute.arch.block_idx()[0]
    w = cute.arch.block_idx()[1]
    lane = cute.arch.thread_idx()[0]
    v = block * 128 + lane
    if v < cute.size(trial, mode=[1]):
        soft = cute.size(trial, mode=[1])
        if cutlass.const_expr(dofs != 0):
            soft = cutlass.Int32(integers[w, Field.soft_vertex_count])
        for p in cutlass.range(cute.size(plane_table, mode=[1])):
            if plane_active[p, v, w] != 0:
                (
                    normal,
                    point,
                    previous,
                    material,
                    step,
                    lam,
                    slip,
                    force,
                ) = local_arrays(8)
                for k in cutlass.range_constexpr(3):
                    normal[k] = plane_table[w, p, k]
                    point[k] = cutlass.Float32(trial[w, v, k])
                    previous[k] = scalars[
                        w,
                        integers[w, Field.old_q]
                        + 3 * v
                        + k,
                    ]
                    material[k] = 0.0
                    lam[k] = plane_state[p, v, k, w]
                if cutlass.const_expr(dofs != 0):
                    if v >= soft:
                        assert body_points is not None
                        for k in cutlass.range_constexpr(3):
                            material[k] = cutlass.Float32(body_points[v - soft, k, w])
                        if cutlass.const_expr(analytic):
                            if cutlass.Float32(plane_state[p, v, 7, w]) > 0:
                                body = integers[
                                    w,
                                    integers[
                                        w, Field.vertex_body
                                    ]
                                    + v,
                                ]
                                for k in cutlass.range_constexpr(3):
                                    material[k] = plane_state[
                                        p, v, 4 + k, w
                                    ]
                                transform_point(
                                    body_trial,
                                    w,
                                    body,
                                    material,
                                    point,
                                    dofs == 12,
                                )
                                transform_point(
                                    body_prior,
                                    w,
                                    body,
                                    material,
                                    previous,
                                    dofs == 12,
                                )
                _point_step(w, v, point, material, dofs, step, integers, trial, displacement, body_mode, body_trial, body_basis)
                for k in cutlass.range_constexpr(3):
                    slip[k] = point[k] - previous[k]

                mu = cutlass.Float32(plane_table[w, p, 8])
                depth = (cutlass.Float32(plane_table[w, p, 3]) + cutlass.Float32(scalars[w, cutlass.Int32(integers[w, Field.collision_thickness]) + v])) - dot(normal, point)
                area = cutlass.Float32(1.0)
                if integers[w, Field.contact_area_enabled] != 0:
                    area = scalars[w, integers[w, Field.contact_area] + v]
                st = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                hessian = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float32)
                for j in cutlass.range_constexpr(2):
                    st[j] = area * cutlass.Float32(plane_tangent[p,v,j,w])
                fn, ns = projected_force(
                    normal,
                    slip,
                    lam,
                    depth,
                    mu,
                    force,
                    integers[w, Field.contact_normal_form],
                    area * cutlass.Float32(plane_compliance[p, v, w]),
                    st, hessian,
                )
                active = fn > 0
                eta = cutlass.Float32(0.0)
                if active and ns < 0:
                    eta = cutlass.Float32(plane_table[w, p, 9])
                nd = dot(normal, step)
                for k in cutlass.range_constexpr(3):
                    force[k] -= (
                        eta * ns * normal[k]
                        + eta * nd * normal[k]
                    )
                for k in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(3):
                        force[k] -= hessian[k,j]*step[j]
                project_recovered_force(normal, mu, force)
                for k in cutlass.range_constexpr(3):
                    plane_recovered[p, v, k, w] = force[k]


@variants(*CONFIGS)
@cute.jit
def mesh(
    dofs: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    integers: cute.Tensor,
    trial: cute.Tensor,
    displacement: cute.Tensor,
    status: cute.Tensor,
    history_rows: cute.Tensor,
    history_state: cute.Tensor,
    history_data: cute.Tensor,
    inputs: cute.Tensor,
    area_weight: cute.Tensor,
    body_mode: Optional[cute.Tensor],
    body_trial: Optional[cute.Tensor],
    body_points: Optional[cute.Tensor],
    body_basis: Optional[cute.Tensor],
    stream: cuda.CUstream,
):
    if cute.size(status, mode=[0]) > 0 and cute.size(history_rows, mode=[1]) > 0:
        _mesh(dofs, analytic, integers, trial, displacement, status, history_rows, history_state, history_data, inputs, area_weight, body_mode, body_trial, body_points, body_basis).launch(grid=[min(cute.ceil_div(cute.size(history_rows, mode=[1]), 128), max(8, 128 // cute.size(status, mode=[0]))), cute.size(status, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@variants(*CONFIGS)
@cute.jit
def planes(
    dofs: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    integers: cute.Tensor,
    trial: cute.Tensor,
    displacement: cute.Tensor,
    scalars: cute.Tensor,
    plane_table: cute.Tensor,
    plane_active: cute.Tensor,
    plane_state: cute.Tensor,
    plane_depth: cute.Tensor,
    plane_compliance: cute.Tensor,
    plane_tangent: cute.Tensor,
    plane_recovered: cute.Tensor,
    body_mode: Optional[cute.Tensor],
    body_trial: Optional[cute.Tensor],
    body_points: Optional[cute.Tensor],
    body_basis: Optional[cute.Tensor],
    body_prior: Optional[cute.Tensor],
    stream: cuda.CUstream,
):
    if cute.size(trial, mode=[0]) > 0 and cute.size(trial, mode=[1]) > 0:
        _planes(dofs, analytic, integers, trial, displacement, scalars, plane_table, plane_active, plane_state, plane_depth, plane_compliance, plane_tangent, plane_recovered, body_mode, body_trial, body_points, body_basis, body_prior).launch(grid=[cute.ceil_div(cute.size(trial, mode=[1]), 128), cute.size(trial, mode=[0]), 1], block=[128, 1, 1], stream=stream)

def aot_exports():
    for function in (mesh, planes):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "contact_recovery_" + function.__name__ + "_" + suffix


def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    int_names = {"integers", "status", "history_rows", "plane_active", "body_mode"}
    ranks = {
        "mesh": {'body_mode': 1, 'body_trial': 3, 'body_points': 3, 'body_basis': 4, 'integers': 2, 'trial': 3, 'displacement': 3, 'status': 2, 'history_rows': 2, 'history_state': 3, 'history_data': 3, 'inputs': 3, 'area_weight': 2},
        "planes": {'body_mode': 1, 'body_trial': 3, 'body_points': 3, 'body_basis': 4, 'body_prior': 3, 'integers': 2, 'trial': 3, 'displacement': 3, 'scalars': 2, 'plane_table': 3, 'plane_active': 3, 'plane_state': 4, 'plane_depth': 3, 'plane_compliance': 3, 'plane_tangent': 4, 'plane_recovered': 4},
    }
    values = list(choices)
    for name, parameter in list(inspect.signature(function, eval_str=True).parameters.items())[len(choices):]:
        annotation = parameter.annotation
        members = get_args(annotation)
        if type(None) in members:
            needed = (choices[0] == 12 if name == "body_basis"
                      else choices[1] if name == "body_prior" else choices[0] != 0)
            if not needed:
                values.append(None)
                continue
            annotation, = (member for member in members if member is not type(None))
        if annotation is cute.Tensor:
            rank = ranks[function.__name__][name]
            dtype = cutlass.Int32 if name in int_names else cutlass.Float32
            values.append(cute.runtime.make_fake_tensor(
                dtype, tuple(cute.sym_int32() for _ in range(rank)),
                tuple(cute.sym_int64() if i < rank - 1 else 1 for i in range(rank)),
            ))
        elif annotation is cuda.CUstream:
            values.append(make_fake_stream())
        else:
            raise TypeError(f"Unsupported recovery argument: {function.__name__}.{name}")
    return tuple(values)
