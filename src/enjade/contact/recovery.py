"""Recover contact forces from the completed, frozen primal linear system."""
from __future__ import annotations

from typing import Optional
import cutlass
from cutlass import cute
from enjade.aot.declarations import kernel_launcher, kernel_exports, tensor_arguments, variants
from enjade.common.fields import Field
from enjade.contact.views import contact_layout
from enjade.common.math import dot, sym_index
from enjade.common.views import local_arrays
from enjade.contact.response import plane_width, plane_predictor, plane_boundary, affine_point_jacobian, projected_force, project_recovered_force
from enjade.contact.geometry import mesh_witness, plane_witness

CONFIGS = ((0, False), (6, False), (6, True), (12, False), (12, True))

@cute.jit
def _point_step(w, v, point, material, dofs: cutlass.Constexpr, out, integers: cute.Tensor, soft, displacement: cute.Tensor, body_mode: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_basis: Optional[cute.Tensor]):
    out.fill(0.)
    if v < soft:
        for k in cutlass.range_constexpr(3):
            out[k] = cutlass.Float32(displacement[v, k, w])
    elif cutlass.const_expr(dofs != 0):
        assert body_mode is not None and body_trial is not None
        body = cutlass.Int32(integers[w, cutlass.Int32(integers[w, Field.vertex_body]) + v])
        if cutlass.Int32(body_mode[body]) == 0:
            if cutlass.const_expr(dofs == 12):
                assert body_basis is not None
                for k in cutlass.range_constexpr(3):
                    for j in cutlass.range_constexpr(12):
                        coefficient = affine_point_jacobian(body_basis, w, body, material, k, j)
                        out[k] += coefficient * displacement[soft + 4 * body + j // 3, j % 3, w]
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
def _mesh(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, integers: cute.Tensor, trial: cute.Tensor, displacement: cute.Tensor, status: cute.Tensor, history_rows: cute.Tensor, history_state: cute.Tensor, history_data: cute.Tensor, inputs: cute.Tensor, predictor: cute.Tensor, area_weight: cute.Tensor, body_mode: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_basis: Optional[cute.Tensor]):
    block, w = cute.arch.block_idx()[:2]
    soft = integers[w, Field.soft_vertex_count] if cutlass.const_expr(dofs != 0) else cute.size(trial, mode=[1])
    count = min(status[w, 1], cute.size(history_rows, mode=[1]))
    for row in cutlass.range(block * 128 + cute.arch.thread_idx()[0], count, cute.arch.grid_dim()[0] * 128):
        slot = cutlass.Int32(history_rows[w, row])
        if slot >= 0:
            delta, force, normal, point, material, step = local_arrays(6)
            for k in cutlass.range_constexpr(3):
                delta[k] = 0.0
                normal[k] = history_state[w, slot, 4 + k]
            for corner in cutlass.range_constexpr(4):
                v = (cutlass.Float32(inputs[w, slot, corner])).bitcast(cutlass.Int32)
                if v >= 0:
                    mesh_witness(w, v, soft, dofs, analytic, trial, body_points, body_trial,
                                 history_data, slot, corner, point, material)
                    _point_step(w, v, point, material, dofs, step, integers, soft, displacement, body_mode, body_trial, body_basis)
                    weight = inputs[w, slot, 4 + corner]
                    delta.store(delta.load() + step.load() * weight)
            for k in cutlass.range_constexpr(3):
                force[k] = inputs[w, slot, 8 + k]
                for j in cutlass.range_constexpr(3):
                    force[k] -= inputs[w, slot, 11 + sym_index(k, j, 3)] * delta[j]
            if cute.size(predictor, mode=[1]) == 8:
                load = dot(normal, force)
                for k in cutlass.range_constexpr(3):
                    predictor[w, k, slot] = force[k] - load * normal[k]
                for k in cutlass.range_constexpr(4):
                    predictor[w, 3+k, slot] = inputs[w, slot, k]
                predictor[w, 7, slot] = 1.0
            frozen = cutlass.Float32(-1.0)
            if integers[w, Field.freeze_friction_recovery] != 0:
                load = cutlass.Float32(0.0)
                for k in cutlass.range_constexpr(3):
                    load += normal[k] * history_state[w, slot, k]
                frozen = max(load, 0.0) * history_state[w, slot, 7]
                if integers[w, Field.contact_area_enabled] != 0:
                    frozen *= area_weight[w, slot]
            project_recovered_force(normal, history_data[w, 12, slot], force, frozen)
            for k in cutlass.range_constexpr(3):
                value = force[k]
                if integers[w, Field.contact_area_enabled] != 0:
                    value /= max(area_weight[w, slot], 1e-30)
                inputs[w, slot, 17 + k] = value


@cute.kernel
def _planes(dofs: cutlass.Constexpr, analytic: cutlass.Constexpr, integers: cute.Tensor, trial: cute.Tensor, displacement: cute.Tensor, scalars: cute.Tensor, plane_table: cute.Tensor, plane_active: cute.Tensor, plane_state: cute.Tensor, plane_depth: cute.Tensor, plane_compliance: cute.Tensor, plane_tangent: cute.Tensor, plane_recovered: cute.Tensor, plane_vertices: cute.Tensor, body_mode: Optional[cute.Tensor], body_trial: Optional[cute.Tensor], body_points: Optional[cute.Tensor], body_basis: Optional[cute.Tensor], body_prior: Optional[cute.Tensor]):
    block, w = cute.arch.block_idx()[:2]
    v = block * 128 + cute.arch.thread_idx()[0]
    count = cute.size(plane_vertices, mode=[0])
    if v < (count if count else cute.size(trial, mode=[1])):
        if count:
            v = plane_vertices[v]
        soft = integers[w, Field.soft_vertex_count] if cutlass.const_expr(dofs != 0) else cute.size(trial, mode=[1])
        for p in cutlass.range(cute.size(plane_table, mode=[1])):
            if plane_active[p, v, w] != 0:
                normal, point, previous, material, step, lam, slip, force = local_arrays(8)
                for k in cutlass.range_constexpr(3):
                    normal[k] = plane_table[w, p, k]
                    previous[k] = scalars[w, integers[w, Field.old_q] + 3 * v + k]
                    lam[k] = plane_state[p, v, k, w]
                plane_witness(w, v, soft, dofs, analytic, trial, body_points, body_trial, integers,
                              plane_state, p, point, material, body_prior, previous)
                _point_step(w, v, point, material, dofs, step, integers, soft, displacement, body_mode, body_trial, body_basis)
                slip.store(point.load() - previous.load())

                mu = cutlass.Float32(plane_table[w, p, 8])
                depth = (plane_boundary(plane_table, w, p, v, soft) + cutlass.Float32(scalars[w, cutlass.Int32(integers[w, Field.collision_thickness]) + v])) - dot(normal, point)
                area = cutlass.Float32(1.0)
                if integers[w, Field.contact_area_enabled] != 0:
                    area = scalars[w, integers[w, Field.contact_area] + v]
                st, = local_arrays(1, (2,), cutlass.Float32)
                hessian = cute.make_rmem_tensor(cute.make_layout((3,3)), cutlass.Float32)
                for j in cutlass.range_constexpr(2):
                    st[j] = area * cutlass.Float32(plane_tangent[p,v,j,w])
                fn, ns = projected_force(normal, slip, lam, depth, mu, force,
                                         integers[w, Field.contact_normal_form],
                                         area * plane_compliance[p, v, w], st, hessian, plane_width(integers, w, v), plane_predictor(plane_state, p, v, w))
                eta = plane_table[w, p, 9] if fn > 0 and ns < 0 else cutlass.Float32(0)
                nd = dot(normal, step)
                for k in cutlass.range_constexpr(3):
                    force[k] -= eta * ns * normal[k] + eta * nd * normal[k]
                    for j in cutlass.range_constexpr(3):
                        force[k] -= hessian[k, j] * step[j]
                if cute.size(plane_state, mode=[2]) == 12:
                    for k in cutlass.range_constexpr(3):
                        plane_state[p, v, 8+k, w] = force[k]
                    plane_state[p, v, 11, w] = cutlass.Float32(v < soft)
                frozen = max(dot(normal, lam), 0.0) if integers[w, Field.freeze_friction_recovery] != 0 else cutlass.Float32(-1.0)
                project_recovered_force(normal, mu, force, frozen)
                for k in cutlass.range_constexpr(3):
                    plane_recovered[p, v, k, w] = force[k]


@variants(*CONFIGS)
@kernel_launcher(_mesh)
@cute.jit
def mesh(*args):
    a = mesh.arguments(*args)
    if cute.size(a.status, mode=[0]) > 0 and cute.size(a.history_rows, mode=[1]) > 0:
        _mesh(*args[:-1]).launch(
            grid=[min(cute.ceil_div(cute.size(a.history_rows, mode=[1]), 128), max(8, 128 // cute.size(a.status, mode=[0]))), cute.size(a.status, mode=[0]), 1], block=[128, 1, 1], stream=a.stream)

@variants(*CONFIGS)
@kernel_launcher(_planes)
@cute.jit
def planes(*args):
    a = planes.arguments(*args)
    worlds, n = a.trial.shape[:2]
    count = cute.size(a.plane_vertices, mode=[0])
    if n > 0 and worlds > 0:
        _planes(*args[:-1]).launch(
            grid=[cute.ceil_div(count if count else n, 128), worlds, 1],
            block=[128, 1, 1], stream=a.stream)


def aot_exports():
    return kernel_exports("contact_recovery", mesh, planes)


def aot_arguments(function, choices):
    def enabled(name):
        if name == "body_basis":
            return choices[0] == 12
        if name == "body_prior":
            return choices[1]
        return choices[0] != 0

    return tensor_arguments(function, choices, contact_layout, enabled)
