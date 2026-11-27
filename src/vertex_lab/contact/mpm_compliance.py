# SPDX-License-Identifier: Apache-2.0
"""Compose geometric contact Jacobians into compact MPM solve coordinates."""
from typing import Optional
import cutlass
from cutlass import cute
from vertex_lab.common.fields import Field

@cute.jit
def _mpm_compliance(world, ids, weights, normal, points, dofs, mapped, embedding_weights, grid_ids, layout, *, arg_assembly_data_bulk_diagonal: cute.Tensor, arg_body_trial: Optional[cute.Tensor], arg_integration_integers: cute.Tensor, arg_integration_trial: cute.Tensor):
    soft = cutlass.Int32(arg_integration_integers[world, Field.soft_vertex_count])
    bases = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Int32)
    jac = cute.make_rmem_tensor(cute.make_layout((16, 6)), cutlass.Float32)
    widths = cute.make_rmem_tensor(cute.make_layout((16,)), cutlass.Int32)
    grid_count = cute.size(grid_ids, mode=[0])
    surface_count = cute.size(mapped, mode=[0])
    for c in cutlass.range_constexpr(4):
        for part in cutlass.range_constexpr(4):
            t = 4 * c + part
            bases[t], widths[t] = -1, 3
            for j in cutlass.range_constexpr(6):
                jac[t, j] = 0.0
            vertex = ids[c]
            if vertex >= 0 and vertex < soft:
                node = cutlass.Int32(-1)
                scale = cutlass.Float32(0.0)
                if vertex >= grid_count and vertex < grid_count + surface_count:
                    proxy = vertex - grid_count
                    node = cutlass.Int32(mapped[proxy, part])
                    scale = weights[c] * cutlass.Float32(embedding_weights[proxy, part])
                elif vertex >= grid_count + surface_count and part == 0:
                    node = cutlass.Int32(layout[0]) + vertex - grid_count - surface_count
                    scale = weights[c]
                if node >= 0:
                    bases[t] = 3 * node
                    for j in cutlass.range_constexpr(3):
                        jac[t, j] = scale * normal[j]
            elif cutlass.const_expr(dofs == 6):
                if vertex >= soft and part == 0:
                    assert arg_body_trial is not None
                    body = cutlass.Int32(arg_integration_integers[world, cutlass.Int32(arg_integration_integers[world, Field.vertex_body]) + vertex])
                    bases[t] = 3 * cutlass.Int32(layout[1]) + 6 * body
                    widths[t] = 6
                    for j in cutlass.range_constexpr(3):
                        a, b = (j + 1) % 3, (j + 2) % 3
                        jac[t, j] = weights[c] * normal[j]
                        jac[t, 3 + j] = weights[c] * ((points[c, a] - cutlass.Float32(arg_body_trial[world, body, a])) * normal[b] - (points[c, b] - cutlass.Float32(arg_body_trial[world, body, b])) * normal[a])
    result = cutlass.Float32(0.0)
    for t in cutlass.range_constexpr(16):
        unique = cutlass.Boolean(bases[t] >= 0)
        for prior in cutlass.range_constexpr(t):
            if bases[prior] == bases[t]:
                unique = False
        if unique:
            for j in cutlass.range_constexpr(6):
                if j < widths[t]:
                    value = cutlass.Float32(0.0)
                    for other in cutlass.range_constexpr(16):
                        if bases[other] == bases[t]:
                            value += jac[other, j]
                    diagonal = cutlass.Float32(arg_assembly_data_bulk_diagonal[world, bases[t] + j])
                    if diagonal > 0:
                        result += value * value / diagonal
    return result

