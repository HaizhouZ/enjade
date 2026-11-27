# SPDX-License-Identifier: Apache-2.0
"""MPM bindings for the shared contact response kernels."""
from typing import Optional
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants
from vertex_lab.contact.contact_area import _evaluate_planes, _evaluate_mesh

@variants((0, False), (6, False), (6, True))
@cute.jit
def evaluate_planes(
    dofs: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_mpm_mapped: cute.Tensor, arg_mpm_weights: cute.Tensor, arg_mpm_grid_ids: cute.Tensor, arg_mpm_layout: cute.Tensor, arg_assembly_data_bulk_diagonal: cute.Tensor,
    arg_assembly_data_diagnostic: cute.Tensor,
    arg_body_basis: Optional[cute.Tensor],
    arg_body_points: Optional[cute.Tensor],
    arg_body_trial: Optional[cute.Tensor],
    arg_integration_integers: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    arg_plane_data_active: cute.Tensor,
    arg_plane_data_compliance: cute.Tensor,
    arg_plane_data_state: cute.Tensor,
    arg_plane_data_table: cute.Tensor,
    arg_plane_data_tangent_compliance: cute.Tensor,
    stream: cuda.CUstream,
):
    _evaluate_planes(dofs, analytic, arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout, arg_assembly_data_bulk_diagonal, arg_assembly_data_diagnostic, arg_body_basis, arg_body_points, arg_body_trial, arg_integration_integers, arg_integration_trial, arg_plane_data_active, arg_plane_data_compliance, arg_plane_data_state, arg_plane_data_table, arg_plane_data_tangent_compliance).launch(grid=[cute.ceil_div(cute.size(arg_integration_trial, mode=[1]), 128), cute.size(arg_integration_trial, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@variants((0, False), (6, False), (6, True))
@cute.jit
def evaluate_mesh(
    dofs: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_area_weight: cute.Tensor,
    arg_mpm_mapped: cute.Tensor,
    arg_mpm_weights: cute.Tensor,
    arg_mpm_grid_ids: cute.Tensor,
    arg_mpm_layout: cute.Tensor,
    arg_assembly_data_bulk_diagonal: cute.Tensor,
    arg_assembly_data_diagnostic: cute.Tensor,
    arg_body_basis: Optional[cute.Tensor],
    arg_body_points: Optional[cute.Tensor],
    arg_body_trial: Optional[cute.Tensor],
    arg_compliance: cute.Tensor,
    arg_history_data: cute.Tensor,
    arg_history_ids: cute.Tensor,
    arg_history_numeric_slots: cute.Tensor,
    arg_history_rows: cute.Tensor,
    arg_history_state: cute.Tensor,
    arg_history_weights: cute.Tensor,
    arg_inputs: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_status: cute.Tensor,
    arg_integration_trial: cute.Tensor,
    arg_tangent_compliance: cute.Tensor,
    stream: cuda.CUstream,
):
    _evaluate_mesh(dofs, analytic, arg_area_weight, arg_mpm_mapped, arg_mpm_weights, arg_mpm_grid_ids, arg_mpm_layout, arg_assembly_data_bulk_diagonal, arg_assembly_data_diagnostic, arg_body_basis, arg_body_points, arg_body_trial, arg_compliance, arg_history_data, arg_history_ids, arg_history_numeric_slots, arg_history_rows, arg_history_state, arg_history_weights, arg_inputs, arg_integration_integers, arg_integration_status, arg_integration_trial, arg_tangent_compliance).launch(grid=[min(cute.ceil_div(cute.size(arg_history_rows, mode=[1]), 128), max(1, 128 // cute.size(arg_integration_status, mode=[0]))), cute.size(arg_integration_status, mode=[0]), 1], block=[128, 1, 1], stream=stream)



def aot_exports():
    for function in (evaluate_planes, evaluate_mesh):
        for choices in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in choices)
            yield function, choices, "contact_mpm_response_" + function.__name__ + "_" + suffix

def aot_arguments(function, choices):
    import inspect
    from typing import get_args
    from vertex_lab.contact.contact_area import aot_arguments as common_arguments
    # Construct the common signature's arguments and insert the four MPM tensors.
    from vertex_lab.contact import contact_area
    base = contact_area.evaluate_planes if function is evaluate_planes else contact_area.evaluate_mesh
    values = list(common_arguments(base, choices))
    start = 2 if function is evaluate_planes else 3
    descriptors = ((2, cutlass.Int32), (2, cutlass.Float32), (1, cutlass.Int32), (1, cutlass.Int32))
    extra = [cute.runtime.make_fake_tensor(dtype, tuple(cute.sym_int32() for _ in range(rank)), (*[cute.sym_int64() for _ in range(rank - 1)], 1)) for rank, dtype in descriptors]
    values[start:start] = extra
    return tuple(values)
