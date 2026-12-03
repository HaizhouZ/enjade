"""Native AOT body-box support variants for the spatial DAT search.

These exports preserve the VT/EE refit, group-query and small-tree grow
interfaces of contact.dat_search. They use the coordinate box for both cloth
and rigid vertices, including all six face diagonals, in the model's existing
length units. This module only supplies explicit search kernels; the caller
must bind these variants into its own search table and retain all other stages.
The default contact search always uses its original support bounds.
Analytic variants are compiled for migration work; spatial row assembly does
not yet support analytic candidates and the public experimental path rejects them.
"""
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.aot.declarations import variants
from vertex_lab.contact import dat_search

@variants((0, True, 128, True, False), (1, True, 128, True, False),
          (0, True, 128, True, True), (1, True, 128, True, True))
@cute.jit
def refit(
    kind: cutlass.Constexpr,
    leaf: cutlass.Constexpr,
    tile: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_ArgAllLevel: cute.Tensor,
    arg_Bounds: cute.Tensor,
    arg_Dop: cute.Tensor,
    arg_Tree: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    predict: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cute.size(arg_ArgAllLevel, mode=[0]) > 0 and cute.size(arg_ArgAllLevel, mode=[0]) > 0:
        dat_search._refit(kind, leaf, tile, curved, analytic, True, arg_ArgAllLevel, arg_Bounds, arg_Dop, arg_Tree, arg_data_query_sizes, arg_data_search_delta, arg_integration_integers, arg_integration_positions, arg_integration_scalars, predict).launch(grid=[max(1, cute.ceil_div(cute.size(arg_ArgAllLevel, mode=[1]), tile)), cute.size(arg_ArgAllLevel, mode=[0]), 1], block=[tile, 1, 1], stream=stream)

@variants((0, True, False), (1, True, False), (0, True, True), (1, True, True))
@cute.jit
def group_query(
    kind: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_Bounds: cute.Tensor,
    arg_Dop: cute.Tensor,
    arg_QueryPlan: cute.Tensor,
    arg_Wide: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_node_dirty: cute.Tensor,
    arg_data_query_rows: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    arg_integration_scalars: cute.Tensor,
    arg_integration_settings: cute.Tensor,
    arg_integration_status: cute.Tensor,
    jobs: cutlass.Int32,
    node_offset: cutlass.Int32,
    slack: cutlass.Float32,
    predict: cutlass.Int32,
    stream: cuda.CUstream,
):
    if jobs > 0 and cute.size(arg_integration_integers, mode=[0]) > 0:
        dat_search._group_query(kind, curved, analytic, True, arg_Bounds, arg_Dop, arg_QueryPlan, arg_Wide, arg_data_control, arg_data_node_dirty, arg_data_query_rows, arg_data_query_sizes, arg_data_search_delta, arg_data_vertex_dirty, arg_integration_integers, arg_integration_positions, arg_integration_scalars, arg_integration_settings, arg_integration_status, jobs, node_offset, slack, predict).launch(grid=[cute.ceil_div(jobs, 16), cute.size(arg_integration_integers, mode=[0]), 1], block=[128, 1, 1], stream=stream)

@variants((0, True, False), (1, True, False), (0, True, True), (1, True, True))
@cute.jit
def query_grow_small(
    kind: cutlass.Constexpr,
    curved: cutlass.Constexpr,
    analytic: cutlass.Constexpr,
    arg_Bounds: cute.Tensor,
    arg_Dop: cute.Tensor,
    arg_Leaf: cute.Tensor,
    arg_LevelRanges: cute.Tensor,
    arg_Levels: cute.Tensor,
    arg_Tree: cute.Tensor,
    arg_data_control: cute.Tensor,
    arg_data_node_dirty: cute.Tensor,
    arg_data_query_sizes: cute.Tensor,
    arg_data_search_delta: cute.Tensor,
    arg_data_vertex_dirty: cute.Tensor,
    arg_integration_integers: cute.Tensor,
    arg_integration_positions: cute.Tensor,
    node_offset: cutlass.Int32,
    slack: cutlass.Float32,
    stream: cuda.CUstream,
):
    if cute.size(arg_Tree, mode=[0]) > 0 and 1 > 0:
        dat_search._query_grow_small(kind, curved, analytic, True, arg_Bounds, arg_Dop, arg_Leaf, arg_LevelRanges, arg_Levels, arg_Tree, arg_data_control, arg_data_node_dirty, arg_data_query_sizes, arg_data_search_delta, arg_data_vertex_dirty, arg_integration_integers, arg_integration_positions, node_offset, slack).launch(grid=[cute.size(arg_Tree, mode=[0]), 1, 1], block=[128, 1, 1], smem=cute.ceil_div(cute.size(arg_Tree, mode=[1]), 32) * 32 * 28, stream=stream)

def aot_exports():
    for function in (refit, group_query, query_grow_small):
        for selected in function.aot_choices:
            suffix = "_".join(str(choice).lower() for choice in selected)
            yield function, selected, "solver_hybrid_dat_search_" + function.__name__ + "_" + suffix


def aot_arguments(function, choices):
    source = {refit: dat_search.refit, group_query: dat_search.group_query,
              query_grow_small: dat_search.query_grow_small}[function]
    return dat_search.aot_arguments(source, choices)
