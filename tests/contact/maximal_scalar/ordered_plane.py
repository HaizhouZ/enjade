"""Rigid plane row publication on the nonanalytic pad fixture's accepted geometry."""
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.common.fields import Field
from vertex_lab.common.views import view
from surface_gap_vertex import _complete_plane


@cute.kernel
def _admit(prediction: cutlass.Constexpr, arg_integration_anchor: cute.Tensor,
           arg_integration_positions: cute.Tensor, arg_integration_integers: cute.Tensor,
           arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor,
           arg_plane_active: cute.Tensor, arg_plane_counts: cute.Tensor, arg_plane_depth: cute.Tensor,
           arg_plane_previous_normals: cute.Tensor, arg_plane_recovered: cute.Tensor,
           arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor, layer: cutlass.Float32,
           soft: cutlass.Int32):
    world = cute.arch.block_idx()[1]
    vertex = soft + cute.arch.block_idx()[0] * 64 + cute.arch.thread_idx()[0]
    if vertex < cute.size(arg_integration_anchor, mode=[1]):
        ints = arg_integration_integers
        layout = view(ints, (cute.size(ints,mode=[1]),), offset=world*cute.get(ints.stride,mode=[0]), dtype=cutlass.Int32)
        point = cute.make_rmem_tensor((3,), cutlass.Float32)
        live = cute.make_rmem_tensor((1,), cutlass.Int32)
        for k in cutlass.range_constexpr(3):
            point[k] = arg_integration_positions[world,vertex,k]
        _complete_plane(layout, prediction, point, vertex, world, live, None, None,
                        admission_position=arg_integration_anchor, layer_bound=layer,
                        arg_integration_integers=ints, arg_integration_scalars=arg_integration_scalars,
                        arg_integration_status=arg_integration_status, arg_plane_active=arg_plane_active,
                        arg_plane_depth=arg_plane_depth, arg_plane_previous_normals=arg_plane_previous_normals,
                        arg_plane_recovered=arg_plane_recovered, arg_plane_state=arg_plane_state,
                        arg_plane_table=arg_plane_table)
        if live[0] != 0:
            cute.arch.atomic_add(arg_plane_counts.iterator + world*cute.get(arg_plane_counts.stride,mode=[0]), live[0])


@cute.jit
def admit(prediction: cutlass.Constexpr, arg_integration_anchor: cute.Tensor,
          arg_integration_positions: cute.Tensor, arg_integration_integers: cute.Tensor,
          arg_integration_scalars: cute.Tensor, arg_integration_status: cute.Tensor,
          arg_plane_active: cute.Tensor, arg_plane_counts: cute.Tensor, arg_plane_depth: cute.Tensor,
          arg_plane_previous_normals: cute.Tensor, arg_plane_recovered: cute.Tensor,
          arg_plane_state: cute.Tensor, arg_plane_table: cute.Tensor, layer: cutlass.Float32,
          soft: cutlass.Int32, stream: cuda.CUstream):
    _admit(prediction,arg_integration_anchor,arg_integration_positions,arg_integration_integers,
           arg_integration_scalars,arg_integration_status,arg_plane_active,arg_plane_counts,arg_plane_depth,
           arg_plane_previous_normals,arg_plane_recovered,arg_plane_state,arg_plane_table,layer,soft).launch(
               grid=(cute.ceil_div(cute.size(arg_integration_anchor,mode=[1])-soft,64),
                     cute.size(arg_integration_anchor,mode=[0]),1),block=(64,1,1),stream=stream)
