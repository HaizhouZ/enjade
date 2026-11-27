"""Plane history takes recovered forces, independently of penalty activation."""
import sys

sys.path.insert(0, 'src')
import numpy as np
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.solver.vertex_kernels import _complete_plane


@cute.kernel
def _probe(prediction: cutlass.Constexpr, I: cute.Tensor, F: cute.Tensor,
           Q: cute.Tensor, Status: cute.Tensor, Table: cute.Tensor,
           Active: cute.Tensor, State: cute.Tensor, Depth: cute.Tensor,
           Recovered: cute.Tensor, Normals: cute.Tensor):
    w = cute.arch.block_idx()[0]
    if cute.arch.thread_idx()[0] == 0:
        layout = cute.make_rmem_tensor(cute.make_layout((64,)), cutlass.Int32)
        for k in cutlass.range_constexpr(64):
            layout[k] = I[w, k]
        point = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        live = cute.make_rmem_tensor(cute.make_layout((1,)), cutlass.Int32)
        for k in cutlass.range_constexpr(3):
            point[k] = Q[w, k]
        _complete_plane(layout, prediction, point, 0, w, live, None, None,
            arg_integration_integers=I, arg_integration_scalars=F,
            arg_integration_status=Status, arg_plane_active=Active,
            arg_plane_depth=Depth, arg_plane_previous_normals=Normals,
            arg_plane_recovered=Recovered, arg_plane_state=State, arg_plane_table=Table)


@cute.jit
def _launch(prediction: cutlass.Constexpr, I: cute.Tensor, F: cute.Tensor,
            Q: cute.Tensor, Status: cute.Tensor, Table: cute.Tensor,
            Active: cute.Tensor, State: cute.Tensor, Depth: cute.Tensor,
            Recovered: cute.Tensor, Normals: cute.Tensor, stream: cuda.CUstream):
    _probe(prediction, I, F, Q, Status, Table, Active, State, Depth, Recovered,
           Normals).launch(grid=[cute.size(I, mode=[0]), 1, 1], block=[1, 1, 1], stream=stream)


_kernels = {}


def run(prediction, tensors):
    descriptors = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in tensors]
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    if prediction not in _kernels:
        _kernels[prediction] = cute.compile(_launch, prediction, *descriptors, stream)
    _kernels[prediction](*descriptors, stream)


def main():
    q = np.zeros((8, 3), np.float32)
    q[:, 2] = (np.arange(8, dtype=np.float32) - 3.5) * .001
    table = np.zeros((8, 1, 16), np.float32)
    table[:, 0, 2] = 1
    table[:, 0, 8] = .5
    table[:, 0, 10] = 1
    table[:, 0, 11] = 1000
    table[:, 0, 14] = -1  # Retire after publication; do not warmstart again.
    state = np.zeros((1, 1, 4, 8), np.float32)
    state[0, 0, 2] = .4
    state[0, 0, 3] = 1000
    depth = np.full((1, 1, 8), .006, np.float32)
    recovered = np.zeros((1, 1, 3, 8), np.float32)
    recovered[0, 0, 0, 1::2] = .025
    recovered[0, 0, 2, 1::2] = .125
    expected = state.copy()
    expected[:, :, :3] = recovered
    thickness = np.tile(np.array([0, .0005], np.float32), 4)
    penetration = thickness - q[:, 2]
    forms = np.array([1, 2, 1, 2, 1, 2, 1, 2], np.int32)
    effective = penetration
    expected[0, 0, 3] += np.where(.4 + 1000 * effective > 0,
                                          1000 * np.maximum(penetration, 0), 0)
    layout = np.zeros((8, 64), np.int32); layout[:, Field.collision_thickness] = 3
    layout[:, Field.contact_normal_form] = forms
    scalars = np.zeros((8, 4), np.float32); scalars[:, 3] = thickness
    arrays = [layout, scalars, q,
              np.zeros((8, 3), np.int32), table, np.ones((1, 1, 8), np.int32),
              state, depth, recovered, np.zeros((8, 1, 3), np.float32)]
    tensors = [gpu.tensor(x, device='cuda') for x in arrays]
    run(False, tensors)
    np.testing.assert_array_equal(tensors[6].numpy(), expected)
    assert not np.any(tensors[3].numpy())
    print('PASS: 8 plane cases; recovered force, penalty growth, retirement')


def check_activation():
    # Search margin and a frozen old sample must not activate a distant anchor.
    q=np.zeros((8,3),np.float32)
    q[:,2]=[.0004,.0008,.0008,.0011,.00049,.00051,.00149,.00151]
    thickness=np.array([0,0,.0005,.0005,0,0,.001,.001],np.float32)
    layout=np.zeros((8,64),np.int32)
    forms = np.array([2, 2, 1, 2, 1, 2, 2, 1], np.int32)
    layout[:,Field.contact_normal_form] = forms
    layout[:,Field.collision_thickness]=3
    layout[:,Field.particle_flags]=63;layout[:,63]=1
    scalars=np.zeros((8,4),np.float32);scalars[:,2]=.0001;scalars[:,3]=thickness
    table=np.zeros((8,1,16),np.float32)
    table[:,0,2]=1;table[:,0,3]=.0005;table[:,0,14]=.003;table[:,0,15]=1
    arrays=[layout,scalars,q,np.zeros((8,3),np.int32),table,np.zeros((1,1,8),np.int32),
            np.zeros((1,1,4,8),np.float32),np.zeros((1,1,8),np.float32),
            np.zeros((1,1,3,8),np.float32),np.zeros((8,1,3),np.float32)]
    tensors=[gpu.tensor(x,device='cuda') for x in arrays];run(False, tensors)
    np.testing.assert_array_equal(tensors[5].numpy().ravel(),[1,0,1,0,1,0,1,0])
    admitted=tensors[5].numpy().copy()
    expected_depth = np.zeros(8, np.float32)
    np.testing.assert_array_equal(tensors[7].numpy().ravel(), expected_depth)
    tensors[2][:,2]=.02
    run(False, tensors)
    np.testing.assert_array_equal(tensors[5].numpy(),admitted)
    run(True, tensors)
    np.testing.assert_array_equal(tensors[5].numpy(),0)
    tensors[2].copy_(q)
    run(False, tensors)
    np.testing.assert_array_equal(tensors[5].numpy(),admitted)
    print('PASS: plane radius birth, within-step retention beyond margin, next-step reset and re-entry')


if __name__ == '__main__':
    main()
    check_activation()
