"""Plane history takes recovered forces, independently of penalty activation."""
import sys

sys.path.insert(0, 'src')
import numpy as np
import tilelang.language.common as T
from vertex_lab.aot.backend import jit
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.solver.data import IntegrationData
from vertex_lab.solver.vertex_kernels import VertexCompleteAlgo


def context(I, F, Status, Table, Active, State, Depth, Recovered, Normals):
    owner = VertexCompleteAlgo()
    owner.integration = IntegrationData(integers=I, scalars=F, status=Status)
    owner.plane = PlaneStateData(table=Table, active=Active, state=State,
                                depth=Depth, recovered=Recovered, previous_normals=Normals)
    return owner


@jit
def program(prediction=False):
    @T.prim_func
    def main(
        I: T.Tensor((8, 64), 'int32'),
        F: T.Tensor((8, 4), 'float32'),
        Q: T.Tensor((8, 3), 'float32'),
        Status: T.Tensor((8, 3), 'int32'),
        Table: T.Tensor((8, 1, 16), 'float32'),
        Active: T.Tensor((1, 1, 8), 'int32'),
        State: T.Tensor((1, 1, 4, 8), 'float32'),
        Depth: T.Tensor((1, 1, 8), 'float32'),
        Recovered: T.Tensor((1, 1, 3, 8), 'float32'),
        Normals: T.Tensor((8, 1, 3), 'float32'),
    ):
        owner = context(I, F, Status, Table, Active, State, Depth, Recovered, Normals)
        with T.Kernel(8, threads=32) as w:
            if T.get_thread_binding() == 0:
                layout = T.alloc_local((64,), 'int32')
                for k in T.unroll(64):
                    layout[k] = I[w, k]
                point = T.alloc_local((3,), 'float32')
                live = T.alloc_local((1,), 'int32')
                for k in T.unroll(3):
                    point[k] = Q[w, k]
                owner.complete_plane(layout, prediction, point, 0, w, live, None, None)
    return main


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
    depth = np.full((1, 1, 8), .0001, np.float32)
    recovered = np.zeros((1, 1, 3, 8), np.float32)
    recovered[0, 0, 0, 1::2] = .025
    recovered[0, 0, 2, 1::2] = .125
    expected = state.copy()
    expected[:, :, :3] = recovered
    thickness = np.tile(np.array([0, .0005], np.float32), 4)
    penetration = thickness - q[:, 2]
    effective = np.where(penetration < 0, penetration, penetration - depth[0, 0])
    expected[0, 0, 3] += np.where(.4 + 1000 * effective > 0,
                                          1000 * np.maximum(penetration, 0), 0)
    layout = np.zeros((8, 64), np.int32); layout[:, Field.collision_thickness] = 3
    scalars = np.zeros((8, 4), np.float32); scalars[:, 3] = thickness
    arrays = [layout, scalars, q,
              np.zeros((8, 3), np.int32), table, np.ones((1, 1, 8), np.int32),
              state, depth, recovered, np.zeros((8, 1, 3), np.float32)]
    tensors = [gpu.tensor(x, device='cuda') for x in arrays]
    program()(*tensors)
    np.testing.assert_array_equal(tensors[6].numpy(), expected)
    assert not np.any(tensors[3].numpy())
    print('PASS: 8 plane cases; recovered force, penalty growth, retirement')


def check_activation():
    # Search margin and a frozen old sample must not activate a distant anchor.
    q=np.zeros((8,3),np.float32)
    q[:,2]=[.0004,.0008,.0008,.0011,.00049,.00051,.00149,.00151]
    thickness=np.array([0,0,.0005,.0005,0,0,.001,.001],np.float32)
    layout=np.zeros((8,64),np.int32)
    layout[:,Field.collision_thickness]=3
    layout[:,Field.particle_flags]=63;layout[:,63]=1
    scalars=np.zeros((8,4),np.float32);scalars[:,2]=.0001;scalars[:,3]=thickness
    table=np.zeros((8,1,16),np.float32)
    table[:,0,2]=1;table[:,0,3]=.0005;table[:,0,14]=.003;table[:,0,15]=1
    arrays=[layout,scalars,q,np.zeros((8,3),np.int32),table,np.zeros((1,1,8),np.int32),
            np.zeros((1,1,4,8),np.float32),np.zeros((1,1,8),np.float32),
            np.zeros((1,1,3,8),np.float32),np.zeros((8,1,3),np.float32)]
    tensors=[gpu.tensor(x,device='cuda') for x in arrays];program()(*tensors)
    np.testing.assert_array_equal(tensors[5].numpy().ravel(),[1,0,1,0,1,0,1,0])
    admitted=tensors[5].numpy().copy()
    tensors[2][:,2]=.02
    program()(*tensors)
    np.testing.assert_array_equal(tensors[5].numpy(),admitted)
    program(True)(*tensors)
    np.testing.assert_array_equal(tensors[5].numpy(),0)
    tensors[2].copy_(q)
    program()(*tensors)
    np.testing.assert_array_equal(tensors[5].numpy(),admitted)
    print('PASS: plane radius birth, within-step retention beyond margin, next-step reset and re-entry')


if __name__ == '__main__':
    main()
    check_activation()
