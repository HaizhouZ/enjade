"""MPM composed compliance against an independent dense Jacobian oracle."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.contact.mpm_compliance import _mpm_compliance

@cute.kernel
def _probe(I: cute.Tensor, D: cute.Tensor, P: cute.Tensor, T: cute.Tensor, M: cute.Tensor, W: cute.Tensor, G: cute.Tensor, L: cute.Tensor, IDs: cute.Tensor, X: cute.Tensor, O: cute.Tensor):
    row = cute.arch.thread_idx()[0]
    if row < cute.size(IDs, mode=[0]):
        ids = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int32)
        weights = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        n = cute.make_rmem_tensor(cute.make_layout((3,)), cutlass.Float32)
        points = cute.make_rmem_tensor(cute.make_layout((4, 3)), cutlass.Float32)
        for c in cutlass.range_constexpr(4):
            ids[c], weights[c] = IDs[row, c], X[row, c]
            for k in cutlass.range_constexpr(3):
                points[c, k] = X[row, 7 + 3*c + k]
        for k in cutlass.range_constexpr(3):
            n[k] = X[row, 4+k]
        O[row] = _mpm_compliance(0, ids, weights, n, points, 6, M, W, G, L, arg_assembly_data_bulk_diagonal=D, arg_body_trial=P, arg_integration_integers=I, arg_integration_trial=T)

@cute.jit
def _launch(I: cute.Tensor, D: cute.Tensor, P: cute.Tensor, T: cute.Tensor, M: cute.Tensor, W: cute.Tensor, G: cute.Tensor, L: cute.Tensor, IDs: cute.Tensor, X: cute.Tensor, O: cute.Tensor, stream: cuda.CUstream):
    _probe(I, D, P, T, M, W, G, L, IDs, X, O).launch(grid=[1,1,1], block=[32,1,1], stream=stream)

def main():
    rng = np.random.default_rng(11)
    # Geometric grid slots 0..5, two surface samples 6..7, FEM 8..9,
    # rigid vertices 10..11; compact active grid has three rows.
    mapped = np.array([[0,1,2,-1], [1,2,0,-1]], np.int32)
    emb = np.array([[.5,.3,.2,0], [.2,.4,.4,0]], np.float32)
    ids = np.array([[6,7,-1,-1], [6,6,-1,-1], [7,8,10,11], [8,9,10,-1]], np.int32)
    x = rng.normal(size=(len(ids),19)).astype(np.float32)
    x[0,:4] = [1,-1,0,0]
    x[1,:4] = [1,-1,0,0]
    x[:,4:7] /= np.linalg.norm(x[:,4:7],axis=1)[:,None]
    pose = rng.normal(size=(1,1,7)).astype(np.float32)
    diag = np.exp(rng.uniform(1,4,size=(1,21))).astype(np.float32)
    diag[0,3:6] = 0
    header = np.zeros((1,80),np.int32)
    header[0,Field.soft_vertex_count] = 10
    header[0,Field.vertex_body] = 65
    header[0,65+10:65+12] = 0
    layout = np.array([3,5,7],np.int32)
    arrays = [header,diag,pose,np.zeros((1,12,3),np.float32),mapped,emb,np.arange(6,dtype=np.int32),layout,ids,x]
    tensors = [gpu.tensor(a) for a in arrays]
    out = gpu.zeros((len(ids),))
    args = [cute.runtime.from_dlpack(t).mark_layout_dynamic(leading_dim=t.ndim-1) for t in (*tensors,out)]
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    fn = cute.compile(_launch,*args,stream)
    fn(*args,stream)
    expected=[]
    for row in range(len(ids)):
        j=np.zeros(21)
        n=x[row,4:7].astype(float)
        for c,v in enumerate(ids[row]):
            if v < 0: continue
            if 6 <= v < 8:
                for node,w in zip(mapped[v-6],emb[v-6]):
                    if node >= 0: j[3*node:3*node+3] += x[row,c]*w*n
            elif v < 10:
                node=3+v-8
                j[3*node:3*node+3] += x[row,c]*n
            else:
                point=x[row,7+3*c:10+3*c].astype(float)
                j[15:21] += x[row,c]*np.r_[n,np.cross(point-pose[0,0,:3],n)]
        expected.append(np.sum(np.divide(j*j,diag[0],out=np.zeros_like(j),where=diag[0]>0)))
    np.testing.assert_allclose(out.numpy(),expected,rtol=1e-5,atol=1e-7)
    assert out.numpy()[1] == 0
    print('PASS compact embedded, shared grid, FEM, rigid and prescribed columns')

if __name__ == '__main__': main()
