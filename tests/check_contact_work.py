"""Native selected-law contact work against independent physical-force quadrature."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from scipy.integrate import quad
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.common import runtime as gpu
from vertex_lab.solver.soft_linesearch import complementarity_work
from vertex_lab.solver.dual_state_step import GAUSS
from check_normal_complementarity import reference


@cute.kernel
def _probe(rows: cute.Tensor, quadrature: cute.Tensor, output: cute.Tensor):
    i = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
    if i < cute.size(rows, mode=[0]):
        c = cute.make_rmem_tensor(cute.make_layout((42,)), cutlass.Float32)
        value = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
        for k in cutlass.range_constexpr(42):
            c[k] = rows[i, k]
        complementarity_work(quadrature, c, cutlass.Float32(1), value)
        output[i, 0], output[i, 1] = value[0], value[1]


@cute.jit
def probe(rows: cute.Tensor, quadrature: cute.Tensor, output: cute.Tensor, stream: cuda.CUstream):
    _probe(rows, quadrature, output).launch(
        grid=[cute.ceil_div(cute.size(rows, mode=[0]), 32), 1, 1], block=[32, 1, 1], stream=stream)


def integrand(c, t):
    if c[27]<=0:return 0.
    depth = c[0] - c[1] * t
    slip = c[34:37]+t*c[37:40]
    R = np.array([[0.,0,1],[0,1,0],[-1,0,0]])
    g = R@slip
    g[0] = -depth
    from fb_reference import reference as physical
    F,*_ = physical(g,np.r_[c[27],c[40:42]],R@c[31:34],float(c[7]),fb=c[26]==2)
    fn = max(F[0],0.)
    Ft = F[1:]*min(1., c[7]*fn/max(np.linalg.norm(F[1:]),1e-30))
    val = -(R.T@np.r_[fn,Ft])@c[37:40]
    if fn>0 and slip[2]<0:val+=c[6]*slip[2]*c[1]
    return val


if __name__ == '__main__':
    rng = np.random.default_rng(91)
    rows = []
    for form in (1, 2):
        for i in range(96):
            c = np.zeros(42, 'float32')
            c[0] = rng.uniform(-.002, .002)
            c[1] = rng.uniform(-.001, .001)
            history_normal = rng.uniform(0, 30)
            c[3], c[4], c[5], c[6], c[7] = 1000, .00002, -.001, 2, .5
            z, d = rng.normal(size=2)*3, rng.normal(size=2)*.001
            dz = -c[3]*d
            c[8:13] = [z@z, z@dz, dz@dz, z@d, dz@d]
            c[23:28] = [.01, .003, .8, form, 10**rng.uniform(-4, -2)]
            if i == 0:
                c[27] = 0
            c[28:31]=[0,0,1];c[31:34]=[0,0,history_normal]
            c[34:37]=[.0001,-.0002,c[5]];c[37:40]=[.00003,.00001,c[1]]
            c[40:42]=[c[27],2*c[27]]
            rows.append(c)
    rows = np.array(rows)
    out = gpu.empty((len(rows), 2))
    tensors = [gpu.tensor(rows), gpu.tensor(np.array(GAUSS, 'float32')), out]
    args = [cute.runtime.from_dlpack(t) for t in tensors]
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    compiled = cute.compile(probe, *args, stream)
    compiled(*args, stream)
    actual = out.numpy()
    # Existing offsets in a restored work packet cannot change FB at any sample.
    changed = rows.copy()
    changed[:, 4] += .001
    tensors[0].copy_(changed)
    compiled(*args, stream)
    alternate = out.numpy()
    np.testing.assert_array_equal(alternate, actual)
    exact = []
    same_rule = []
    for c in rows.astype(float):
        cuts = sorted([0., 1.] + ([float(np.clip(c[0]/c[1],0,1)), float(np.clip(-c[5]/c[1],0,1))] if c[1] else []))
        work = sum(quad(lambda t: integrand(c,t), lo,hi, epsabs=1e-10,limit=200)[0] for lo,hi in zip(cuts[:-1],cuts[1:]) if hi>lo)
        fine = coarse = 0.
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            for j,(q,w) in enumerate(GAUSS):
                v=(hi-lo)*w*integrand(c,lo+(hi-lo)*q)
                if j<4: coarse+=v
                else: fine+=v
        correction=c[23]-.5*c[24]
        exact.append(c[25]*work+correction)
        same_rule.append([c[25]*fine+correction,c[25]*abs(fine-coarse)])
    np.testing.assert_allclose(actual,same_rule,rtol=8e-5,atol=3e-7)
    error=np.abs(actual[:,0]-exact)
    accurate=error <= 1e-5 + .01*np.abs(exact)
    print('PASS 192 physical-force work rows: independent Gauss rule; accurate vs adaptive integral',int(accurate.sum()),'/',len(rows),'max work error',float(error.max()))
    # A coarse/fine difference is only an estimate. Report missed inaccurate
    # rows explicitly rather than claiming a quadrature certificate.
    understated=(~accurate)&(actual[:,1] < error*.5)
    print('Underestimated inaccurate quadrature rows:',np.flatnonzero(understated).tolist())
    assert not understated.any()
