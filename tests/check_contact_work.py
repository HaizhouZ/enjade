"""Native selected-law contact work against independent physical-force quadrature."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from scipy.integrate import quad
import tilelang.language as T
from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.solver.soft_linesearch import TrialLineSearchAlgo
from vertex_lab.solver.dual_state_step import GAUSS
from check_normal_complementarity import reference


owner = TrialLineSearchAlgo()
owner.quadrature = T.Tensor((12, 2), 'float32')


@jit
def probe(n):
    @T.prim_func
    def main(C: T.Tensor((n, 42), 'float32'),
             Q: owner.quadrature, Out: T.Tensor((n, 2), 'float32')):
        with T.Kernel(T.ceildiv(n, 32), threads=32) as block:
            for lane in T.Parallel(32):
                i = block * 32 + lane
                if i < n:
                    c = T.alloc_local((42,), 'float32')
                    value = T.alloc_local((2,), 'float32')
                    for k in T.unroll(42):
                        c[k] = C[i, k]
                    owner.complementarity_work(c, T.float32(1), value)
                    Out[i, 0], Out[i, 1] = value[0], value[1]
    return main


def integrand(c, t):
    if c[27]<=0:return 0.
    depth = c[0] - c[1] * t
    gap = -(depth if depth < 0 else depth - c[4])
    fn = max(0., reference(np.array([[gap, max(0., c[2]), c[27]]]), c[26] == 2)[0, 0]) if c[27] > 0 else 0.
    val = -fn * c[1]
    if fn > 0:
        slip = c[5] + c[1] * t
        if slip < 0:
            val += c[6] * slip * c[1]
        norm = np.sqrt(max(0., c[8] + t * (2*c[9] + t*c[10])))
        val -= min(1., c[7]*fn/max(norm, 1e-30)) * (c[11] + t*c[12])
    if c[26]==2:
        from fb_reference import reference as physical
        # Test uses n=z, t1=y, t2=-x.
        R=np.array([[0.,0,1],[0,1,0],[-1,0,0]])
        slip=c[34:37]+t*c[37:40];g=R@slip;g[0]=gap
        f=R@c[31:34];F,*_=physical(g,np.r_[c[27],c[40:42]],f,float(c[7]))
        fn=max(F[0],0.);Ft=F[1:];Ft*=min(1.,c[7]*fn/max(np.linalg.norm(Ft),1e-30))
        force=R.T@np.r_[fn,Ft]
        val=-force@c[37:40]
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
            c[2] = rng.uniform(0, 30)
            c[3], c[4], c[5], c[6], c[7] = 1000, .00002, -.001, 2, .5
            z, d = rng.normal(size=2)*3, rng.normal(size=2)*.001
            dz = -c[3]*d
            c[8:13] = [z@z, z@dz, dz@dz, z@d, dz@d]
            c[23:28] = [.01, .003, .8, form, 10**rng.uniform(-4, -2)]
            if i == 0:
                c[27] = 0
            c[28:31]=[0,0,1];c[31:34]=[0,0,c[2]]
            c[34:37]=[.0001,-.0002,c[5]];c[37:40]=[.00003,.00001,c[1]]
            c[40:42]=[c[27],2*c[27]]
            rows.append(c)
    rows = np.array(rows)
    out = gpu.empty((len(rows), 2))
    probe(len(rows))(gpu.tensor(rows), gpu.tensor(np.array(GAUSS, 'float32')), out)
    actual = out.numpy()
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
