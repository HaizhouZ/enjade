"""Native physical-force normal/radial FB against independent equations."""
from pathlib import Path
import sys
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'src'),str(Path(__file__).parent/'contact')]
import numpy as np
import cutlass
from cutlass import cute
import cuda.bindings.driver as cuda
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.response import normal_complementarity, projected_force, radial_tangent_response


def reference(x,fb):
    g,f,s=x.T;y=s*f;r=np.hypot(g,y)
    if fb:
        a=np.zeros_like(g);b=s.copy();phi=np.zeros_like(g);live=r>0
        a[live]=1-g[live]/r[live];b[live]=s[live]*(1-y[live]/r[live]);phi[live]=r[live]-g[live]-y[live]
    else:
        active=g<=y;a=active.astype(float);b=s*~active;phi=-np.minimum(g,y)
    d=1.01*b+.01*a*a*s
    return np.c_[f+phi/d,a/d,phi,a,b,d]


@cute.kernel
def probe_kernel(fb: cutlass.Constexpr, X: cute.Tensor, Y: cute.Tensor):
    block = cute.arch.block_idx()[0]
    for lane in cutlass.range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        i=block*32+lane
        if i<cute.size(X, mode=[0]):
            r=cute.make_rmem_tensor(cute.make_ordered_layout((6,), order=(0,)), cutlass.Float32)
            normal_complementarity(X[i,0],X[i,1],X[i,2],fb,r)
            for k in cutlass.range_constexpr(6):Y[i,k]=r[k]


@cute.jit
def _probe_launch(fb: cutlass.Constexpr, X: cute.Tensor, Y: cute.Tensor, stream: cuda.CUstream):
    probe_kernel(fb, X, Y).launch(grid=[cute.ceil_div(cute.size(X, mode=[0]),32),1,1],
                             block=[32,1,1], stream=stream)


def probe(count, fb):
    def run(x, y):
        assert len(x) == count
        args = [cute.runtime.from_dlpack(t) for t in (x, y)]
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        kernel = cute.compile(_probe_launch, fb, *args, stream)
        kernel(*args, stream)
    return run


@cute.kernel
def force_probe_kernel(form: cutlass.Constexpr, X: cute.Tensor, Y: cute.Tensor):
    block = cute.arch.block_idx()[0]
    for lane in cutlass.range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        i=block*32+lane
        if i<cute.size(X, mode=[0]):
            n=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32);g=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32);f=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            out=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32);h=cute.make_rmem_tensor(cute.make_ordered_layout((3,3), order=(1, 0)), cutlass.Float32);st=cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Float32)
            for k in cutlass.range_constexpr(3):
                n[k]=cutlass.Float32(k==2);g[k]=X[i,k];f[k]=X[i,3+k]
            st[0],st[1]=X[i,7],X[i,8]
            width = cutlass.Float32(0)
            if cutlass.const_expr(cute.size(X, mode=[1]) == 13):
                width = X[i, 12]
            projected_force(n,g,f,-X[i,2],X[i,9],out,form,X[i,6],st,h,width)
            for k in cutlass.range_constexpr(3):
                Y[i,k]=out[k]
                for j in cutlass.range_constexpr(3):Y[i,3+3*k+j]=h[k,j]


@cute.jit
def _force_probe_launch(form: cutlass.Constexpr, X: cute.Tensor, Y: cute.Tensor, stream: cuda.CUstream):
    force_probe_kernel(form, X, Y).launch(grid=[cute.ceil_div(cute.size(X, mode=[0]),32),1,1],
                             block=[32,1,1], stream=stream)


def force_probe(count, form=2):
    def run(x, y):
        assert len(x) == count
        args = [cute.runtime.from_dlpack(t) for t in (x, y)]
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        kernel = cute.compile(_force_probe_launch, form, *args, stream)
        kernel(*args, stream)
    return run


@cute.kernel
def tangent_probe_kernel(X: cute.Tensor, Y: cute.Tensor):
    block = cute.arch.block_idx()[0]
    for lane in cutlass.range(cute.arch.thread_idx()[0], 32, cute.arch.block_dim()[0]):
        i=block*32+lane
        if i<cute.size(X, mode=[0]):
            n=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32);g=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32);f=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32)
            out=cute.make_rmem_tensor(cute.make_ordered_layout((3,), order=(0,)), cutlass.Float32);h=cute.make_rmem_tensor(cute.make_ordered_layout((3,3), order=(1, 0)), cutlass.Float32);st=cute.make_rmem_tensor(cute.make_ordered_layout((2,), order=(0,)), cutlass.Float32)
            for k in cutlass.range_constexpr(3):n[k],g[k],f[k]=X[i,k],X[i,3+k],X[i,6+k]
            st[0],st[1]=X[i,9],X[i,10]
            radial_tangent_response(n,g,f,st,X[i,11],out,h,X[i,12],True)
            for k in cutlass.range_constexpr(3):
                Y[i,k]=out[k]
                for j in cutlass.range_constexpr(3):Y[i,3+3*k+j]=h[k,j]


@cute.jit
def _tangent_probe_launch(X: cute.Tensor, Y: cute.Tensor, stream: cuda.CUstream):
    tangent_probe_kernel(X, Y).launch(grid=[cute.ceil_div(cute.size(X, mode=[0]),32),1,1],
                             block=[32,1,1], stream=stream)


def tangent_probe(count):
    def run(x, y):
        assert len(x) == count
        args = [cute.runtime.from_dlpack(t) for t in (x, y)]
        stream = cuda.CUstream(gpu.current_stream().cuda_stream)
        kernel = cute.compile(_tangent_probe_launch, *args, stream)
        kernel(*args, stream)
    return run


def check_shrinking_disk():
    import json
    fixture=Path(__file__).parent/'contact/fixtures/fb-shrinking-disk-201.json'
    captured=json.loads(fixture.read_text())['rows']
    rows=[r['normal']+r['slip']+r['history']+r['compliance']+[r['friction'],r['normal_force']] for r in captured]
    # Both tangent directions, unequal compliance, rest/sliding, the disk
    # boundary, and inactive force/friction. No history array is overwritten.
    for slip in (0.,1e-6,.001):
      for fraction in (0.,.5,.999999,1.,1.000001,2.,10.):
       rows.append([0,0,1,slip,-.4*slip,0,.12*fraction,.16*fraction,1,.002,.007,.5,.4])
    rows.extend([[0,0,1,.001,0,0,.4,.3,1,.002,.007,mu,fn] for mu,fn in ((0.,1.),(.5,0.),(.5,-1.))])
    x=np.array(rows,'float32');device=gpu.tensor(x);out=gpu.zeros((len(x),12))
    tangent_probe(len(x))(device,out);actual=out.numpy()
    np.testing.assert_array_equal(device.numpy(),x)
    old_negative=0
    for i,row in enumerate(x.astype(float)):
        n=row[:3];t=np.cross(n,np.eye(3)[np.argmin(abs(n))]);t/=np.linalg.norm(t);B=np.array([t,np.cross(n,t)])
        ft=B@row[6:9];gt=B@row[3:6];s=row[9:11];R=row[11]*max(row[12],0.);ell=np.linalg.norm(ft);a=np.linalg.norm(gt)
        if R<=0:
            np.testing.assert_array_equal(actual[i],0.)
            continue
        if i<len(captured):
            b=s.mean()*(R-ell);root=np.hypot(a,b)
            e=s.mean()*(root-b)/(a+s.mean()*R-root)
            assert np.all(1.01*e+.01*s<0), 'fixture must exercise original negative branch'
            old_negative+=1
        if ell>R:ft=ft*(R/ell);ell=R
        b=s.mean()*(R-ell);root=np.hypot(a,b)
        e=s.mean()*(root-b)/(a+s.mean()*R-root) if a>0 else 0.
        d=1.01*e+.01*s;k=1/d;F=B.T@(ft-(gt+e*ft)/d);K=B.T@np.diag(k)@B
        np.testing.assert_allclose(actual[i,:3],F,rtol=1e-4,atol=2e-6)
        np.testing.assert_allclose(actual[i,3:].reshape(3,3),K,rtol=1e-4,atol=.02)
        assert np.linalg.eigvalsh(actual[i,3:].reshape(3,3).astype(float)).min()>-.02
        if i<len(captured):assert np.linalg.norm(actual[i,:3])>0 and np.trace(actual[i,3:].reshape(3,3))>0
    assert np.isfinite(actual).all()
    print(f'PASS: {len(x)} shrinking-disk/boundary states, {old_negative} captured negative-denominator rows; input history unchanged')


def check_tiny_tangent():
    # Independent 160-digit evaluation of the ORIGINAL expression, not the
    # rationalized implementation. Covers the captured253/5 scale and limits.
    from decimal import Decimal, localcontext
    rows=[]
    for fn in (0.,1e-43,1e-40,1e-38,1e-30,1e-16,6.7288903e-12,1e-9,1e-4,1.):
      for fraction in (0.,.3,1.):
       for slip in (0.,1e-6,.0007266513):
        # Exactly representable mu keeps the static boundary inside the cone
        # even for subnormal fn; otherwise input rounding can put it outside.
        retained=np.float32(fn)
        rows.append([slip,0.,0.,-fraction*2*retained,0.,retained,.01,.002,.0005,2.,1700,0.])
    # Saved physical inputs only; never execute an old result launcher/AOT.
    fixture=Path('results/contact-checks/production-update-001/physical-friction-audit-073')
    captured=0
    if fixture.exists():
      for run in (1,2):
        saved=np.load(fixture/f'native_fb_history-{run}/physical-response.npz')
        for sample,count in zip(saved['rows'],saved['counts']):
          for r in sample[:count].astype(float):
            n=r[25:28];axis=np.eye(3)[np.argmin(abs(n))];t=np.cross(n,axis);t/=np.linalg.norm(t)
            R=np.array([n,t,np.cross(n,t)]);f=R@r[21:24];g=R@(r[48:51]-r[29:32])
            if 0<f[0]<1e-8 and np.linalg.norm(g[1:])>1e-5:
                rows.append([-g[2],g[1],0.,-f[2],f[1],f[0],r[45],r[46],r[47],r[41],1700,0.])
                captured+=1
    x=np.array(rows,'float32');y=gpu.zeros((len(x),12))
    force_probe(len(x))(gpu.tensor(x),y);actual=y.numpy()
    for i,row in enumerate(x):
      with localcontext() as ctx:
        ctx.prec=160
        q=[Decimal(float(v)) for v in row];a=(q[0]**2+q[1]**2).sqrt();ell=(q[3]**2+q[4]**2).sqrt();fn=q[5]
        scale=(q[7]+q[8])/2;b=scale*(q[9]*fn-ell)
        if fn==0:
            e=None
        else:
            root=(a*a+b*b).sqrt();den=a+scale*q[9]*fn-root
            e=scale*(root-b)/den if den else Decimal(0)
        for component,compliance_index,diagonal in ((0,8,3),(1,7,7)):
            if e is None:
                expected_f=expected_k=0.
            else:
                d=Decimal('1.01')*e+Decimal('.01')*q[compliance_index]
                expected_f=float(q[3+component]-(q[component]+e*q[3+component])/d)
                expected_k=float(1/d)
            # Absolute error from quantizing a subnormal denominator, not a
            # blanket tolerance that would hide a wrong finite tiny response.
            quantum=float(np.finfo('float32').smallest_subnormal)
            numerator=float(scale*(root-b)) if e is not None else 0.
            k_atol=4*quantum/numerator if numerator>0 else 0.
            f_atol=k_atol*abs(float(q[component]))+16*quantum
            np.testing.assert_allclose(actual[i,component],expected_f,rtol=3e-4,atol=f_atol)
            np.testing.assert_allclose(actual[i,diagonal],expected_k,rtol=3e-4,atol=k_atol)
    assert np.isfinite(actual).all()
    print(f'PASS: {len(x)} tiny-force/static/sliding native rows against160-digit original formula; {captured} captured tiny-force rows')


def check():
    rng=np.random.default_rng(69)
    x=np.c_[rng.uniform(-.01,.01,256),rng.uniform(0,10,256),10**rng.uniform(-4,-1,256)].astype('float32')
    x=np.r_[x,np.array([[0,0,.01],[0,2,.01],[.001,0,.01],[-.001,0,.01]],'float32')]
    for fb in (False,True):
        y=gpu.zeros((len(x),6));probe(len(x),fb)(gpu.tensor(x),y)
        np.testing.assert_allclose(y.numpy(),reference(x.astype(float),fb),rtol=4e-4,atol=2e-5)
    check_shrinking_disk()
    check_tiny_tangent()
    check_force_rows()
    check_layer_equilibrium()


def check_force_rows():
    from fb_reference import reference as physical
    rows=[]
    for gn in (-.001,0.,.001):
      for fn in (0.,.2,2.):
       for slip in (0.,.0002):
        for fraction in (0.,.3,.99):
         for mu in (0.,.5):
          rows.append([slip,-.5*slip,gn,fraction*mu*fn,0,fn,.01,.02,.005,mu,1700,0])
    x=np.array(rows,'float32')
    for form in (1,2):
        y=gpu.zeros((len(x),12));force_probe(len(x),form)(gpu.tensor(x),y);actual=y.numpy()
        R=np.array([[0,0,1],[0,1,0],[-1,0,0.]])
        for i,row in enumerate(x):
            F,K,*_=physical(R@row[:3],row[6:9].astype(float),R@row[3:6],float(row[9]),fb=form==2)
            np.testing.assert_allclose(actual[i,:3],R.T@F,rtol=5e-5,atol=2e-5)
            np.testing.assert_allclose(actual[i,3:].reshape(3,3),R.T@np.diag(K)@R,rtol=5e-5,atol=.003)
    print(f'PASS: {len(rows)} physical force/full-curvature states per form')

def check_layer_equilibrium():
    # From lightly loaded through full compression and onto the hard branch.
    width, compliance = 1e-4, 1e-3
    loads = np.array([0.1, 5., 9.99, 10., 10.01, 20.], dtype=np.float32)
    x = np.zeros((len(loads), 13), dtype=np.float32)
    x[:, 2] = -np.minimum(width, 0.01 * compliance * loads)
    x[:, 5], x[:, 6:9], x[:, 12] = loads, compliance, width
    for form in (1, 2):
        y = gpu.zeros((len(x), 12))
        force_probe(len(x), form)(gpu.tensor(x), y)
        np.testing.assert_allclose(y.numpy()[:, 2], loads, rtol=2e-6)


if __name__=='__main__':check()
