"""Diagnostic pre-PCG correction in the unchanged FBA bulk eigenspace."""
import json
import time
import numpy as np
import warp as wp


@wp.kernel
def restrict(n:int,Q:wp.array2d(dtype=wp.float64),lam:wp.array(dtype=wp.float64),
             rhs:wp.array(dtype=wp.vec3),coefficient:wp.array(dtype=wp.vec3d)):
    j=wp.tid()
    value=wp.vec3d(0.0)
    for i in range(n):
        r=rhs[i]
        value+=Q[i,j]*wp.vec3d(wp.float64(r[0]),wp.float64(r[1]),wp.float64(r[2]))
    coefficient[j]=value/lam[j]


@wp.kernel
def prolong(k:int,Q:wp.array2d(dtype=wp.float64),coefficient:wp.array(dtype=wp.vec3d),
            correction:wp.array(dtype=wp.vec3),counter:wp.array(dtype=wp.int32),
            first:wp.array(dtype=wp.vec3)):
    i=wp.tid()
    value=wp.vec3d(0.0)
    for j in range(k):value+=Q[i,j]*coefficient[j]
    result=wp.vec3(wp.float32(value[0]),wp.float32(value[1]),wp.float32(value[2]))
    correction[i]=result
    if counter[0]==0:first[i]=result


@wp.kernel
def remainder(offsets:wp.array(dtype=wp.int32),columns:wp.array(dtype=wp.int32),
              values:wp.array(dtype=wp.float64),correction:wp.array(dtype=wp.vec3),
              rhs:wp.array(dtype=wp.vec3),counter:wp.array(dtype=wp.int32),
              first:wp.array(dtype=wp.vec3)):
    i=wp.tid()
    r=rhs[i]
    value=wp.vec3d(wp.float64(r[0]),wp.float64(r[1]),wp.float64(r[2]))
    for j in range(offsets[i],offsets[i+1]):
        c=correction[columns[j]]
        value-=values[j]*wp.vec3d(wp.float64(c[0]),wp.float64(c[1]),wp.float64(c[2]))
    result=wp.vec3(wp.float32(value[0]),wp.float32(value[1]),wp.float32(value[2]))
    rhs[i]=result
    if counter[0]==0:first[i]=result


@wp.kernel
def combine(correction:wp.array(dtype=wp.vec3),delta:wp.array(dtype=wp.vec3),
            counter:wp.array(dtype=wp.int32),first:wp.array(dtype=wp.vec3)):
    i=wp.tid()
    if counter[0]==0:first[i]=delta[i]
    delta[i]+=correction[i]


class BulkLowSpace:
    def __init__(self,A,k,adapter):
        from scipy.sparse.linalg import eigsh,splu,LinearOperator
        start=time.perf_counter()
        factor=splu(A.tocsc())
        lam,Q=eigsh(A,k=k,sigma=0,which='LM',OPinv=LinearOperator(A.shape,matvec=factor.solve),
                    v0=np.cos(np.arange(A.shape[0])),tol=1e-11)
        # One inverse refinement suppresses eigenvector noise in the 1e12 pin rows.
        Q=np.linalg.qr(factor.solve(Q)*lam)[0]
        small=Q.T@(A@Q)
        lam,U=np.linalg.eigh((small+small.T)*.5)
        Q=Q@U
        eigen_error=float(np.max(np.linalg.norm(A@Q-Q*lam,axis=0)/lam))
        orthogonal=float(np.linalg.norm(Q.T@Q-np.eye(k)))
        assert lam.min()>0 and eigen_error<1e-8 and orthogonal<1e-10
        self.info=dict(modes=k,coarse_dofs=3*k,precompute_seconds=time.perf_counter()-start,
                       min_eigenvalue=float(lam.min()),max_eigenvalue=float(lam.max()),
                       eigen_relative_residual=eigen_error,orthogonal_error=orthogonal,
                       per_outer_cholesky=False,placement='before RF-PCG')
        self.a=adapter;self.k=k;self.Q=wp.array(Q,dtype=wp.float64);self.lam=wp.array(lam,dtype=wp.float64)
        self.coefficient=wp.zeros(k,dtype=wp.vec3d)
        self.correction=wp.zeros(adapter.n,dtype=wp.vec3)
        self.first_correction=wp.zeros_like(self.correction)
        self.first_remainder=wp.zeros_like(self.correction)
        self.first_pcg=wp.zeros_like(self.correction)
        np.savez_compressed(adapter.out/'bulk-eigen.npz',Q=Q,lam=lam)
        wp.load_module(module=__name__)

    def before(self,rhs):
        a=self.a
        wp.launch(restrict,self.k,inputs=[a.n,self.Q,self.lam,rhs,self.coefficient])
        wp.launch(prolong,a.n,inputs=[self.k,self.Q,self.coefficient,self.correction,a.count,self.first_correction])
        wp.launch(remainder,a.n,inputs=[a.offsets,a.columns,a.values,self.correction,rhs,a.count,self.first_remainder])

    def after(self,delta):
        a=self.a
        wp.launch(combine,a.n,inputs=[self.correction,delta,a.count,self.first_pcg])

    def export(self):
        a=self.a
        self.info['corrections']=int(a.count.numpy()[0])
        np.savez_compressed(a.out/'first-coarse.npz',correction=self.first_correction.numpy(),
                            remainder=self.first_remainder.numpy(),pcg=self.first_pcg.numpy())
        (a.out/'coarse.json').write_text(json.dumps(self.info,indent=2))
