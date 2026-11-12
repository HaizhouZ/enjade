"""Replace only upstream FBA global inverse by recovered GPU primal RF-PCG."""
import json
import numpy as np
import warp as wp
from fba_primal_reference import PrimalPCG, BlockRows


@wp.kernel
def action64(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
             values: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.vec3),
             y: wp.array(dtype=wp.vec3)):
    i=wp.tid()
    val=wp.vec3d(0.0)
    for j in range(offsets[i],offsets[i+1]):
        v=x[columns[j]]
        val+=values[j]*wp.vec3d(wp.float64(v[0]),wp.float64(v[1]),wp.float64(v[2]))
    y[i]=wp.vec3(wp.float32(val[0]),wp.float32(val[1]),wp.float32(val[2]))


@wp.kernel
def residual64(offsets: wp.array(dtype=wp.int32), columns: wp.array(dtype=wp.int32),
               values: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.vec3),
               x: wp.array(dtype=wp.vec3), r: wp.array(dtype=wp.vec3),
               counter: wp.array(dtype=wp.int32), first_r: wp.array(dtype=wp.vec3),
               first_b: wp.array(dtype=wp.vec3), first_x: wp.array(dtype=wp.vec3)):
    i=wp.tid()
    val=wp.vec3d(wp.float64(b[i][0]),wp.float64(b[i][1]),wp.float64(b[i][2]))
    for j in range(offsets[i],offsets[i+1]):
        v=x[columns[j]]
        val-=values[j]*wp.vec3d(wp.float64(v[0]),wp.float64(v[1]),wp.float64(v[2]))
    rr=wp.vec3(wp.float32(val[0]),wp.float32(val[1]),wp.float32(val[2]))
    r[i]=rr
    if counter[0]==0:
        first_r[i]=rr
        first_b[i]=b[i]
        first_x[i]=x[i]


@wp.kernel
def publish(x: wp.array(dtype=wp.vec3), delta: wp.array(dtype=wp.vec3),
            counter: wp.array(dtype=wp.int32), first_delta: wp.array(dtype=wp.vec3)):
    i=wp.tid()
    if counter[0]==0:first_delta[i]=delta[i]
    x[i]+=delta[i]


@wp.kernel
def advance_count(counter:wp.array(dtype=wp.int32)):
    counter[0]+=1


class Adapter:
    def __init__(self,solver,out,enabled=True,bulk_low_modes=0):
        self.solver=solver;self.out=out;self.pcg=None;self.enabled=enabled
        self.bulk_low_modes=bulk_low_modes;self.coarse=None
        original=solver._setup_pd_system
        def setup(dt):
            from newton._src.solvers.fba import linear_solver
            build=linear_solver.build_pd_system
            captured=[]
            def record(*args,**kwargs):
                result=build(*args,**kwargs)
                captured.append(result[0])
                return result
            linear_solver.build_pd_system=record
            try:original(dt)
            finally:linear_solver.build_pd_system=build
            assert len(captured)==1
            self.install(captured[0])
        solver._setup_pd_system=setup

    def install(self,A):
        from scipy.sparse import csr_matrix,save_npz
        s=self.solver
        self.original_solve=s._linear_solver.solve
        n=A.shape[0];self.n=n
        self.offsets=wp.array(A.indptr.astype(np.int32),dtype=wp.int32)
        self.columns=wp.array(A.indices.astype(np.int32),dtype=wp.int32)
        self.values=wp.array(A.data,dtype=wp.float64)
        bulk=BlockRows(self.offsets,self.columns,wp.array(
            A.data.astype(np.float32)[:,None,None]*np.eye(3,dtype=np.float32),dtype=wp.mat33))
        empty=BlockRows(wp.array(np.zeros(1,np.int32),dtype=wp.int32),
                        wp.empty(0,dtype=wp.int32),wp.empty(0,dtype=wp.mat33))
        self.pcg=PrimalPCG(bulk,empty,wp.empty(0,dtype=wp.mat33),n,0,
                          iterations=10,residual_forwarding=True)
        # Both inverse and PCG apply the same original FP64 SPD coefficients.
        # Only the diagonal preconditioner and Krylov vectors are FP32.
        self.pcg.action=lambda x,y:wp.launch(action64,n,inputs=[self.offsets,self.columns,self.values,x,y])
        self.count=wp.zeros(1,dtype=wp.int32)
        self.first_r=wp.zeros(n,dtype=wp.vec3);self.first_delta=wp.zeros(n,dtype=wp.vec3)
        self.first_b=wp.zeros(n,dtype=wp.vec3);self.first_x=wp.zeros(n,dtype=wp.vec3)
        wp.load_module(module='fba_primal_reference')
        wp.load_module(module=__name__)
        save_npz(self.out/'pd-matrix.npz',csr_matrix((A.data,A.indices,A.indptr),shape=A.shape))
        self.rounding=float(np.max(np.abs(A.data.astype(np.float32).astype(float)-A.data))/max(np.max(abs(A.data)),1e-30))
        if self.bulk_low_modes:
            from fba_bulk_low_space import BulkLowSpace
            self.coarse=BulkLowSpace(csr_matrix((A.data,A.indices,A.indptr),shape=A.shape),self.bulk_low_modes,self)
        s._linear_solver.solve=self.solve

    def reset_step(self):
        if self.pcg is not None:self.pcg.history.zero_()

    def solve(self,b,x):
        p=self.pcg
        wp.launch(residual64,self.n,inputs=[self.offsets,self.columns,self.values,b,x,p.rhs,self.count,self.first_r,self.first_b,self.first_x])
        if self.enabled:
            p.stream=wp.get_stream()
            if self.coarse is not None:self.coarse.before(p.rhs)
            p.enqueue()
            if self.coarse is not None:self.coarse.after(p.x)
            wp.launch(publish,self.n,inputs=[x,p.x,self.count,self.first_delta])
        else:self.original_solve(b,x)
        wp.launch(advance_count,1,inputs=[self.count])

    def export(self):
        if self.coarse is not None:self.coarse.export()
        np.savez_compressed(self.out/'first-linear.npz',rhs=self.first_r.numpy(),delta=self.first_delta.numpy(),b=self.first_b.numpy(),x=self.first_x.numpy())
        info=dict(global_solves=int(self.count.numpy()[0]),preconditioner_errors=int(self.pcg.error.numpy()[0]),
                  preconditioner_input_relative_rounding=self.rounding,operator_coefficient_rounding=0,
                  bulk_inverse_runtime_calls=0 if self.enabled else int(self.count.numpy()[0]),
                  enabled=self.enabled,lg_graph=bool(self.solver._lg_iter_graph),
                  inner=10,rf=True,history='reset each timestep, retained across PD iterations')
        (self.out/'primal.json').write_text(json.dumps(info,indent=2))
        assert info['global_solves']==600 and info['preconditioner_errors']==0
