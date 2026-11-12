"""User-authorized full native linear-system direct solve; five outer unchanged."""
import argparse,json,time,csv
from pathlib import Path
import run_franka_gpu as runner
from run_bulk_inverse import matrix,rf
import numpy as np
from scipy.sparse.linalg import splu

class DirectSolve:
    def __init__(self,s,out,audit_counts=()):
        self.s=s;self.out=out;self.rows=[];self.count=0;self.checks={};self.audit_counts=set(audit_counts);self.native=s.pcg.solve;s.pcg.solve=self.solve
    def solve(self):
        t=time.perf_counter();s=self.s;d=s.assembly.data;self.count+=1
        if np.any(d.diagnostic.numpy()):
            np.savez_compressed(self.out/'failed-state.npz',trial=s.integration.trial.numpy(),body_trial=s.body_transition.data.trial.numpy(),diagnostic=d.diagnostic.numpy())
            raise ValueError(f'Native assembly diagnostic {d.diagnostic.numpy()}')
        A,M,free=matrix(d);b=d.rhs.numpy().astype(float);Af=A[free][:,free].tocsc();bf=b[free]
        if self.count==1 or self.count in self.audit_counts:
            history=s.pcg.history.numpy().copy()
            e=history.reshape(-1)[free].astype(float);self.native();nx=d.solution.numpy().reshape(-1)[free].astype(float)
            ox,_,_=rf(Af,lambda r:M[free][:,free]@r,bf,e,10,d.bodies)
            er=float(np.linalg.norm(nx-ox)/max(np.linalg.norm(nx),1e-30));self.checks['native_RF_decode_relative_error']=er
            nr=d.residual.numpy().reshape(-1)[free].astype(float)
            ident=float(np.linalg.norm(bf-Af@nx-nr)/max(np.linalg.norm(bf),1e-30))
            self.checks[str(self.count)]=dict(native_RF_step_error=er,native_residual_identity_error=ident)
            if self.count==1 and er>1e-3:raise ValueError('Operator decoding mismatch')
            if self.count!=1:s.pcg.history.copy_(history)
            if self.count in self.audit_counts:
                from scipy.sparse import save_npz
                save_npz(self.out/f'A-{self.count}.npz',Af)
                np.savez_compressed(self.out/f'audit-{self.count}.npz',rhs=bf,native_step=nx,native_residual=nr,host_RF_step=ox,free=free,body_basis=d.body_basis.numpy(),soft=d.soft)
        lu=splu(Af,permc_spec='MMD_AT_PLUS_A');x=lu.solve(bf);r=bf-Af@x
        rel=float(np.linalg.norm(r)/max(np.linalg.norm(bf),1e-30))
        if not np.isfinite(x).all() or rel>1e-7:raise ValueError(f'Direct residual {rel}')
        xx=np.zeros_like(b,dtype=np.float32);xx[free]=x
        # Line search consumes rhs - residual as A times the published direction.
        # Recompute after float32 publication rather than using the float64 residual.
        pubres=bf-Af@xx[free].astype(float)
        rr=np.zeros_like(b,dtype=np.float32);rr[free]=pubres
        d.solution.copy_(xx.reshape(d.solution.shape));d.residual.copy_(rr.reshape(d.residual.shape))
        # RF is not used by this direct solver. Physical contact history is untouched.
        s.pcg.soft_result[:d.soft].copy_(xx[:3*d.soft].reshape(d.soft,3))
        if d.bodies:d.body_direction.copy_(np.einsum('bij,bj->bi',d.body_basis.numpy()[0],xx[3*d.soft:].reshape(d.bodies,d.body_dofs))[None].astype(np.float32))
        self.rows.append(dict(outer=self.count,relative_residual=rel,published_relative_residual=float(np.linalg.norm(pubres)/max(np.linalg.norm(bf),1e-30)),absolute_residual=float(np.linalg.norm(r)),rhs_norm=float(np.linalg.norm(bf)),step_norm=float(np.linalg.norm(x)),seconds=time.perf_counter()-t))
        if self.count%250==0:print('DIRECT_PROGRESS',self.count,self.rows[-1],flush=True)
    def export(self):
        (self.out/'direct-checks.json').write_text(json.dumps(self.checks,indent=2))
        if self.rows:
            with (self.out/'linear-solves.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--frames',type=int,default=2400);a=ap.parse_args();setup=runner.setup;holder=[]
    def wrapped(frames):
        result=setup(frames);holder.append(DirectSolve(result[3].solvers[0],a.output));return result
    runner.setup=wrapped
    try:runner.run(a.output,a.frames,center_hold=True,motion_only=True)
    finally:
        if holder:holder[0].export()
        if a.output.exists():(a.output/'experiment.json').write_text(json.dumps(dict(mode='direct full contact system',backend='host sparse LU float64; float32 publication',outer=5,PCG_used=False,RF_used=False),indent=2))
if __name__=='__main__':main()
