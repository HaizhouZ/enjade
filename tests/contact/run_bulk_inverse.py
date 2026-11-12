"""Isolated user-authorized direct bulk inverse preconditioner experiment."""
import argparse,json,time,csv
from pathlib import Path
import run_franka_gpu as runner
import numpy as np
from scipy.sparse import bsr_matrix,block_diag,save_npz
from scipy.sparse.linalg import splu

def matrix(d):
    n=d.residual.shape[0];rp=d.rows.numpy();meta=d.metadata.numpy();vals=d.coefficients.numpy();inv=d.inverse.numpy().astype(float)
    lens=rp[1:4*n:4]-rp[:4*n:4];ends=np.cumsum(lens);starts=ends-lens
    pos=np.repeat(rp[:4*n:4],lens)+np.arange(int(ends[-1]))-np.repeat(starts,lens)
    cols=meta[pos,0];refs=meta[pos,1];off=refs>>2
    blocks=vals[off[:,None]+np.arange(9)].reshape(-1,3,3).astype(float)
    sym=(refs&2)!=0;blocks[sym]=vals[off[sym,None]+np.array([0,1,2,1,3,4,2,4,5])].reshape(-1,3,3)
    tr=(refs&1)!=0;blocks[tr]=blocks[tr].transpose(0,2,1)
    A=bsr_matrix((blocks,cols,np.r_[0,ends]),shape=(n*3,n*3)).tocsr();soft=d.soft
    diag=np.zeros((n,3,3));diag[:soft]=inv[:soft*3,3:6].reshape(soft,3,3)
    A+=bsr_matrix((diag,np.arange(n),np.arange(n+1)),shape=A.shape).tocsr()
    mb=list(inv[:soft*3,:3].reshape(soft,3,3))
    for b in range(d.bodies):
        k=soft*3+b*d.body_dofs;mb.append(inv[k:k+d.body_dofs,:d.body_dofs])
    M=block_diag(mb,format='csr');return A,M,M.diagonal()>0

def rf(A,apply,f,e,inner,bodies):
    image=A@e;h=float(e@image)
    if not np.isfinite(h) or (e@e>0 and h<=0):raise ValueError('RF history curvature')
    x=e*((e@f)/h) if e@e>0 else np.zeros_like(f);r=f-A@x;z=apply(r)
    threshold=float(f@apply(f))*2**-40 if bodies else 0;rho=float(r@z);rho=0 if rho<=threshold else rho
    gamma=float(image@z)/h if h>0 and rho>0 else 0;p=z-gamma*e
    for _ in range(inner-1):
        ap=A@p;curv=float(p@ap)
        if rho>0 and (not np.isfinite(curv) or curv<=0):raise ValueError('PCG nonpositive curvature')
        alpha=rho/curv if rho>0 and curv>0 else 0;x+=alpha*p;r-=alpha*ap;z=apply(r);nr=float(r@z)
        if not np.isfinite(nr) or nr < -1e-20:raise ValueError('preconditioner nonpositive')
        nr=0 if nr<=threshold else nr;beta=nr/rho if rho>0 and curv>0 else 0
        gamma=float(image@z+beta*(image@p))/h if h>0 and nr>0 else 0;p=z+beta*p-gamma*e
        if nr<=0:p[:]=0
        rho=nr
    return x,r,p/np.sqrt(rho) if rho>0 else p

class Experiment:
    def __init__(self,s,mode,out):
        self.s=s;self.mode=mode;self.out=out;self.count=0;self.rows=[];self.checks={};self.native=s.pcg.solve
        if mode!='native':s.pcg.solve=self.solve
    def solve(self):
        t=time.perf_counter();s=self.s;d=s.assembly.data;self.count+=1
        if np.any(d.diagnostic.numpy()):
            np.savez_compressed(self.out/'failed-state.npz',trial=s.integration.trial.numpy(),body_trial=s.body_transition.data.trial.numpy(),diagnostic=d.diagnostic.numpy())
            raise ValueError(f'Native assembly diagnostic before auxiliary extraction: {d.diagnostic.numpy()}')
        A,M,free=matrix(d);b=d.rhs.numpy().astype(float);e=s.pcg.history.numpy().reshape(-1).astype(float);B=None
        if self.mode in ('bulk','cloth-bulk'):
            inputs=s.contact.inputs.numpy();active=s.plane.data.active.numpy();masked=inputs.copy();masked[:,:,8:17]=0
            basis=d.body_basis.numpy().copy()
            try:
                s.contact.inputs.copy_(masked);s.plane.data.active.zero_()
                if s.body_transition is not None:s.body_transition.initialize()
                s.assembly()
                if np.any(d.diagnostic.numpy()):raise ValueError(f'Auxiliary bulk assembly diagnostic: {d.diagnostic.numpy()}')
                B,_,bulkfree=matrix(d)
            finally:
                s.contact.inputs.copy_(inputs);s.plane.data.active.copy_(active)
                if s.body_transition is not None:s.body_transition.initialize()
                s.assembly()
            if self.count in (1,2,3,1500,1690,2000,2070,2500,3000,4000):
                restored,_,_=matrix(d);delta=restored-A;err=float(np.max(abs(delta.data),initial=0));rhs=float(np.max(abs(d.rhs.numpy()-b),initial=0))
                ck=dict(restored_A_max=err,restored_rhs_max=rhs,free_equal=bool(np.array_equal(free,bulkfree)),basis_equal=bool(np.array_equal(basis,d.body_basis.numpy())))
                self.checks[str(self.count)]=ck
                if err!=0 or rhs!=0 or not ck['free_equal'] or not ck['basis_equal']:raise ValueError(ck)
        Af=A[free][:,free];Mf=M[free][:,free];bf=b[free];ef=e[free];fr=0.;ae=0.
        if B is not None:
            bulk_mask=free.copy()
            if self.mode=='cloth-bulk':bulk_mask[3*d.soft:]=False
            Bf=B[bulk_mask][:,bulk_mask].tocsc();asym=Bf-Bf.T;ae=float(np.max(abs(asym.data),initial=0))
            if ae>1e-5*max(1,float(abs(Bf).max())):raise ValueError(f'bulk asymmetric {ae}')
            lu=splu(Bf,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True});apply=lu.solve
            probe=np.sin(np.arange(Bf.shape[0]));z=apply(probe);fr=float(np.max(abs(Bf@z-probe)))
            if fr>1e-5 or probe@z<=0:raise ValueError(f'bulk factor check {fr}')
            if self.count in (1,2,3,6,10):
                self.checks[f'factor_{self.count}']=dict(min_U_pivot=float(lu.U.diagonal().min()),same_permutation=bool(np.array_equal(lu.perm_r,lu.perm_c)))
                save_npz(self.out/f'B-{self.count}.npz',Bf)
                save_npz(self.out/f'A-{self.count}.npz',Af)
                save_npz(self.out/f'M-{self.count}.npz',Mf)
                np.savez_compressed(self.out/f'vectors-{self.count}.npz',rhs=bf,history=ef)
            if not np.array_equal(lu.perm_r,lu.perm_c) or np.any(lu.U.diagonal()<=0):raise ValueError('Bulk factor is not positive definite')
            if self.mode=='cloth-bulk':
                ns=int(bulk_mask.sum());Mb=Mf[ns:,ns:]
                apply=lambda r:np.r_[lu.solve(r[:ns]),Mb@r[ns:]]
        else:apply=lambda r:Mf@r
        if self.count==1:
            self.native();native_x=d.solution.numpy().reshape(-1)[free].astype(float)
            oracle_x,_,_=rf(Af,lambda r:Mf@r,bf,ef,s.pcg.inner,d.bodies)
            rel=float(np.linalg.norm(native_x-oracle_x)/max(np.linalg.norm(native_x),1e-30))
            self.checks['native_frozen_RF_relative_step_error']=rel
            if rel>1e-3:raise ValueError(f'Native RF decoding mismatch {rel}')
        x,r,h=rf(Af,apply,bf,ef,s.pcg.inner,d.bodies)
        xx=np.zeros_like(b,dtype=np.float32);rr=xx.copy();hh=xx.copy();xx[free]=x;rr[free]=r;hh[free]=h
        d.solution.copy_(xx.reshape(d.solution.shape));s.pcg.history.copy_(hh.reshape(s.pcg.history.shape));d.residual.copy_(rr.reshape(d.residual.shape));s.pcg.soft_result[:d.soft].copy_(xx[:3*d.soft].reshape(d.soft,3))
        if d.bodies:d.body_direction.copy_(np.einsum('bij,bj->bi',d.body_basis.numpy()[0],xx[3*d.soft:].reshape(d.bodies,d.body_dofs))[None].astype(np.float32))
        self.rows.append(dict(outer=self.count,rhs_norm=float(np.linalg.norm(bf)),residual_norm=float(np.linalg.norm(r)),relative_residual=float(np.linalg.norm(r)/max(np.linalg.norm(bf),1e-30)),step_norm=float(np.linalg.norm(x)),factor_residual=fr,asymmetry=ae,seconds=time.perf_counter()-t))
        if self.count%250==0:print('PROGRESS',self.mode,self.count,self.rows[-1],flush=True)
    def export(self):
        (self.out/'bulk-checks.json').write_text(json.dumps(self.checks,indent=2))
        if self.rows:
            with (self.out/'linear-solves.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['native','block','bulk','cloth-bulk'],required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--frames',type=int,default=2400);a=ap.parse_args();setup=runner.setup;holder=[]
    def wrapped(frames):
        result=setup(frames);holder.append(Experiment(result[3].solvers[0],a.mode,a.output));return result
    runner.setup=wrapped
    try:runner.run(a.output,a.frames,center_hold=True,motion_only=True)
    finally:
        if holder:holder[0].export()
        if a.output.exists():(a.output/'experiment.json').write_text(json.dumps(dict(mode=a.mode,backend='native' if a.mode=='native' else 'host-float64-RF-PCG',bulk='inertia+material+joints+drives, no mesh/plane contact',outer=5,inner=10),indent=2))
if __name__=='__main__':main()
