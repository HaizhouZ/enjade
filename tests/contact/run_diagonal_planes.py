"""Controlled scope of the historical local normal scale: mesh versus planes."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
os.environ['VERTEX_NATIVE_DIR']=str(ROOT/'build/native')
os.environ['VERTEX_KERNEL_LIBRARY']=str(ROOT/'build/native/artifacts')
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,str(ROOT/'src'))

import numpy as np
from vertex_lab.model.scene import Model
from vertex_lab.solver.runtime import Simulation,SolverSettings
from vertex_lab.solver.coupled_contact import CoupledContactSolve
from evidence import ExperimentRecord,digest
from run_offset_continuity import ResponsePublication,SAMPLES


def jacobian(rows,q,centers,owner,soft,dofs):
    ids=rows[:,:4].copy().view(np.int32); weights=rows[:,4:8]
    j=np.zeros((len(rows),3,dofs),np.float32)
    eye=np.eye(3,dtype=np.float32)
    for r in range(len(rows)):
        for vertex,w in zip(ids[r],weights[r]):
            if vertex<0 or w==0: continue
            if vertex<soft:
                j[r,:,3*vertex:3*vertex+3]+=w*eye
            else:
                body=owner[vertex]; x,y,z=q[vertex]-centers[body]; start=3*soft+6*body
                j[r,:,start:start+3]+=w*eye
                j[r,:,start+3:start+6]-=w*np.array([[0,-z,y],[z,0,-x],[-y,x,0]],np.float32)
    return j


def law(rows,state,data,q,kn):
    ids=rows[:,:4].copy().view(np.int32)
    relative=np.zeros((len(rows),3),np.float32)
    for c in range(4):
        live=ids[:,c]>=0
        relative[live]+=rows[live,4+c,None]*q[ids[live,c]]
    n=state[:,4:7]; old=state[:,:3]; kt=state[:,3]; episode=state[:,7]
    slip=relative-data[:,:3]
    depth=data[:,15]-np.sum(n*relative,axis=1,dtype=np.float32)
    oldn=np.sum(n*old,axis=1,dtype=np.float32)
    ns=np.sum(n*slip,axis=1,dtype=np.float32)
    fn=np.maximum(np.float32(0),oldn+kn*np.where(depth<0,depth,depth-data[:,14]))
    tangent=old-n*oldn[:,None]-kt[:,None]*(slip-n*ns[:,None])
    length=np.sqrt(np.sum(tangent*tangent,axis=1,dtype=np.float32))
    tangent*=np.minimum(np.float32(1),data[:,12]*fn/np.maximum(length,np.float32(1e-30)))[:,None]
    force=episode[:,None]*(fn[:,None]*n+tangent)
    alpha=np.where((fn>0)&(data[:,12]>0),episode*kt,np.float32(0))
    beta=np.where(fn>0,episode*kn,np.float32(0))-alpha
    h=alpha[:,None,None]*np.eye(3,dtype=np.float32)+beta[:,None,None]*n[:,:,None]*n[:,None,:]
    return force,h


class DiagonalScope(ResponsePublication):
    def __init__(self,solver,model,arm,output):
        super().__init__(solver,arm!='neutral',output)
        self.arm=arm; self.owner=np.asarray(model.data.vertex_body)
        self.soft=model.soft_vertex_count; self.original=solver.pcg.solve
        solver.pcg.solve=self.solve
        self.plane_cache=None
        solver.contact_recovery.calls=(*solver.contact_recovery.calls,self.recover_planes)

    def assemble(self,plane_response=None):
        s=self.solver
        s.contact.history.numeric_counts.zero_()
        if plane_response is None:
            s.body_transition.initialize()
        else:
            pairs,force,h,j=plane_response
            active=s.plane.data.active.numpy(); s.plane.data.active.zero_()
            s.body_transition.assemble_contact()
            s.plane.data.active.copy_(active)
            partial=s.body_transition.data.partial.numpy()
            chunks=s.body_transition.data.chunks.numpy()
            tangent=s.body_transition.data.plane_tangent.numpy()
            lookup={int(v):i for i,(_,v,end) in enumerate(chunks) if end>v}
            upper=np.triu_indices(6)
            for r,(_,vertex) in enumerate(pairs):
                if vertex<self.soft: raise RuntimeError('Active soft-plane row outside experimental scope')
                body=self.owner[vertex]; start=3*self.soft+6*body
                jj=j[r,:,start:start+6]
                df=jj.T@force[r]; dh=jj.T@h[r]@jj
                at=lookup[int(vertex)]
                partial[0,at,:6]+=df
                partial[0,at,6:27]+=dh[upper]
                tangent[0,vertex-self.soft]=h[r][np.triu_indices(3)]
            s.body_transition.data.partial.copy_(partial)
            s.body_transition.data.plane_tangent.copy_(tangent)
            s.body_transition.reduce()
        s.assembly()

    def solve(self):
        self.outer+=1
        s=self.solver; snapshot=self.state(); slots=snapshot['slots']
        self.save('before')
        rows=snapshot['inputs']; state=snapshot['state']; data=snapshot['data']; q=snapshot['trial']
        full=s.contact.inputs.numpy(); active=s.plane.data.active.numpy()
        pr,ps,pd=CoupledContactSolve.plane_rows(s,q); pairs=s.plane_pairs.copy()
        if np.any(pd[:,13]!=0) or np.any(data[:,13]!=0): raise RuntimeError('Damping unsupported')
        if np.any(pairs[:,1]<self.soft): raise RuntimeError('Active soft plane outside scope')
        matrix,free=CoupledContactSolve.dense_operator(s)
        rhs=s.assembly.data.rhs.numpy().copy(); inverse=s.assembly.data.inverse.numpy().copy()
        without=full.copy(); without[0,slots,11:17]=0
        s.contact.inputs.copy_(without)
        if self.arm in ('mesh_true_bulk','all_true_bulk','all_overlap'):
            s.plane.data.active.zero_()
        self.assemble()
        bulk,_=CoupledContactSolve.dense_operator(s)
        diagonal=np.diag(bulk).copy()
        s.contact.inputs.copy_(full); s.plane.data.active.copy_(active)
        if np.any(diagonal[free]<=0): raise RuntimeError('Nonpositive bulk diagonal')
        centers=s.contact.trial_pose.numpy()[0,:,:3]
        j=jacobian(rows,q,centers,self.owner,self.soft,len(diagonal)); j[:,:,~free]=0
        pj=jacobian(pr,q,centers,self.owner,self.soft,len(diagonal)); pj[:,:,~free]=0
        inv=np.divide(np.float32(1),diagonal,out=np.zeros_like(diagonal),where=free)
        def scale(jj,ss):
            jn=np.einsum('eai,ea->ei',jj,ss[:,4:7])
            compliance=np.sum(jn*jn*inv,axis=1,dtype=np.float32)
            k=ss[:,3].copy(); np.divide(np.float32(100),compliance,out=k,where=compliance>0)
            return k
        kn=scale(j,state); pkn=scale(pj,ps)
        row_sum=np.empty(0,np.float32)
        if self.arm=='all_overlap':
            all_j=np.concatenate((j,pj)); normals=np.concatenate((state[:,4:7],ps[:,4:7]))
            jn=np.einsum('eai,ea->ei',all_j,normals)
            compliance=(jn*inv)@jn.T
            row_sum=np.sum(abs(compliance),axis=1,dtype=np.float32)
            scaled=np.concatenate((state[:,3],ps[:,3])).copy()
            np.divide(np.float32(100),row_sum,out=scaled,where=row_sum>0)
            kn,pkn=scaled[:len(rows)],scaled[len(rows):]
        self.plane_cache=None
        if self.enabled:
            f,h=law(rows,state,data,q,kn)
            full[0,slots,8:11]=f
            full[0,slots,11:17]=h[:,np.triu_indices(3)[0],np.triu_indices(3)[1]]
            s.contact.inputs.copy_(full)
            numeric=s.contact.history.numeric_slots.numpy(); cap=full.shape[1]
            ids=rows[:,:4].copy().view(np.int32)
            contributes=np.any((ids>=0)&(ids<self.soft)&(rows[:,4:8]!=0),axis=1)
            members=slots[contributes&np.any(f!=0,axis=1)]
            numeric[0,:len(members)]=members; numeric[0,cap]=len(members)
            s.contact.history.numeric_slots.copy_(numeric)
            if self.arm in ('all_true_bulk','all_overlap'):
                pf,ph=law(pr,ps,pd,q,pkn)
                self.plane_cache=(pairs,pf,ph,pj,ps[:,4:7],pd[:,12])
                self.assemble((pairs,pf,ph,pj))
            else:
                self.assemble()
        else:
            self.assemble()
            after,_=CoupledContactSolve.dense_operator(s)
            if not np.array_equal(matrix,after) or not np.array_equal(rhs,s.assembly.data.rhs.numpy()) or not np.array_equal(inverse,s.assembly.data.inverse.numpy()):
                raise RuntimeError('Disabled adapter changed native assembly')
        post=self.state()
        for key in ('state','data','keys','trial','anchor'):
            if post[key].tobytes()!=snapshot[key].tobytes(): raise RuntimeError(f'Changed {key}')
        if post['inputs'][:,:8].tobytes()!=rows[:,:8].tobytes(): raise RuntimeError('Changed contact support')
        if not np.array_equal(active,s.plane.data.active.numpy()): raise RuntimeError('Changed plane coverage')
        metric=dict(outer=self.outer,rows=len(rows),plane_rows=len(pr),
                    mesh_k_range=[float(kn.min(initial=np.inf)),float(kn.max(initial=0))],
                    plane_k_range=[float(pkn.min(initial=np.inf)),float(pkn.max(initial=0))],
                    plane_original_k_range=[float(ps[:,3].min(initial=np.inf)),float(ps[:,3].max(initial=0))])
        self.metrics.append(metric)
        frame=(self.outer-1)//5+1; outer=(self.outer-1)%5+1
        if frame in SAMPLES:
            published_matrix,_=CoupledContactSolve.dense_operator(s)
            np.savez_compressed(self.output/f'f{frame:03}-o{outer}-scale.npz',
                                kn=kn,plane_kn=pkn,bulk_diagonal=diagonal,free=free,
                                normal_compliance_row_sum=row_sum,
                                plane_rows=pr,plane_state=ps,plane_data=pd,plane_pairs=pairs,
                                centers=centers,matrix_before=matrix,matrix_after=published_matrix,
                                rhs_before=rhs,rhs_after=s.assembly.data.rhs.numpy(),
                                inverse_after=s.assembly.data.inverse.numpy(),
                                plane_force_after=self.plane_cache[1] if self.plane_cache else pr[:,8:11],
                                plane_h_after=self.plane_cache[2] if self.plane_cache else pr[:,11:17][:,np.array([[0,1,2],[1,3,4],[2,4,5]])])
        self.save('published')
        self.original()

    def recover_planes(self):
        if self.plane_cache is None: return
        s=self.solver; pairs,f,h,j,n,mu=self.plane_cache
        dx=s.assembly.data.displacement.numpy().ravel()
        delta=np.einsum('eai,i->ea',j,dx)
        raw=f-np.einsum('eab,eb->ea',h,delta)
        fn=np.sum(n*raw,axis=1,dtype=np.float32)
        tangent=raw-n*fn[:,None]; fn=np.maximum(np.float32(0),fn)
        length=np.sqrt(np.sum(tangent*tangent,axis=1,dtype=np.float32))
        tangent*=np.minimum(np.float32(1),mu*fn/np.maximum(length,np.float32(1e-30)))[:,None]
        recovered=s.plane.data.recovered.numpy()
        recovered[pairs[:,0],pairs[:,1],:,0]=n*fn[:,None]+tangent
        s.plane.data.recovered.copy_(recovered)


def verify_run(source,output):
    """Independent FP64 assembly identities; never feeds data to runtime."""
    provenance=json.loads((source/'provenance.json').read_text())
    if provenance['status']!='complete' or provenance['changed_files']:
        raise RuntimeError('Incomplete or changed source run')
    for name,checksum in provenance['outputs'].items():
        if digest(source/name)!=checksum: raise RuntimeError(f'Changed output {name}')
    candidates=list((ROOT/'tests/contact/fixtures').glob('*.npz'))
    fixture=next(p for p in candidates if digest(p)==provenance['cases'][0]['model_sha256'])
    model=Model.load(fixture); soft=model.soft_vertex_count
    owner=np.asarray(model.data.vertex_body)
    def independent_j(rows,q,centers,free):
        result=np.zeros((len(rows),3,len(free)),dtype=np.float64)
        for row in range(len(rows)):
            for v,w in zip(rows[row,:4].copy().view(np.int32),rows[row,4:8]):
                if v<0 or w==0: continue
                if v<soft: result[row,:,3*v:3*v+3]+=float(w)*np.eye(3)
                else:
                    body=owner[v]; start=3*soft+6*body
                    arm=q[v].astype(float)-centers[body].astype(float)
                    result[row,:,start:start+3]+=float(w)*np.eye(3)
                    # Each column is the velocity produced by unit rotation.
                    result[row,:,start+3:start+6]+=float(w)*np.cross(np.eye(3),arm).T
        result[:,:,~free]=0
        return result
    packed=np.array([[0,1,2],[1,3,4],[2,4,5]])
    records=[]
    for path in sorted(source.glob('*/f*-scale.npz')):
        prefix=path.name.removesuffix('-scale.npz')
        b=np.load(path.with_name(prefix+'-before.npz'))
        a=np.load(path.with_name(prefix+'-published.npz')); s=np.load(path)
        j=independent_j(b['inputs'],b['trial'],s['centers'],s['free'])
        pj=independent_j(s['plane_rows'],b['trial'],s['centers'],s['free'])
        old_h=b['inputs'][:,11:17][:,packed].astype(float)
        new_h=a['inputs'][:,11:17][:,packed].astype(float)
        old_ph=s['plane_rows'][:,11:17][:,packed].astype(float)
        def gram(jj,hh):
            return np.einsum('eai,eab,ebj->ij',jj,hh,jj,optimize=True)
        delta=gram(j,new_h-old_h)+gram(pj,s['plane_h_after']-old_ph)
        df=a['inputs'][:,8:11].astype(float)-b['inputs'][:,8:11]
        pdf=s['plane_force_after'].astype(float)-s['plane_rows'][:,8:11]
        drhs=np.einsum('eai,ea->i',j,df)+np.einsum('eai,ea->i',pj,pdf)
        actual_a=s['matrix_after'].astype(float); before_a=s['matrix_before'].astype(float)
        aerror=float(np.max(abs(actual_a-before_a-delta),initial=0))
        rerror=float(np.max(abs(s['rhs_after'].astype(float)-s['rhs_before']-drhs),initial=0))
        inverse=s['inverse_after'].astype(float); inverse_errors=[]
        for start,width in [(3*v,3) for v in range(soft)]+[(3*soft+6*v,6) for v in range(len(model.bodies))]:
            block=actual_a[start:start+width,start:start+width]
            if not s['free'][start:start+width].all(): continue
            got=inverse[start:start+width,:width]
            ref=np.linalg.inv(block)
            inverse_errors.append(float(np.max(abs(got-ref))/np.max(abs(ref))))
        historical_diagonal=np.diag(before_a-gram(j,old_h)-gram(pj,old_ph)).copy()
        selected=s['free']; target=s['bulk_diagonal'].astype(float)
        if path.parent.name not in ('mesh_true_bulk','all_true_bulk','all_overlap'):
            historical_diagonal+=np.diag(gram(pj,old_ph))
        record=dict(snapshot=str(path.relative_to(source)),matrix_error_abs=aerror,
                    matrix_error_relative=aerror/max(1,float(np.max(abs(actual_a)))),
                    rhs_error_N=rerror,rhs_error_relative=rerror/max(1,float(np.max(abs(s['rhs_after'])))),
                    block_inverse_relative_error=max(inverse_errors,default=0),
                    bulk_diagonal_subtraction_relative_error=float(np.max(abs(historical_diagonal[selected]-target[selected])/target[selected])))
        records.append(record)
    report=dict(source=str(source),source_provenance_sha256=digest(source/'provenance.json'),
                verified_output_hashes=len(provenance['outputs']),records=records,
                maxima={k:max(r[k] for r in records) for k in records[0] if k!='snapshot'},
                runtime_modified=False)
    (output/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['maxima'],indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--fixture',choices=['flat','curved-split'])
    parser.add_argument('--verify-run',type=Path)
    parser.add_argument('--overlap',action='store_true')
    args=parser.parse_args(); output=args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT/'results/contact-checks'):
        parser.error('Require a fresh result directory')
    if args.verify_run:
        if args.fixture or args.overlap: parser.error('Offline verification does not select a new experiment')
        output.mkdir();verify_run(args.verify_run.resolve(),output);return
    if not args.fixture: parser.error('Runtime requires a fixture')
    fixture=Path(__file__).with_name('fixtures')/('flat-diagonal.npz' if args.fixture=='flat' else 'curved-split.npz')
    if digest(fixture)!=json.loads(fixture.with_suffix('.json').read_text())['sha256']:
        raise RuntimeError('Fixture hash changed')
    output.mkdir(); summaries=[]; expected=None; baseline=None
    with ExperimentRecord(output,[fixture,fixture.with_suffix('.json')]) as record:
        record.data['intervention']=('Normal compliance absolute row sum versus diagonal, all contacts'
                                     if args.overlap else 'Sequential mesh/plane normal-coefficient scope');record.write()
        arms=('native','neutral','all_true_bulk','all_overlap') if args.overlap else ('native','neutral','mesh_plane_bulk','mesh_true_bulk','all_true_bulk')
        for arm in arms:
            model=Model.load(fixture)
            sim=Simulation([model],dt=.01,sweeps=5,substeps=1,gravity=(0,0,-9.81),
                           cache_capacity=262144,solver_options=SolverSettings(
                               inner=10,residual_forwarding=True,linesearch=False,
                               dat_max_passes=2,affine_bodies=False,joint_dat=False,coupled_contact=False))
            sim.graph=None
            actual=record.case(arm,sim,fixture,expected=expected)
            if expected is None: expected=actual
            s=sim.solvers[0]; hook=None
            if arm!='native':
                hook=DiagonalScope(s,model,arm,output/arm)
                original=s.finish_outer
                def finish():
                    original();hook.save('after')
                s.finish_outer=finish
            q=[sim.worlds[0].positions().copy()]
            try:
                for frame in range(1,201):
                    sim.step();q.append(sim.worlds[0].positions().copy())
                    if not np.isfinite(q[-1]).all(): raise RuntimeError('Nonfinite trajectory')
                    if frame%50==0: print(arm,frame,flush=True)
            finally:
                np.savez_compressed(output/(arm+'.npz'),q=np.asarray(q))
                if hook: (output/(arm+'-outers.json')).write_text(json.dumps(hook.metrics,indent=2))
            q=np.asarray(q)
            if arm=='native': baseline=q
            if arm=='neutral' and not np.array_equal(q,baseline): raise RuntimeError('Neutral trajectory differs')
            z=q[:,:model.soft_vertex_count,2].astype(float); relative=z-z.mean(axis=1,keepdims=True)
            metric=dict(arm=arm,frames=len(q)-1,bitwise_equal_native=bool(np.array_equal(q,baseline)),
                        late_range_mm=float(np.ptp(relative[-50:],axis=0).max()*1000),
                        late_second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(relative[-50:],n=2,axis=0)**2))*1000),
                        stability_accepted=False)
            summaries.append(metric);(output/'summary.json').write_text(json.dumps(summaries,indent=2))
    print(output/'summary.json')


if __name__=='__main__': main()
