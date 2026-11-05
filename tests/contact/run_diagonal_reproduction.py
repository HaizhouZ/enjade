"""Current-AOT reproduction of the historical diagonal/linear-force workflow."""
import argparse
import json
from pathlib import Path

from run_diagonal_planes import ROOT, jacobian, np, Model, Simulation, SolverSettings, CoupledContactSolve
from run_offset_continuity import ResponsePublication, SAMPLES
from evidence import ExperimentRecord,digest
from vertex_lab.common.fields import Field
from scipy.linalg.lapack import sgetrf, sgetri


def inverse_fp32(block):
    """NumPy inv promotes internally; use explicit single-precision LAPACK."""
    if block.dtype!=np.float32:raise TypeError('Runtime block must be FP32')
    lu,piv,info=sgetrf(np.array(block,dtype=np.float32,order='F',copy=True),overwrite_a=True)
    if info!=0:raise RuntimeError(f'FP32 block LU failed: {info}')
    inverse,info=sgetri(lu,piv,overwrite_lu=True)
    if info!=0 or inverse.dtype!=np.float32 or not np.isfinite(inverse).all():
        raise RuntimeError(f'FP32 block inverse failed: {info}')
    return inverse


class PlaneHistorySupport:
    """Fixed-plane experiment: geometric admission union positive AL support."""
    def __init__(self,s,enabled,output):
        self.s=s;self.enabled=enabled;self.output=output;self.events=[];self.frame=0
        self.original=s.complete.prediction_complete
        s.complete.prediction_complete=self.predict

    def predict(self):
        self.frame+=1
        previous=self.s.plane.data.active.numpy().copy()
        self.original()
        self.retain(previous,self.s.integration.positions.numpy()[0],True,0)

    def retain(self,eligible,q,prediction,outer):
        s=self.s;p=s.plane.data
        active=p.active.numpy();state=p.state.numpy();depth=p.depth.numpy()
        table=p.table.numpy()[0]
        start=int(s.integration.integers.numpy()[0,Field.old_q])
        prior=s.integration.scalars.numpy()[0,start:start+q.size].reshape(q.shape)
        additions=[]
        for pi,v in np.argwhere((eligible[:,:,0]!=0)&(active[:,:,0]==0)):
            if v<s.assembly.data.soft:raise RuntimeError('Support experiment only permits rigid-plane rows')
            n=table[pi,:3];old=state[pi,v,:,0].copy();candidate=old.copy()
            if prediction:
                candidate[:3]*=table[pi,10]*table[pi,12]
                candidate[3]=max(table[pi,13],old[3]*table[pi,12])
            c0=np.maximum(table[pi,3]-np.sum(n*prior[v]),np.float32(0))
            penetration=table[pi,3]-np.sum(n*q[v])
            effective=penetration if penetration<0 else penetration-table[pi,10]*c0
            normal=np.sum(n*candidate[:3]);response=normal+candidate[3]*effective
            if normal>0 and response>0:
                additions.append(dict(plane=int(pi),vertex=int(v),before=old.tolist(),after=candidate.tolist(),
                                      depth=float(c0),point=q[v].tolist(),normal_response=float(response)))
                if self.enabled:
                    active[pi,v,0]=1;state[pi,v,:,0]=candidate;depth[pi,v,0]=c0
        self.events.append(dict(frame=self.frame,outer=outer,prediction=prediction,additions=additions))
        if self.enabled and additions:
            mesh=s.contact.history.state.numpy().copy()
            trial=s.integration.trial.numpy().copy();anchor=s.integration.anchor.numpy().copy()
            native_active=p.active.numpy().copy()
            p.active.copy_(active);p.state.copy_(state);p.depth.copy_(depth)
            counts=p.counts.numpy();counts[0]+=len(additions);p.counts.copy_(counts)
            if (not np.array_equal(mesh,s.contact.history.state.numpy())
                or not np.array_equal(trial,s.integration.trial.numpy())
                or not np.array_equal(anchor,s.integration.anchor.numpy())
                or np.any((native_active!=0)&(p.active.numpy()==0))):
                raise RuntimeError('Support publication changed protected state')

    def writeback(self,hook):
        eligible=np.zeros(self.s.plane.data.active.shape,np.int32)
        pairs=hook.cached[1]
        eligible[pairs[:,0],pairs[:,1],0]=1
        self.retain(eligible,self.s.integration.trial.numpy()[0],False,hook.outer)


def historical_response(rows,state,data,q,kn):
    """Keep the archived FP32 operation order, including episode multiplication."""
    ids=rows[:,:4].copy().view(np.int32);weights=rows[:,4:8]
    n=state[:,4:7];kt=state[:,3]
    x=np.sum(q[np.maximum(ids,0)]*weights[:,:,None]*(ids>=0)[:,:,None],axis=1)
    slip=x-data[:,:3];depth=data[:,15]-np.sum(n*x,axis=1)
    ns=np.sum(n*slip,axis=1);oldn=np.sum(n*state[:,:3],axis=1)
    fn=np.maximum(np.float32(0),oldn+kn*np.where(depth<0,depth,depth-data[:,14]))
    ft=state[:,:3]-n*oldn[:,None]-kt[:,None]*(slip-n*ns[:,None])
    length=np.linalg.norm(ft,axis=1);limit=data[:,12]*fn
    ft*=np.minimum(np.float32(1),limit/np.maximum(length,np.float32(1e-30)))[:,None]
    force=n*fn[:,None]+ft;active=fn>0
    eta=np.where(active&(ns<0),data[:,13],np.float32(0))
    force-=(eta*ns)[:,None]*n
    tang=np.where(active&(data[:,12]>0),kt,np.float32(0))
    norm=np.where(active,kn,np.float32(0))+eta
    h=tang[:,None,None]*np.eye(3,dtype=np.float32)+(norm-tang)[:,None,None]*n[:,:,None]*n[:,None,:]
    return force*state[:,7,None],h*state[:,7,None,None]


class HistoricalResponse(ResponsePublication):
    def __init__(self,s,model,arm,output,normal_only=False,canonical_order=False):
        super().__init__(s,arm!='neutral',output)
        self.arm=arm;self.model=model;self.original=s.pcg.solve
        s.pcg.solve=self.solve
        s.dual_calls=(*s.dual_calls,self.writeback)
        self.cached=None
        self.normal_only=normal_only
        self.endpoint_inputs=None
        self.canonical_order=canonical_order

    def publish(self,matrix,rhs):
        s=self.solver;d=s.assembly.data
        previous,_=CoupledContactSolve.dense_operator(s)
        coefficients=d.coefficients.numpy();inverse=d.inverse.numpy()
        original_inverse=inverse.copy();original_rhs=d.rhs.numpy()
        rows=d.rows.numpy();meta=d.metadata.numpy();nodes=len(matrix)//3
        delta=matrix-(previous+previous.T)*np.float32(.5)
        delta=(delta+delta.T)*np.float32(.5)
        blocks=delta.reshape(nodes,3,nodes,3).transpose(0,2,1,3)
        aliases={};entries={}
        for i in range(nodes):
            for j,ref in meta[rows[4*i]:rows[4*i+1]]:
                pair=(min(i,int(j)),max(i,int(j)))
                aliases.setdefault(int(ref)>>2,set()).add(pair)
                entries.setdefault(pair,[]).append((i,int(j),int(ref)))
        for i in range(nodes):
            for j in range(i,nodes):
                if i==j and i<d.soft:continue
                change=blocks[i,j]
                choices=[e for e in entries.get((i,j),[]) if len(aliases[e[2]>>2])==1]
                if not choices:
                    if np.max(abs(change),initial=0)>np.float32(1e-5):
                        raise RuntimeError(f'Missing changed BSR support {(i,j)}')
                    continue
                left,right,ref=max(choices,key=lambda e:bool(e[2]&2))
                change=blocks[left,right]
                if ref&1:change=change.T
                values=change[np.triu_indices(3)] if ref&2 else change.ravel()
                # Disabled control preserves signed zeros and exact bytes.
                if self.enabled:coefficients[ref>>2:(ref>>2)+len(values)]+=values
        if self.enabled:
            for i in range(d.soft):
                at=3*i;inverse[at:at+3,3:6]+=blocks[i,i]
                inverse[at:at+3,:3]=inverse_fp32(matrix[at:at+3,at:at+3])
            for i in range(d.bodies):
                at=3*d.soft+6*i;inverse[at:at+6,:6]=inverse_fp32(matrix[at:at+6,at:at+6])
        d.coefficients.copy_(coefficients);d.inverse.copy_(inverse);d.rhs.copy_(rhs)
        actual,_=CoupledContactSolve.dense_operator(s)
        error=float(np.max(abs(actual-matrix),initial=0))
        if not self.enabled:
            if not np.array_equal(actual,previous) or not np.array_equal(inverse,original_inverse) or not np.array_equal(rhs,original_rhs):
                raise RuntimeError('Disabled publication differs')
        elif error>32*np.finfo(np.float32).eps*max(1,float(abs(matrix).max())):
            raise RuntimeError('BSR publication error')
        return actual,inverse,error

    def solve(self):
        self.outer+=1;s=self.solver;b=self.state();self.save('before')
        if self.canonical_order:
            order=np.lexsort((b['keys'][:,1],b['keys'][:,0]))
            for name in ('slots','inputs','state','keys','data','seen'):
                b[name]=b[name][order]
        if len(b['slots'])!=int(s.integration.status.numpy()[0,1]):
            raise RuntimeError('History and native response extent differ')
        pr,ps,pd=CoupledContactSolve.plane_rows(s,b['trial']);pairs=s.plane_pairs.copy()
        if len(pairs):pd[:,13]=s.plane.data.table.numpy()[0,pairs[:,0],9]
        rows=np.concatenate((b['inputs'],pr));state=np.concatenate((b['state'],ps));data=np.concatenate((b['data'],pd))
        if np.any(data[:,13]!=0):raise RuntimeError('This reproduction requires original zero damping')
        matrix,free=CoupledContactSolve.dense_operator(s);rhs=s.assembly.data.rhs.numpy().copy()
        native_matrix=matrix.copy();native_rhs=rhs.copy()
        centers=s.body_transition.data.trial.numpy()[0,:,:3]
        j=jacobian(rows,b['trial'],centers,np.asarray(self.model.data.vertex_body),self.model.soft_vertex_count,len(rhs));j[:,:,~free]=0
        old_h=rows[:,11:17][:,np.array([[0,1,2],[1,3,4],[2,4,5]])]
        diagonal=np.diag(matrix)-np.einsum('mai,mab,mbi->i',j,old_h,j,optimize=True)
        if np.any(diagonal[free]<=0):raise RuntimeError('Nonpositive bulk')
        inv=np.divide(np.float32(1),diagonal,out=np.zeros_like(diagonal),where=free)
        jn=np.einsum('ma,mai->mi',state[:,4:7],j)
        compliance=np.einsum('mi,i,mi->m',jn,inv,jn)
        kn=state[:,3].copy()
        if self.arm=='diagonal':np.divide(np.float32(100),compliance,out=kn,where=compliance>0)
        f,h=historical_response(rows,state,data,b['trial'],kn)
        if self.enabled:
            matrix+=np.einsum('mai,mab,mbj->ij',j,h-old_h,j,optimize=True)
            rhs+=np.einsum('mai,ma->i',j,f-rows[:,8:11])
        actual,inverse,error=self.publish(matrix,rhs)
        # The published native contact inputs deliberately stay unchanged,
        # matching the old matrix-only oracle. Recovery below owns the new rows.
        self.original()
        dx=s.assembly.data.displacement.numpy().ravel().copy()
        delta=np.einsum('mai,i->ma',j,dx)
        raw=f-np.einsum('mab,mb->ma',h,delta)
        n=state[:,4:7];fn=np.einsum('mi,mi->m',raw,n)
        ft=raw-n*fn[:,None];fn=np.maximum(fn,np.float32(0))
        ft*=np.minimum(np.float32(1),data[:,12]*fn/np.maximum(np.linalg.norm(ft,axis=1),np.float32(1e-30)))[:,None]
        recovered=fn[:,None]*n+ft
        # The archived endpoint re-dots the projected force for episode activity.
        recovered_fn=np.maximum(np.einsum('mi,mi->m',recovered,n),np.float32(0))
        self.cached=(b['slots'],pairs,state,recovered,recovered_fn)
        self.endpoint_inputs=(rows.copy(),data.copy()) if self.normal_only else None
        self.metrics.append(dict(outer=self.outer,bsr_error=error,rows=len(rows),mesh_rows=len(b['slots']),
                                 episode_decision_differences=int(np.count_nonzero((recovered_fn>0)!=(fn>0))),
                                 rho_over_k=np.quantile(kn/state[:,3],[0,.5,1]).tolist() if len(rows) else []))
        frame=(self.outer-1)//5+1;outer=(self.outer-1)%5+1
        if frame in SAMPLES:
            np.savez_compressed(self.output/f'f{frame:03}-o{outer}-solve.npz',rows=rows,state=state,data=data,
                                q=b['trial'],centers=centers,free=free,kn=kn,bulk_diagonal=diagonal,
                                force=f,tangent=h,jacobian=j,matrix=actual,rhs=rhs,inverse=inverse,
                                dx=dx,relative_increment=delta,raw=raw,recovered=recovered,
                                normal_force=fn,recovered_normal_force=recovered_fn,plane_pairs=pairs,
                                mesh_keys=b['keys'],source_slots=b['slots'],native_matrix=native_matrix,native_rhs=native_rhs)

    def writeback(self):
        slots,pairs,state,recovered,fn=self.cached;s=self.solver
        mesh=s.contact.history.state.numpy();plane=s.plane.data.state.numpy()
        native_mesh=mesh[0,slots].copy();native_plane=plane[pairs[:,0],pairs[:,1],:,0].copy()
        endpoint_rows=np.empty((0,20),np.float32)
        if self.enabled and self.normal_only:
            endpoint_rows,data=self.endpoint_inputs
            endpoint_rows[:len(slots),:4]=s.contact.history.ids.numpy()[0,:,slots].copy().view(np.float32)
            endpoint_rows[:len(slots),4:8]=s.contact.history.weights.numpy()[0,:,slots]
            ids=endpoint_rows[:,:4].copy().view(np.int32)
            q=s.integration.trial.numpy()[0]
            x=np.sum(q[np.maximum(ids,0)]*endpoint_rows[:,4:8,None]*(ids>=0)[:,:,None],axis=1)
            slip=x-data[:,:3];n=state[:,4:7]
            oldn=np.einsum('mi,mi->m',state[:,:3],n)
            ns=np.einsum('mi,mi->m',slip,n)
            ft=state[:,:3]-n*oldn[:,None]-state[:,3,None]*(slip-n*ns[:,None])
            ft*=np.minimum(np.float32(1),data[:,12]*fn/np.maximum(np.linalg.norm(ft,axis=1),np.float32(1e-30)))[:,None]
            recovered=fn[:,None]*n+ft
        if self.enabled:
            size=len(slots);mesh[0,slots,:3]=recovered[:size]
            mesh[0,slots,7]=np.where(fn[:size]>0,np.float32(1),state[:size,7]*np.float32(.9))
            plane[pairs[:,0],pairs[:,1],:3,0]=recovered[size:]
            s.contact.history.state.copy_(mesh);s.plane.data.state.copy_(plane)
        actual=s.contact.history.state.numpy()[0,slots]
        actual_plane=s.plane.data.state.numpy()[pairs[:,0],pairs[:,1],:,0]
        if not np.array_equal(actual[:,3],native_mesh[:,3]) or not np.array_equal(actual_plane[:,3],native_plane[:,3]):
            raise RuntimeError('Changed native penalty bookkeeping')
        frame=(self.outer-1)//5+1;outer=(self.outer-1)%5+1
        if frame in SAMPLES:
            np.savez_compressed(self.output/f'f{frame:03}-o{outer}-writeback.npz',
                                mesh=actual,plane=actual_plane,native_mesh=native_mesh,native_plane=native_plane,
                                normal_only=self.normal_only,selected_force=recovered,endpoint_rows=endpoint_rows,
                                trial=s.integration.trial.numpy()[0],anchor=s.integration.anchor.numpy()[0])


def verify(source,output):
    provenance=json.loads((source/'provenance.json').read_text())
    if provenance['status']!='complete' or provenance['changed_files']:raise RuntimeError('Invalid source run')
    for name,checksum in provenance['outputs'].items():
        if digest(source/name)!=checksum:raise RuntimeError(f'Changed output {name}')
    model=Model.load(Path(__file__).with_name('fixtures')/'flat-diagonal.npz')
    owner=np.asarray(model.data.vertex_body);soft=model.soft_vertex_count;records=[]
    for path in sorted(source.glob('*/*-solve.npz')):
        if path.parent.name=='neutral':continue
        a=np.load(path);b=np.load(path.with_name(path.name.replace('-solve','-writeback')))
        rows=a['rows'];j=np.zeros(a['jacobian'].shape,dtype=float)
        for row in range(len(rows)):
            for v,w in zip(rows[row,:4].copy().view(np.int32),rows[row,4:8]):
                if v<0 or w==0:continue
                if v<soft:j[row,:,3*v:3*v+3]+=float(w)*np.eye(3)
                else:
                    body=owner[v];at=3*soft+6*body
                    arm=a['q'][v].astype(float)-a['centers'][body].astype(float)
                    j[row,:,at:at+3]+=float(w)*np.eye(3)
                    j[row,:,at+3:at+6]+=float(w)*np.cross(np.eye(3),arm).T
        j[:,:,~a['free']]=0
        raw=a['force'].astype(float)-np.einsum('eab,ebi,i->ea',a['tangent'].astype(float),j,a['dx'].astype(float))
        n=a['state'][:,4:7].astype(float);fn=np.sum(raw*n,axis=1);t=raw-fn[:,None]*n;fn=np.maximum(fn,0)
        t*=np.minimum(1,a['data'][:,12]*fn/np.maximum(np.linalg.norm(t,axis=1),1e-30))[:,None]
        expected=fn[:,None]*n+t
        if 'normal_only' in b and bool(b['normal_only']):
            fn=np.maximum(np.einsum('mi,mi->m',expected,n),0)
            endpoint=b['endpoint_rows'];ids=endpoint[:,:4].copy().view(np.int32)
            x=np.sum(b['trial'][np.maximum(ids,0)].astype(float)*endpoint[:,4:8,None]*(ids>=0)[:,:,None],axis=1)
            slip=x-a['data'][:,:3].astype(float);old=a['state'][:,:3].astype(float)
            tangent=old-n*np.sum(old*n,axis=1)[:,None]-a['state'][:,3,None]*(slip-n*np.sum(slip*n,axis=1)[:,None])
            tangent*=np.minimum(1,a['data'][:,12]*fn/np.maximum(np.linalg.norm(tangent,axis=1),1e-30))[:,None]
            expected=fn[:,None]*n+tangent
        actual=np.concatenate((b['mesh'][:,:3],b['plane'][:,:3]))
        selected=b['selected_force'] if 'selected_force' in b else a['recovered']
        if not np.array_equal(actual,selected):raise RuntimeError('Writeback differs from selected recovered force')
        if not np.array_equal(b['mesh'][:,3],b['native_mesh'][:,3]) or not np.array_equal(b['plane'][:,3],b['native_plane'][:,3]):
            raise RuntimeError('Penalty bookkeeping differs')
        error=float(np.max(abs(expected-actual),initial=0));scale=max(1,float(np.max(abs(expected),initial=0)))
        if error>2e-5*scale:raise RuntimeError('Independent force oracle failed')
        records.append(dict(snapshot=str(path.relative_to(source)),force_error_N=error,
                            jacobian_error=float(np.max(abs(j-a['jacobian']),initial=0)),writeback_exact=True))
    report=dict(source=str(source),source_provenance_sha256=digest(source/'provenance.json'),
                outputs_verified=len(provenance['outputs']),records=records,
                maximum_force_error_N=max(r['force_error_N'] for r in records),runtime_modified=False)
    (output/'verification.json').write_text(json.dumps(report,indent=2));print(report['maximum_force_error_N'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--verify-run',type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--plane-history-support',action='store_true')
    modes.add_argument('--normal-only',action='store_true')
    modes.add_argument('--canonical-order',action='store_true');args=p.parse_args()
    output=args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT/'results/contact-checks'):p.error('Fresh output required')
    output.mkdir()
    if args.verify_run:
        verify(args.verify_run.resolve(),output);return
    fixture=Path(__file__).with_name('fixtures')/'flat-diagonal.npz'
    if digest(fixture)!=json.loads(fixture.with_suffix('.json').read_text())['sha256']:raise RuntimeError('Changed fixture')
    summaries=[];expected=None;baseline=None;canonical=None
    if args.canonical_order:SAMPLES.update({2,3,4,5})
    with ExperimentRecord(output,[fixture,fixture.with_suffix('.json')]) as record:
        record.data['initialization']='current native target'
        record.data['intervention']='Historical all-contact diagonal normal response with frozen PCG force recovery'
        record.data['preconditioner']='same soft3x3/rigid6x6 block Jacobi; explicit LAPACK sgetrf/sgetri float32 input, computation and output'
        record.write()
        arms=('native','neutral','diagonal','diagonal_support') if args.plane_history_support else ('native','neutral','original_k','diagonal')
        if args.normal_only:
            arms=('native','neutral','diagonal','normal_linear')
            record.data['intervention']='Historical normal-linear recovery: only tangential writeback differs from full-linear diagonal control'
            record.write()
        if args.canonical_order:
            arms=('native','neutral','diagonal','canonical','canonical_repeat')
            record.data['intervention']='Only host FP32 accumulation order: native temporary rows versus canonical contact identity; full linear force recovery'
            record.write()
        if args.plane_history_support:
            record.data['intervention']='Retain geometrically retired rigid-plane rows supported by existing AL force; historical diagonal response unchanged'
            record.write()
        for arm in arms:
            model=Model.load(fixture);sim=Simulation([model],dt=.01,sweeps=5,substeps=1,gravity=(0,0,-9.81),cache_capacity=262144,
                solver_options=SolverSettings(inner=10,residual_forwarding=True,linesearch=False,dat_max_passes=2,affine_bodies=False,joint_dat=False,coupled_contact=False))
            sim.graph=None;s=sim.solvers[0]
            conditions=record.case(arm,sim,fixture,expected=expected)
            if expected is None:expected=conditions
            hook=None if arm=='native' else HistoricalResponse(s,model,
                'diagonal' if arm in ('diagonal_support','normal_linear','canonical','canonical_repeat') else arm,
                output/arm,normal_only=arm=='normal_linear',
                canonical_order=args.canonical_order and arm in ('neutral','canonical','canonical_repeat'))
            support=PlaneHistorySupport(s,arm=='diagonal_support',output) if args.plane_history_support else None
            if support and hook:
                s.dual_calls=(*s.dual_calls,lambda:support.writeback(hook))
            trials=[];anchors=[];original_finish=s.finish_outer
            def finish():
                original_finish()
                trials.append(s.integration.trial.numpy()[0].copy())
                anchors.append(s.integration.anchor.numpy()[0].copy())
            s.finish_outer=finish
            trajectory=[sim.worlds[0].positions().copy()]
            try:
                for frame in range(1,201):
                    sim.step();trajectory.append(sim.worlds[0].positions().copy())
                    if not np.isfinite(trajectory[-1]).all():raise RuntimeError('Nonfinite trajectory')
                    if frame%50==0:print(arm,frame,flush=True)
            finally:
                np.savez_compressed(output/(arm+'.npz'),q=np.asarray(trajectory),
                                    trial=np.asarray(trials),anchor=np.asarray(anchors))
                if hook:(output/(arm+'-outers.json')).write_text(json.dumps(hook.metrics,indent=2))
                if support:(output/(arm+'-plane-support.json')).write_text(json.dumps(support.events,indent=2))
            q=np.asarray(trajectory)
            if arm=='native':baseline=q
            if arm=='neutral' and not np.array_equal(q,baseline):raise RuntimeError('Disabled trajectory mismatch')
            if arm=='canonical':canonical=(q.copy(),np.asarray(trials),np.asarray(anchors))
            if arm=='canonical_repeat':
                repeated=(q,np.asarray(trials),np.asarray(anchors))
                repeat_check={name:bool(np.array_equal(a,b)) for name,a,b in zip(('q','trial','anchor'),canonical,repeated)}
                (output/'repeatability.json').write_text(json.dumps(repeat_check,indent=2))
            z=q[:,:model.soft_vertex_count,2].astype(float);z-=z.mean(axis=1,keepdims=True)
            summaries.append(dict(arm=arm,frames=len(q)-1,late_range_mm=float(np.ptp(z[-50:],axis=0).max()*1000),
                                  late_second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(z[-50:],n=2,axis=0)**2))*1000),
                                  initialization=record.data['initialization'],accepted=False))
            (output/'summary.json').write_text(json.dumps(summaries,indent=2))


if __name__=='__main__':main()
