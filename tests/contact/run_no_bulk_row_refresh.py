"""Compare retained/live solve rows in the verified target no-bulk branch."""
import argparse
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[2]
os.environ['VERTEX_NATIVE_DIR']=str(ROOT/'build/native')
os.environ['VERTEX_KERNEL_LIBRARY']=str(ROOT/'build/native/artifacts')
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests/motosim')]
import numpy as np
from scipy.linalg.lapack import sgetrf,sgetri
from vertex_lab.solver import runtime
from vertex_lab.common.fields import Field
import vertex_lab.solver.coupled_contact as contact
from evidence import ExperimentRecord


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--native-history', action='store_true')
    modes.add_argument('--history-births', action='store_true')
    modes.add_argument('--physical-clip', action='store_true')
    modes.add_argument('--minmap', action='store_true')
    modes.add_argument('--native-layout', action='store_true')
    modes.add_argument('--finish-buffers', action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):parser.error('Fresh contact-checks output required')
    out.mkdir(parents=True);stage=out/'reference';stage.mkdir()
    fixtures=Path(__file__).parent/'fixtures'
    with zipfile.ZipFile(fixtures/'no-bulk-reference.zip') as z:
        for member,name in [('results/primal-no-bulk/run.py','run.py'),('results/vertex-primal-pcg/native_pcg.py','native_pcg.py')]:
            (stage/name).write_bytes(z.read(member))
    with zipfile.ZipFile(fixtures/'al-fb-reference.zip') as z:
        if args.minmap:(stage/'minmap.py').write_bytes(z.read('results/fb-native-lifecycle/minmap.py'))
        if args.native_layout or args.finish_buffers:(stage/'lifecycle.py').write_bytes(z.read('results/fb-native-lifecycle/run.py'))
    sys.path.insert(0,str(stage))
    from native_pcg import NativePCG
    original_native_call=NativePCG.__call__
    original_simulation=runtime.Simulation;original_inverse=np.linalg.inv;original_argv=sys.argv.copy()
    expected=None;summaries=[];live_previous=None;original_contact=contact.primal_contact;original_fb=contact.fb_at_state
    inputs=[stage/'run.py',stage/'native_pcg.py',fixtures/'no-bulk-reference.zip',fixtures/'al-fb-reference.zip']
    if args.minmap:
        inputs.append(stage/'minmap.py');helper=runpy.run_path(str(stage/'minmap.py'))
        helper['check'](original_fb)
    if args.native_layout or args.finish_buffers:
        inputs.append(stage/'lifecycle.py')
        module=ast.parse((stage/'lifecycle.py').read_text())
        function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='native_layout_pcg')
        publisher_code=compile(ast.Module(body=[function],type_ignores=[]),str(stage/'lifecycle.py'),'exec')
    with ExperimentRecord(out,inputs) as record:
        record.data['intervention']=('Physical projection in all arms; only normal FB vs min-map coefficients' if args.minmap else 'Live rows: physical-force Coulomb projection with consistent internal re-encoding' if args.physical_clip else 'Live rows: every-outer vs birth-only physical-history initialization' if args.history_births else 'Live rows: carried internal multipliers vs native physical-history initialization' if args.native_history else 'Only solve-row refresh: retained vs live; same target no-bulk FB/radial PCG');record.write()
        if args.native_layout:
            record.data['intervention']='Projected FB fixed; diagnostic packing vs installed BSR and original solver PCG';record.write()
        if args.finish_buffers:
            record.data['intervention']='Projected FB and installed PCG fixed; publish physical force into recovery buffers before native finish';record.write()
        tags=('fb-control','minmap-1','minmap-2') if args.minmap else ('live-control','clipped-1','clipped-2') if args.physical_clip else ('history-control','births-1','births-2') if args.history_births else ('live-control','history-1','history-2') if args.native_history else ('retained','live-1','live-2')
        if args.native_layout:tags=('packed-control','native-1','native-2')
        if args.finish_buffers:tags=('finish-control','published-1','published-2')
        for tag in tags:
            rows=[];initial=[];forces=[];inversions=0;soft=0
            publisher_counts={};native_layout=args.finish_buffers or (args.native_layout and tag.startswith('native-'))
            finish_audit=dict(calls=0,nonfinite_before=0,published=0)
            def physical_step(bulk,rhs,J,gap,lam,friction,dt,pcg):
                result=original_contact(bulk,rhs,J,gap,lam,friction,dt,pcg)
                dx,force,updated,omega,residual=result
                before=force.copy()
                def violation(value):
                    return (float(np.maximum(-value[:,0],0).max(initial=0)),float(np.maximum(np.linalg.norm(value[:,1:],axis=1)-friction*np.maximum(value[:,0],0),0).max(initial=0)))
                negative,excess=violation(force)
                if args.minmap or args.native_layout or args.finish_buffers or tag.startswith('clipped-'):
                    force[:,0]=np.maximum(force[:,0],np.float32(0));contact.disk(force,friction)
                    dt2=np.float32(dt)*np.float32(dt)
                    np.divide(force,dt2*omega,out=updated,where=omega!=0);updated[omega==0]=0
                    scale=np.maximum(np.einsum('ij,j,ij->i',J,1/np.diag(bulk),J),np.float32(1e-12)).reshape(-1,3)
                    _,D,t=contact.primal_contact_coefficients(gap,scale,lam,friction,dt)
                    residual=float(abs(omega.ravel()*(J@dx)+D*(dt2*updated.ravel())-t).max(initial=0))
                post_negative,post_excess=violation(force)
                forces.append(dict(negative_N=negative,friction_excess_N=excess,after_negative_N=post_negative,after_friction_excess_N=post_excess,projection_N=float(abs(force-before).max(initial=0))))
                return dx,force,updated,omega,residual
            def inverse(matrix):
                nonlocal inversions
                assert matrix.dtype==np.float32 and matrix.shape in ((3,3),(6,6))
                lu,piv,info=sgetrf(np.array(matrix,order='F',copy=True),overwrite_a=True);assert info==0
                value,info=sgetri(lu,piv,overwrite_lu=True);assert info==0 and np.isfinite(value).all()
                inversions+=1;return value
            def construct(models,*positional,**kwargs):
                nonlocal expected,soft
                soft=models[0].soft_vertex_count;path=out/'model.npz'
                if not path.exists():models[0].save(path)
                simulation=original_simulation(models,*positional,**kwargs);simulation.graph=None
                expected=record.case(tag,simulation,path,expected=expected)
                solver=simulation.solvers[0];admit=solver.admit_rows;accept=solver.accept
                if args.finish_buffers:
                    finish=solver.finish_outer
                    def observed_finish():
                        mesh=solver.contact.inputs.numpy()
                        plane=solver.plane.data.recovered.numpy()
                        slots=solver.slots;pairs=solver.plane_pairs;n=len(slots)
                        finish_audit['calls']+=1
                        finish_audit['nonfinite_before']+=int((~np.isfinite(mesh[0,slots,17:20])).sum())
                        finish_audit['nonfinite_before']+=int((~np.isfinite(plane[pairs[:,0],pairs[:,1],:,0])).sum())
                        if tag.startswith('published-'):
                            mesh[0,slots,17:20]=solver.contact_force[:n]
                            plane[pairs[:,0],pairs[:,1],:,0]=solver.contact_force[n:]
                            solver.contact.inputs.copy_(mesh)
                            solver.plane.data.recovered.copy_(plane)
                            finish_audit['published']+=1
                        finish()
                    solver.finish_outer=observed_finish
                if native_layout:
                    namespace=dict(np=np,solver=solver,counts=publisher_counts,original_pcg=solver.pcg.solve)
                    exec(publisher_code,namespace)
                    def native_call(owner,matrix,vector):
                        publisher_counts['native_pcg_calls']=publisher_counts.get('native_pcg_calls',0)+1
                        return namespace['native_layout_pcg'](matrix,vector)
                    NativePCG.__call__=native_call
                def observed_accept(reset):
                    if reset:
                        s=solver.integration;begin=int(s.integers.numpy()[0,Field.inertia])
                        target=s.scalars.numpy()[0,begin:begin+s.trial.numel()].reshape(s.trial.shape)
                        trial=s.trial.numpy().copy();anchor=s.anchor.numpy().copy()
                        assert np.max(abs(trial[0,:soft]-target[0,:soft]))<1e-8
                        initial.append(dict(trial=trial,target=target.copy(),anchor=anchor))
                    return accept(reset)
                def refresh(keys,ids,weights,states,data,jacobian):
                    previous=solver.contact_rows
                    if tag!='retained':solver.contact_rows={}
                    admit(keys,ids,weights,states,data,jacobian)
                    support_changed=normal_changed=seeded=0;seed_difference=0.
                    s=solver.integration
                    dt=np.float32(s.scalars.numpy()[0,int(s.integers.numpy()[0,Field.dt])]);dt2=dt*dt
                    for i,key in enumerate(keys):
                        row=solver.contact_rows[key]
                        if key in previous:
                            old=previous[key]
                            support_changed+=int(not np.array_equal(old.support,row.support))
                            normal_changed+=int(not np.array_equal(old.normal,row.normal))
                        if tag!='retained' and key in previous:
                            row.multipliers[0]=old.multipliers[0]
                            row.multipliers[1:]=row.frame[1:]@(old.frame[1:].T@old.multipliers[1:])
                            row.omega[:]=old.omega
                        if tag.startswith('history-') or (tag.startswith('births-') and key not in previous):
                            physical=row.frame@states[i,:3]
                            seed_difference=max(seed_difference,float(abs(physical-dt2*row.multipliers).max()))
                            row.multipliers[:]=physical/dt2;row.omega[:]=1
                            seeded+=int(np.any(physical))
                    rows.append(dict(live=len(keys),solved=len(solver.contact_rows),
                        removed=len(previous.keys()-solver.contact_rows.keys()),
                        support_changed=support_changed,normal_changed=normal_changed,
                        history_seeded=seeded,seed_difference_N=seed_difference))
                solver.admit_rows=refresh;solver.accept=observed_accept
                return simulation
            runtime.Simulation=construct;np.linalg.inv=inverse
            if args.physical_clip or args.minmap or args.native_layout or args.finish_buffers:contact.primal_contact=physical_step
            if tag.startswith('minmap-'):
                def minmap_state(gap,scale,multipliers,friction,dt):
                    return helper['normal_minmap'](gap,scale,multipliers,friction,dt,original_fb)
                contact.fb_at_state=minmap_state
            sys.argv=[str(stage/'run.py'),'--tag',str(out/tag),'--frames','200']
            print('START',tag,flush=True)
            try:
                namespace=runpy.run_path(str(stage/'run.py'),run_name='__main__');del namespace
            finally:
                runtime.Simulation=original_simulation;np.linalg.inv=original_inverse;sys.argv=original_argv;contact.primal_contact=original_contact;contact.fb_at_state=original_fb
                NativePCG.__call__=original_native_call
                (out/(tag+'-rows.json')).write_text(json.dumps(rows,indent=2))
                if forces:(out/(tag+'-forces.json')).write_text(json.dumps(forces,indent=2))
                if initial:np.savez_compressed(out/(tag+'-initial.npz'),**{k:np.asarray([i[k] for i in initial]) for k in initial[0]})
            with np.load(out/(tag+'.npz')) as saved:q=saved['q'].copy()
            counts=json.loads((out/(tag+'.json')).read_text())['counts']
            assert counts['pcg']==len(rows)==1000 and inversions==123000 and len(initial)==200
            assert counts['bulk_factor']==counts['bulk_solve']==counts['cr']==0
            assert q.shape[0]==201 and np.isfinite(q).all()
            z=q[:,:soft,2].astype(float);z-=z.mean(axis=1,keepdims=True)
            r=dict(tag=tag,counts=counts,late_range_mm=float(np.ptp(z[-50:],axis=0).max()*1000),
                late_rms_mm=float(np.sqrt(np.mean(np.diff(z[-50:],n=2,axis=0)**2))*1000),
                impact_rms_mm=float(np.sqrt(np.mean(np.diff(z[10:60],n=2,axis=0)**2))*1000),
                removed_rows=sum(x['removed'] for x in rows),support_changed=sum(x['support_changed'] for x in rows),
                normal_changed=sum(x['normal_changed'] for x in rows),
                history_seeded=sum(x['history_seeded'] for x in rows),
                max_seed_difference_N=max(x['seed_difference_N'] for x in rows))
            if forces:
                assert len(forces)==1000
                r['physical_force_audit']={key:max(f[key] for f in forces) for key in forces[0]}
            if native_layout:
                assert publisher_counts['native_pcg_calls']==1000
                r['installed_pcg_audit']=publisher_counts
            if args.finish_buffers:
                assert finish_audit['calls']==1000
                r['finish_audit']=finish_audit
            if tag=='published-1':live_previous=q
            if tag=='published-2':r['repeat_q_max_abs_difference_m']=float(abs(q-live_previous).max())
            if tag in ('live-1','history-1','births-1','clipped-1','minmap-1','native-1'):live_previous=q
            if tag in ('live-2','history-2','births-2','clipped-2','minmap-2','native-2'):r['repeat_q_max_abs_difference_m']=float(abs(q-live_previous).max())
            summaries.append(r);(out/'metrics.json').write_text(json.dumps(summaries,indent=2)+'\n')
            print('RESULT',json.dumps(r),flush=True);gc.collect()


if __name__=='__main__':main()
