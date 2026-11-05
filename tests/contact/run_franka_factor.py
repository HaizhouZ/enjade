"""Experimental normal-stiffness transfer; fixed sandwich and Franka controls."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types
import shutil

ROOT=Path(__file__).resolve().parents[2]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['VERTEX_NATIVE_DIR']=str(ROOT/'build/native')
os.environ['VERTEX_KERNEL_LIBRARY']=str(ROOT/'build/native/artifacts')
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'examples'),str(ROOT/'tests/motosim')]
import numpy as np
from vertex_lab.solver.runtime import Simulation,SolverSettings
from vertex_lab.solver.coupled_contact import CoupledContactSolve
from vertex_lab.common.fields import Field
from vertex_lab.common import runtime as gpu
from vertex_lab.model.scene import Model
from vertex_lab.model.trajectory import RecordedJointTrajectory
from evidence import ExperimentRecord,digest
from franka_contact_factor import ContactFactor

SOURCE=ROOT/'build/production-acceptance/franka-combined'
FIXTURE_HASHES={
    'model.npz':'3cfc487b729fdd7edaf0440d777bc07f9282415aa4e06f6b0f0b8eb54901c18f',
    'motion.npz':'91beeae0e54ef8b011a50a71e23b1aae4c6ec1eed6302fd6322b390b47b34b66',
    'run.json':'e1a46d37f0ebdd324a02310800f43c974e45d5763ad651ad62a07c4aec58eff8',
}


def dense_oracle(adapter,matrix,rhs,force,h):
    solver=adapter.solver
    solver.dense_operator=types.MethodType(CoupledContactSolve.dense_operator,solver)
    solver.plane_rows=types.MethodType(CoupledContactSolve.plane_rows,solver)
    st=adapter.state
    # Independent dense Jacobian, constructed from native geometric supports.
    history=solver.contact.history
    slots=st['slots'];q=solver.integration.trial.numpy()[0]
    native_rows=solver.contact.inputs.numpy()[0,slots]
    plane_rows=solver.plane_rows(q)[0]
    native_rows=np.concatenate((native_rows,plane_rows))
    ids=native_rows[:,:4].copy().view(np.int32);weights=native_rows[:,4:8]
    J=np.zeros((len(native_rows),3,len(rhs)),np.float32)
    centers=solver.body_transition.data.trial.numpy()[0,:,:3]
    soft=adapter.data.soft
    for i in range(len(ids)):
        for vertex,weight in zip(ids[i],weights[i]):
            if vertex<0 or weight==0:continue
            if vertex<soft:J[i,:,3*vertex:3*vertex+3]+=weight*np.eye(3,dtype=np.float32)
            else:
                owner=adapter.vertex_body[vertex-soft];at=3*soft+6*owner
                x,y,z=q[vertex]-centers[owner]
                J[i,:,at:at+3]+=weight*np.eye(3,dtype=np.float32)
                J[i,:,at+3:at+6]-=weight*np.array([[0,-z,y],[z,0,-x],[-y,x,0]],np.float32)
    native_matrix,free=solver.dense_operator();J[:,:,~free]=0
    n=st['prior'][:,4:7];old=st['prior'][:,:3]
    ln=np.sum(n*old,axis=1)
    gap=-(st['depth']-np.where(st['depth']>=0,st['parameters'][:,14],0))
    normal=np.maximum(0,ln-st['kn']*gap)
    tangent=old-ln[:,None]*n-st['kt'][:,None]*(st['slip']-n*np.sum(n*st['slip'],axis=1)[:,None])
    length=np.linalg.norm(tangent,axis=1);limit=st['parameters'][:,12]*normal
    tangent*=np.minimum(1,limit/np.maximum(length,np.float32(1e-30)))[:,None]
    expected_f=(normal[:,None]*n+tangent)*st['prior'][:,7,None]
    expected_h=np.zeros_like(h)
    for i in range(len(n)):
        if normal[i]>0:
            P=np.eye(3,dtype=np.float32)-np.outer(n[i],n[i])
            expected_h[i]=st['kn'][i]*np.outer(n[i],n[i])
            if st['parameters'][i,12]>0:expected_h[i]+=st['kt'][i]*P
            expected_h[i]*=st['prior'][i,7]
    native_H=native_rows[:,11:17][:,np.array([[0,1,2],[1,3,4],[2,4,5]])]
    same_matrix=native_matrix+np.einsum('mai,mab,mbj->ij',J,h-native_H,J,optimize=True)
    same_rhs=solver.assembly.data.rhs.numpy().reshape(-1)+np.einsum('mai,ma->i',J,force-native_rows[:,8:11])
    errors={}
    for key,a,e in (('matrix',matrix.toarray(),same_matrix),('rhs',rhs,same_rhs),('force',force,expected_f),('H',h,expected_h)):
        error=float(abs(a-e).max(initial=0));scale=float(abs(e).max(initial=1))
        errors[key]=dict(absolute=error,relative=error/scale)
    if any(row['relative']>64*np.finfo(np.float32).eps for row in errors.values()):
        print('ORACLE_DIFFERENCE',adapter.outer,errors,flush=True)
        np.savez('/tmp/franka-sparse-oracle.npz',actual=matrix.toarray(),expected=same_matrix,rhs=rhs,expected_rhs=same_rhs,f=force,expected_f=expected_f,h=h,expected_h=expected_h)
        raise AssertionError(errors)
    adapter.oracle_rows.append(errors)


def observe(sim,adapter):
    solver=sim.solvers[0];state=solver.integration
    initial=[];outer=[]
    accept=solver.accept;finish=solver.finish_outer
    def entry(reset):
        if reset:
            begin=int(state.integers.numpy()[0,Field.inertia])
            target=state.scalars.numpy()[0,begin:begin+state.trial.numel()].reshape(state.trial.shape)
            trial=state.trial.numpy()
            error=float(abs(trial[0,:solver.assembly.data.soft]-target[0,:solver.assembly.data.soft]).max(initial=0))
            assert error<1e-8,('target initial',error)
            body_error=0.
            if solver.assembly.data.body_dofs==12:
                body=solver.body_transition.data
                active=body.mode.numpy()==0
                body_error=float(abs(body.trial.numpy()[0,active]-body.inertia.numpy()[0,active]).max(initial=0))
                assert body_error<1e-8,('ABD target initial',body_error)
            initial.append(dict(frame=len(initial)+1,error=error,body_error=body_error,
                trial_sha256=hashlib.sha256(trial.tobytes()).hexdigest(),target_sha256=hashlib.sha256(target.tobytes()).hexdigest()))
        return accept(reset)
    def end():
        finish()
        q=state.trial.numpy()[0];a=state.anchor.numpy()[0]
        outer.append(dict(outer=len(outer),trial_anchor_mm=float(np.linalg.norm(q-a,axis=1).max(initial=0)*1000)))
    solver.accept=entry;solver.finish_outer=end
    return initial,outer


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=('preflight','sandwich','disabled','native','zero','history'),required=True)
    args=p.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'results/contact-checks'):p.error('Fresh contact-checks output required')
    if args.case in ('zero', 'history'):
        try:
            for name in ('preflight', 'native', 'disabled'):
                provenance=json.loads((out.parent/name/'provenance.json').read_text())
                assert provenance['status']=='complete' and not provenance['changed_files']
                for filename, sha in provenance['files'].items():
                    path=Path(filename)
                    roots=(ROOT/'src', ROOT/'tests/contact', ROOT/'build/native', ROOT/'tests/motosim')
                    if any(path.is_relative_to(folder) for folder in roots):
                        assert path.is_file() and digest(path)==sha, filename
            assert json.loads((out.parent/'preflight/validation.json').read_text())['disabled_bitwise_equal']
            assert json.loads((out.parent/'disabled/neutrality.json').read_text())['bitwise_equal']
        except (OSError, KeyError, AssertionError, ValueError) as error:
            p.error(f'Run matching preflight/native/disabled controls in this suite first: {error}')
    out.mkdir(parents=True)
    inputs=[Path(__file__),ROOT/'tests/contact/franka_contact_factor.py']
    if args.case not in ('preflight','sandwich'):
        inputs += [SOURCE/name for name in FIXTURE_HASHES]
    with ExperimentRecord(out,inputs) as record:
        if args.case in ('preflight','sandwich'):
            from scenes import build,control
            outputs=[]
            for mode in (('native','disabled','enabled') if args.case=='preflight' else ('native','disabled','zero-1','history-1','zero-2','history-2')):
                model,meta=build('cloth_sandwich')
                sim=Simulation([model],dt=.01,sweeps=5,gravity=meta['gravity'],cache_capacity=262144,
                    solver_options=SolverSettings(inner=10,residual_forwarding=True,linesearch=False))
                model.save(out/(mode+'-model.npz'))
                record.case(mode,sim,out/(mode+'-model.npz'))
                algo=None
                if mode!='native':
                    algo=ContactFactor(sim.solvers[0],model,.01,mode=='enabled' or mode.startswith('zero'),enabled=mode!='disabled',oracle=dense_oracle if args.case=='preflight' and mode=='enabled' else None)
                    algo.oracle_rows=[]
                q=[sim.worlds[0].positions().copy()]
                initial,outer=observe(sim,algo)
                for f in range(1,(40 if args.case=='preflight' else 200)+1):
                    control(sim.worlds[0],'cloth_sandwich',f*.01);sim.step();q.append(sim.worlds[0].positions().copy())
                outputs.append(np.asarray(q));np.savez_compressed(out/(mode+'.npz'),q=q)
                if mode=='disabled':assert np.array_equal(outputs[0],outputs[1]),'Disabled differs from native'
                if args.case=='preflight' and mode=='enabled':
                    (out/'oracle.json').write_text(json.dumps(algo.oracle_rows,indent=2))
                    (out/'assembly.json').write_text(json.dumps(algo.records,indent=2))
                (out/(mode+'-initial.json')).write_text(json.dumps(initial))
                if algo is not None:(out/(mode+'-assembly.json')).write_text(json.dumps(algo.records))
            summaries=[]
            for mode,q in zip((('native','disabled','enabled') if args.case=='preflight' else ('native','disabled','zero-1','history-1','zero-2','history-2')),outputs):
                height=q[-50:,:model.soft_vertex_count,2].copy();height-=height.mean(axis=1,keepdims=True)
                summaries.append(dict(mode=mode,late_range_mm=float(np.ptp(height,axis=0).max()*1000),second_difference_rms_mm=float(np.sqrt(np.mean(np.diff(height,n=2,axis=0)**2))*1000)))
            (out/'validation.json').write_text(json.dumps(dict(disabled_bitwise_equal=True,oracle_count=len(algo.oracle_rows) if args.case=='preflight' else 0,frames=40 if args.case=='preflight' else 200,summaries=summaries),indent=2))
            return
        assert all(digest(SOURCE/name)==sha for name,sha in FIXTURE_HASHES.items()), 'Franka saved input changed'
        scene=out/'scene';scene.mkdir()
        for name in FIXTURE_HASHES: shutil.copyfile(SOURCE/name,scene/name)
        model=Model.load(scene/'model.npz');meta=json.loads((scene/'run.json').read_text())
        motion=np.load(scene/'motion.npz');reference=motion['joint_targets'].copy()
        sim=Simulation([model],dt=meta['dt'],sweeps=5,
            solver_options=SolverSettings(inner=10,residual_forwarding=True,linesearch=True,
                joint_dat=True,dat_max_passes=8,affine_bodies=True))
        solver=sim.solvers[0];world=sim.worlds[0]
        assert solver.assembly.data.body_dofs==12 and sim.substeps==1
        algo=ContactFactor(solver,model,sim.dt,args.case=='zero',enabled=args.case!='disabled') if args.case!='native' else None
        initial,outer=observe(sim,algo)
        meta.update(experiment_revision='coherent-normal-K-v2',outer=5,inner=10,rf=True,linesearch=True,joint_dat=True,dat_passes=8,body_dofs=12,
                    force_seed=args.case,
                    source=str(ROOT/'src'),position_initial='inertial target',graph=False,
                    control='Immutable recorded joint targets; GPU live gravity compensation',
                    input_motion_sha256=digest(scene/'motion.npz'))
        (scene/'run.json').write_text(json.dumps(meta,indent=2))
        record.case(args.case,sim,scene/'model.npz')
        clock=gpu.zeros((4,),dtype='int32')
        controller=RecordedJointTrajectory(reference,gravity_compensation=True)
        control_calls=controller.bind(sim,clock)
        q=[world.positions().copy()];poses=[world.body_pose.numpy().copy()];controls=[];rows=[]
        rest=np.asarray(model.rest);n=model.soft_vertex_count
        patch=(abs(rest[:n,0]-.22)<.016)&(abs(rest[:n,1]+.17525)<.02)
        tri=np.asarray(model.data.tri_indices);inv=np.asarray(model.data.tri_poses)
        failure=None;started=time.monotonic()
        try:
            for frame in range(1,1261):
                clock.copy_(np.array([0,frame-1,0,0],np.int32))
                for control in control_calls: control()
                controls.append(world.joint_control.numpy().copy())
                sim.step()
                point=world.positions();pose=world.body_pose.numpy().copy()
                assert np.isfinite(point).all() and np.isfinite(pose).all()
                q.append(point);poses.append(pose)
                F=np.stack((point[tri[:,1]]-point[tri[:,0]],point[tri[:,2]]-point[tri[:,0]]),-1)@inv
                sv=np.linalg.svd(F,compute_uv=False)[:,0]
                row=dict(frame=frame,patch_center_m=point[:n][patch].mean(0).tolist(),cloth_min_z_m=float(point[:n,2].min()),
                         cloth_max_z_m=float(point[:n,2].max()),max_stretch=float(sv.max()),p99_stretch=float(np.quantile(sv,.99)))
                rows.append(row)
                if frame%30==0:
                    status=dict(case=args.case,frame=frame,seconds=time.monotonic()-started,**{k:v for k,v in row.items() if k!='frame'})
                    (out/'progress.json').write_text(json.dumps(status,indent=2));print(status,flush=True)
        except Exception as error:
            failure=repr(error)
            raise
        finally:
            np.savez_compressed(scene/'trajectory.npz',q=q,pose=poses,control=controls,dt=sim.dt)
            (out/'initial.json').write_text(json.dumps(initial))
            (out/'outers.json.gz').write_bytes(gzip.compress(json.dumps(dict(geometry=outer,force=algo.records if algo else [])).encode()))
            (scene/'report.json').write_text(json.dumps(dict(frames=len(q)-1,error=failure,rows=rows,passed=False,visual_review_pending=True),indent=2))
            mapped=sorted(set(line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if '/build/native/' in line and '.so' in line))
            assert mapped
            record.data['mapped_native_libraries']={name:digest(name) for name in mapped}
            record.data['actual_frames']=len(q)-1;record.data['pcg_calls']=algo.outer if algo else len(outer)
            record.write()
        assert len(initial)==1260 and len(outer)==6300
        if args.case=='disabled':
            native_path=out.parent/'native'/'scene/trajectory.npz'
            native=np.load(native_path)
            assert np.array_equal(native['q'],np.asarray(q)) and np.array_equal(native['pose'],np.asarray(poses)), 'Disabled differs from native'
            (out/'neutrality.json').write_text(json.dumps(dict(bitwise_equal=True,frames=1260)))
        sys.path.insert(0,str(ROOT/'tests/robot'))
        from check_fold_transport import check
        try:result=check(scene)
        except AssertionError as error:result=dict(no_early_release=False,error=str(error))
        (out/'transport.json').write_text(json.dumps(result,indent=2))
        print('TRANSPORT',result,flush=True)


if __name__=='__main__':main()
