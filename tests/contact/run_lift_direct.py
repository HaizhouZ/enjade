"""Restore a successful grasp and isolate inner accuracy with five outer."""
import argparse, copy, json, time
from pathlib import Path
import numpy as np
import run_franka_gpu as base
from run_pcg_lift_outer import Snapshot, checksum
from run_direct_contact import DirectSolve
from franka_center_hold import CenterHoldController
from evidence import ExperimentRecord, digest


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--pcg-inner',type=int,nargs='+');ap.add_argument('--topology-coarse',action='store_true');ap.add_argument('--cloth-only',action='store_true');ap.add_argument('--coarse-before',action='store_true');a=ap.parse_args();assert not a.coarse_before or a.topology_coarse;assert not a.cloth_only or a.topology_coarse;assert not(a.pcg_inner and a.topology_coarse);assert not a.pcg_inner or (a.pcg_inner[0]==10 and min(a.pcg_inner)>=1)
    src=a.source.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    with ExperimentRecord(out,inputs=[__file__]) as record:
        model,meta,ref,sim,clock,controls,traj=base.setup(1600)
        world=sim.worlds[0];solver=sim.solvers[0];n=model.soft_vertex_count
        model.save(out/'model.npz')
        with np.load(src/'model.npz') as old,np.load(out/'model.npz') as new:
            assert old.files==new.files and all(np.array_equal(old[k],new[k]) for k in old.files),'Model differs'
        old_prov=json.loads((src/'provenance.json').read_text())
        unchanged={p:h==digest(p) for p,h in old_prov['files'].items() if '/src/' in p or '/build/native/' in p}
        assert all(unchanged.values()),'Production or AOT differs from223'
        savedrun=json.loads((src/'run.json').read_text());frame=savedrun['branch_frame']
        controller=CenterHoldController(model,meta,ref,sim.dt)
        with np.load(src/'prefix.npz') as prefix:
            assert len(prefix['q'])==frame+1
            for f in range(frame+1):
                ref[f+1]=controller.step(f,prefix['q'][f],prefix['poses'][f])
                traj.targets[f+1].copy_(ref[f+1].astype(np.float32))
            controller.observe(prefix['q'][-1],prefix['poses'][-1])
        controller.export(out)
        assert json.loads((out/'state-controller.json').read_text())==json.loads((src/'state-controller.json').read_text()),'Controller replay differs'
        snap=Snapshot(dict(sim=sim,clock=clock,trajectory=traj))
        manifest=json.loads((src/'snapshot-manifest.json').read_text());by_path={p:(t,arr) for p,t,arr,h in snap.items}
        assert set(by_path)=={m['path'] for m in manifest},str((set(by_path)-{m['path'] for m in manifest},{m['path'] for m in manifest}-set(by_path)))
        restored=[]
        with np.load(src/'device-snapshot.npz') as state:
            for m in manifest:
                t,_=by_path[m['path']];arr=state[str(m['index'])]
                assert tuple(t.shape)==arr.shape and checksum(arr)==m['sha256']
                t.copy_(arr);assert checksum(t.numpy())==m['sha256'];restored.append((m['path'],t,arr.copy(),m['sha256']))
        snap.items=restored;sim.time=frame*sim.dt;sim.failed=False;sim.sweeps=5
        saved_time=sim.time;saved_cpu=copy.deepcopy(controller.__dict__,{id(model):model})
        record.case('restored223',sim,out/'model.npz')
        record.data.update(source=str(src),source_snapshot_sha256=digest(src/'device-snapshot.npz'),all_restored_tensors=len(restored),controller_replay_exact=True,source_and_AOT_unchanged=unchanged,intervention=('native PCG inner '+str(a.pcg_inner)+'; fixed5outer' if a.pcg_inner else 'native RF10 versus full direct; both5outer'),physical_acceptance=False);record.write()
        print('RESTORED',len(restored),'frame',frame,flush=True)
        basis=None
        if a.topology_coarse:
            from topology_coarse import TopologyBasis,CoarseCorrection,PreCoarseCorrection
            basis=TopologyBasis(model,out)
            record.data['intervention']='nativeRF10 plus fixed topology coarse residual correction; all5outer';record.data['coarse_includes_robot']=not a.cloth_only;record.data['coarse_stage']='before PCG' if a.coarse_before else 'after PCG';record.write()
        finish=solver.finish_outer;samples=[];step_index=0;outer_index=0
        def observed_finish():
            nonlocal outer_index
            finish();outer_index+=1
            samples.append((step_index,outer_index,solver.integration.anchor.numpy()[0,:n,2].copy(),solver.plane.data.state.numpy()[0,:n,:,0].copy()))
        solver.finish_outer=observed_finish
        branches=([('native',10)]+([] if a.cloth_only else [('body',10)])+[('topology16',10),('topology64',10)] if a.topology_coarse else [(f'inner{k}',k) for k in a.pcg_inner] if a.pcg_inner else [('pcg5',10),('direct5',None)])
        for mode,inner in branches:
            snap.restore();sim.time=saved_time;sim.failed=False
            controller.__dict__.clear();controller.__dict__.update(copy.deepcopy(saved_cpu,{id(model):model}))
            branch=out/mode;branch.mkdir();samples=[];linear=[];
            if inner is not None:
                from vertex_lab.aot.dispatch import programs
                solver.pcg.inner=inner
                bound_solve=programs().solver.pcg.bind_kernel_pcg(solver.pcg,solver.assembly.data.body_dofs)
                def measured_solve():
                    bound_solve()
                    if step_index==0:
                        d=solver.assembly.data
                        linear.append(dict(outer=len(linear)+1,inner=inner,solution_norm=float(np.linalg.norm(d.solution.numpy())),residual_norm=float(np.linalg.norm(d.residual.numpy())),rhs_norm=float(np.linalg.norm(d.rhs.numpy()))))
                solver.pcg.solve=measured_solve
            qs=[world.positions()];ps=[world.body_pose.numpy()];cs=[];obs=[];cost=[]
            direct=DirectSolve(solver,branch) if mode=='direct5' else None
            coarse=(PreCoarseCorrection if a.coarse_before else CoarseCorrection)(solver,basis,{'body':0,'topology16':16,'topology64':64}[mode],branch,include_body=not a.cloth_only) if a.topology_coarse and mode!='native' else None
            try:
                for j in range(120):
                    step_index=j;outer_index=0
                    if j:
                        f=frame+j;ref[f+1]=controller.step(f,world.positions(),world.body_pose.numpy());traj.targets[f+1].copy_(ref[f+1].astype(np.float32));clock.copy_(np.array([0,f,0,0],np.int32))
                        for call in controls:call()
                    cs.append(world.joint_control.numpy());t=time.perf_counter();timing=sim.step();cost.append(dict(**timing,wall_seconds=time.perf_counter()-t))
                    assert outer_index==5
                    qs.append(world.positions());ps.append(world.body_pose.numpy());obs.append(controller.observe(qs[-1],ps[-1]))
                    if inner==10 and j==0 and coarse is None:
                        with np.load(src/'outer5/trajectory.npz') as old,np.load(src/'outer5/outer-observation.npz') as o:
                            check=dict(initial_q=np.array_equal(qs[0],old['q'][0]),initial_pose=np.array_equal(ps[0],old['poses'][0]),command=np.array_equal(cs[0],old['commands'][0]),first_q=np.array_equal(qs[1],old['q'][1]),first_pose=np.array_equal(ps[1],old['poses'][1]),each_outer_z=np.array_equal(np.array([s[2] for s in samples]),o['z'][:5]),each_outer_force=np.array_equal(np.array([s[3] for s in samples]),o['ground_force'][:5]))
                        (out/'disabled-control.json').write_text(json.dumps(check,indent=2));assert all(check.values()),check
                        print('CONTROL',check,flush=True)
                    if j%20==19:print('PROGRESS',mode,j+1,'coverage',obs[-1]['covered'],flush=True)
            finally:
                if direct:direct.export()
                if coarse:coarse.export()
                (branch/'first-linear.json').write_text(json.dumps(linear,indent=2))
                np.savez_compressed(branch/'trajectory.npz',q=np.array(qs),poses=np.array(ps),pose=np.array(ps),commands=np.array(cs),dt=sim.dt)
                np.savez_compressed(branch/'outer-observation.npz',labels=np.array([s[:2] for s in samples]),z=np.array([s[2] for s in samples]),ground_force=np.array([s[3] for s in samples]))
                controller.export(branch);(branch/'observations.json').write_text(json.dumps(obs,default=lambda x:x.tolist()));(branch/'timing.json').write_text(json.dumps(cost));(branch/'settings.json').write_text(json.dumps(dict(outer=5,inner=inner,solver=mode,branch_frame=frame,steps=len(cost),dt=sim.dt)))
            print('COMPLETE',mode,sum(c['advance_seconds'] for c in cost),flush=True)
        (out/'run.json').write_text(json.dumps(dict(source=str(src),branch_frame=frame,steps=120,dt=sim.dt,outer=5,source_snapshot_sha256=digest(src/'device-snapshot.npz')),indent=2))

if __name__=='__main__':main()
