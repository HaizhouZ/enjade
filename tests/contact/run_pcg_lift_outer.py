"""PCG-only outer budgets forked from an identical grasped lift state."""
import argparse, copy, hashlib, json, time
from pathlib import Path
import numpy as np
import run_franka_gpu as base
from evidence import ExperimentRecord
from franka_center_hold import CenterHoldController
from observation import DeviceSeries
from vertex_lab.common import runtime as gpu

def checksum(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

class Snapshot:
    """In-process snapshot of reachable device storage; bound calls retain ownership."""
    def __init__(self,roots):
        self.items=[];seen=set();buffers=set()
        def walk(x,path):
            if id(x) in seen:return
            seen.add(id(x))
            if isinstance(x,gpu.Tensor):
                if not x.numel():return
                key=(x.data_ptr(),tuple(x.shape),str(x.dtype),tuple(x.strides))
                if key in buffers:return
                buffers.add(key);a=x.numpy().copy();self.items.append((path,x,a,checksum(a)));return
            if isinstance(x,dict):
                for k,v in x.items():walk(v,path+'.'+str(k))
            elif isinstance(x,(list,tuple)):
                for k,v in enumerate(x):walk(v,path+'.'+str(k))
            elif type(x).__module__.startswith('vertex_lab.') and hasattr(x,'__dict__'):
                for k,v in vars(x).items():walk(v,path+'.'+k)
        walk(roots,'root')
    def restore(self):
        for _,tensor,a,_ in self.items:tensor.copy_(a)
        bad=[name for name,tensor,a,h in self.items if checksum(tensor.numpy())!=h]
        if bad:raise RuntimeError('Snapshot mismatch: '+str(bad[:10]))
    def export(self,out):
        np.savez_compressed(out/'device-snapshot.npz',**{str(i):a for i,(_,_,a,_) in enumerate(self.items)})
        (out/'snapshot-manifest.json').write_text(json.dumps([dict(index=i,path=p,shape=list(a.shape),dtype=str(a.dtype),sha256=h) for i,(p,_,a,h) in enumerate(self.items)],indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--steps',type=int,default=120);a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    with ExperimentRecord(out,inputs=[__file__,Path(__file__).with_name('franka_center_hold.py')]) as record:
        model,meta,ref,sim,clock,controls,traj=base.setup(1600)
        world=sim.worlds[0];solver=sim.solvers[0];n=model.soft_vertex_count
        controller=CenterHoldController(model,meta,ref,sim.dt)
        model.save(out/'model.npz');record.case('native_grasp_prefix',sim,out/'model.npz')
        record.data.update(intervention='Only outer budget after shared native grasp: 5,10,20',inner=10,normal_form='fb',force_decay=False);record.write()
        prefix=[];prefix_pose=[]
        def command(f,c):
            ref[f+1]=c.step(f,world.positions(),world.body_pose.numpy());traj.targets[f+1].copy_(ref[f+1].astype(np.float32));clock.copy_(np.array([0,f,0,0],np.int32))
            for call in controls:call()
        for frame in range(1000):
            prefix.append(world.positions());prefix_pose.append(world.body_pose.numpy())
            command(frame,controller)
            if controller.state=='lift':break
            sim.step()
            if controller.state=='failed':raise RuntimeError('Native grasp did not reach lift')
        else:raise RuntimeError('No lift state')
        print('BRANCH_STATE',frame,controller.observe(world.positions(),world.body_pose.numpy()),flush=True)
        controller.export(out)
        np.savez_compressed(out/'prefix.npz',q=np.array(prefix),poses=np.array(prefix_pose),dt=sim.dt)
        snap=Snapshot(dict(sim=sim,clock=clock,trajectory=traj));saved_time=sim.time
        saved_controller=copy.deepcopy(controller.__dict__,{id(model):model})
        snap.export(out)
        print('SNAPSHOT',len(snap.items),sum(x[2].nbytes for x in snap.items),flush=True)
        def core():
            h=solver.contact.history;count=int(h.control.numpy()[0,1]);slots=h.previous.numpy()[0,:count];assert np.all(slots>=0)
            keys=h.keys.numpy()[0][:,slots].T;order=np.lexsort((keys[:,1],keys[:,0]));slots=slots[order]
            return dict(q=world.positions(),v=world.velocities(),pose=world.body_pose.numpy(),body_v=world.body_velocity.numpy(),mesh_keys=keys[order],mesh_ids=h.ids.numpy()[0][:,slots].T,mesh_weights=h.weights.numpy()[0][:,slots].T,mesh_state=h.state.numpy()[0,slots],mesh_data=h.data.numpy()[0][:,slots].T,plane_state=solver.plane.data.state.numpy(),rf=solver.pcg.history.numpy(),commands=world.joint_control.numpy())
        sim.step();native=core();snap.restore();sim.time=saved_time;sim.failed=False
        sim.step();restored=core()
        check={k:checksum(native[k])==checksum(restored[k]) for k in native}
        if not all(check.values()):
            np.savez_compressed(out/'restore-difference.npz',**{'native_'+k:v for k,v in native.items()},**{'restored_'+k:v for k,v in restored.items()},history_control=solver.contact.history.control.numpy(),history_rows=solver.contact.history.rows.numpy())
        (out/'disabled-control.json').write_text(json.dumps(check,indent=2));assert all(check.values()),check
        print('RESTORE_CONTROL',check,flush=True)
        active=False;outer_samples=[];finish=solver.finish_outer;step_index=0;outer_index=0
        def observed_finish():
            nonlocal outer_index
            finish()
            if active:
                outer_index+=1
                z=solver.integration.anchor.numpy()[0,:n,2]
                force=solver.plane.data.state.numpy()[0,:n,:,0]
                outer_samples.append((step_index,outer_index,z.copy(),force.copy()))
        solver.finish_outer=observed_finish
        for budget in [5,10,20]:
            snap.restore();sim.time=saved_time;sim.failed=False;sim.sweeps=budget
            controller.__dict__.clear();controller.__dict__.update(copy.deepcopy(saved_controller,{id(model):model}))
            branch=out/f'outer{budget}';branch.mkdir();outer_samples=[];qs=[world.positions()];ps=[world.body_pose.numpy()];cs=[];obs=[];cost=[];active=True
            for j in range(a.steps):
                step_index=j;outer_index=0
                if j:command(frame+j,controller)
                cs.append(world.joint_control.numpy())
                t=time.perf_counter();timing=sim.step();cost.append(dict(**timing,wall_seconds=time.perf_counter()-t))
                qs.append(world.positions());ps.append(world.body_pose.numpy());obs.append(controller.observe(qs[-1],ps[-1]))
                assert outer_index==budget
            active=False
            np.savez_compressed(branch/'trajectory.npz',q=np.array(qs),poses=np.array(ps),pose=np.array(ps),commands=np.array(cs),dt=sim.dt)
            np.savez_compressed(branch/'outer-observation.npz',labels=np.array([s[:2] for s in outer_samples]),z=np.array([s[2] for s in outer_samples]),ground_force=np.array([s[3] for s in outer_samples]))
            controller.export(branch)
            # Observations contain numpy vectors; save without lossy scalar summaries.
            (branch/'observations.json').write_text(json.dumps(obs,default=lambda x:x.tolist()))
            (branch/'timing.json').write_text(json.dumps(cost));(branch/'settings.json').write_text(json.dumps(dict(outer=budget,inner=10,branch_frame=frame,steps=a.steps,dt=sim.dt,normal_form='fb',force_decay=False,solver='native RF-PCG',direct_used=False)))
            print('BRANCH_COMPLETE',budget,'seconds',sum(c['advance_seconds'] for c in cost),'final_coverage',obs[-1]['covered'],flush=True)
        (out/'run.json').write_text(json.dumps({**meta,'experiment':'PCG outer budget after shared grasp','branch_frame':frame,'branch_steps':a.steps,'outer_budgets':[5,10,20],'inner':10,'dt':sim.dt},indent=2))
        record.data.update(branch_frame=frame,restored_control=check,snapshot_tensors=len(snap.items),physical_acceptance=False)

if __name__=='__main__':main()
