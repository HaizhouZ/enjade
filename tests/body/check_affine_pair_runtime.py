"""Current AOT: affine curved contacts across worlds, capture, and reset."""
# ruff: noqa: E402
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests/body'),str(ROOT/'tests/contact')]
from check_rigid import box
from evidence import ExperimentRecord
from enjade.model.primitive import Primitive
from enjade.model.scene import Model
from enjade.solver.runtime import Simulation,SolverSettings, SimulationCfg


def scene(kind):
    top=box(center=(0,0,.0201))
    top.primitives=[Primitive.sphere(.02) if 'capsule' not in kind else Primitive.capsule(.02,.015,rotation=[[0,0,1],[0,1,0],[-1,0,0]])]
    if kind=='soft':
        model=Model.mesh([[-.1,-.1,0],[.1,-.1,0],[0,.1,0]],[[0,1,2]],bodies=[top],
                         collision_thickness=.00005)  # Explicit 0.1mm shell.
        model.data.particle_flags[:]=0
    else:
        bottom=box('static',center=(0,0,-.02))
        if kind in ('sphere','capsule'):
            bottom.primitives=[Primitive(**top.primitives[0].to_dict())]
        model=Model.mesh([],bodies=[top,bottom])
    model.contact.capacity=256
    return model


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    with ExperimentRecord(out,inputs=[__file__]) as evidence:
        for kind in ('sphere','capsule','sphere-mesh','capsule-mesh','soft'):
            model=scene(kind);other=model.clone()
            other.bodies[0].mass*=2;other.bodies[0].inertia*=2
            sim=Simulation(model, num_envs=2,cfg=SimulationCfg(dt=.01, sweeps=5, solver=SolverSettings(inner=10,linesearch=True,affine_bodies=True)), cache_capacity=4096,
                )
            sim.replace_world(1, other, None, None)
            path=out/f'{kind}.npz';model.save(path);other.save(out/f'{kind}-world1.npz')
            evidence.case(kind,sim,path)
            run=sim.capture_run(record=12);run.launch(12);status=run.result()
            if status['error']:
                for w,world in enumerate(sim.worlds):
                    np.savez_compressed(out/f'{kind}-failed-world{w}.npz',anchor=world.body_anchor.numpy(),trial=world.body_trial.numpy(),positions=world.positions(),poses=run.records[w].poses.numpy())
            assert status['completed']==12 and status['error']==0,(kind,status)
            positions=[r.positions.numpy().copy() for r in run.records]
            poses=[r.poses.numpy().copy() for r in run.records]
            forces=[];minimum=[]
            for w,world in enumerate(sim.worlds):
                force=float(np.abs(world.contact_snapshot()['lam']).sum());assert force>0,(kind,w)
                forces.append(force)
                gaps=[]
                for frame in poses[w]:
                    q=frame[0];A=q[3:].reshape(3,3).T.astype(float);n=np.array([0,0,1.])
                    bottom=q[:3]+A@model.bodies[0].primitives[0].support(-A.T@n)
                    top=0.
                    if kind in ('sphere','capsule'):
                        q2=frame[1];B=q2[3:].reshape(3,3).T.astype(float)
                        top=(q2[:3]+B@model.bodies[1].primitives[0].support(B.T@n))[2]
                    gaps.append(float(bottom[2]-top))
                assert min(gaps)>=-1e-6,(kind,w,min(gaps))
                minimum.append(min(gaps))
                np.savez_compressed(out/f'{kind}-world{w}-trajectory.npz',positions=positions[w],poses=poses[w],vertical_support_gap=gaps)
            assert forces[1]>forces[0],(kind,forces)
            sim.reset();replay=sim.capture_run(record=12);replay.launch(12)
            assert replay.result()['error']==0
            for w,r in enumerate(replay.records):
                np.testing.assert_array_equal(r.positions.numpy(),positions[w])
                np.testing.assert_array_equal(r.poses.numpy(),poses[w])
            row=dict(kind=kind,worlds=2,frames=12,contact_force_l1_N=forces,minimum_vertical_support_gap_m=minimum,reset_exact=True)
            rows.append(row);print('PASS',row,flush=True)
        (out/'summary.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':main(Path(sys.argv[1]))
