"""Compare prediction acceptance schedules on the original Franka controller."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from run import ROOT,HERE,fr,Scalar,SharedSimplex,ExperimentRecord
from vertex_lab.model.data import TransitionPhase


def install(solver,mode):
    original=solver.accept
    if mode=='native':
        return
    joint=solver.joint_acceptance
    assert joint.has_coverage and not solver.point_calls and not solver.dat.refinement_rounds
    def accept(reset):
        if not reset:
            original(False)
            return
        for stage in solver.states[TransitionPhase.ANCHOR_BIND]:
            stage()
        # First contact refresh consumes the retained queue. Cover the complete
        # anchor/trial chord for both schedules, even when the LP is deferred.
        joint.call_path()
        joint.coverage_kernel()
        for stage in (*solver.dat.initializers,*solver.dat.search[True]):
            stage()
        if mode=='publish':
            solver.integration.anchor.copy_(solver.integration.trial)
            joint.rigid.anchor.copy_(joint.rigid.trial)
            for stage in solver.body_transition.anchor_calls:
                stage()
        for stage in solver.states[TransitionPhase.ANCHOR_BIND]:
            stage()
    solver.accept=accept


def inspect(out,model,sim,controller,mode,frame):
    s=sim.solvers[0]
    run=sim.capture_run(controller=controller,record=0)
    if frame>1:
        run.launch(frame-1)
        assert run.result()['error']==0
    install(s,mode)
    ns=model.soft_vertex_count
    thick=np.asarray(model.data.collision_thickness[:ns])
    history=[]
    def snapshot(label):
        joint=s.joint_acceptance
        qa=joint.rigid.anchor.numpy()[0].astype(float)
        qt=joint.rigid.trial.numpy()[0].astype(float)
        a=s.integration.anchor.numpy()[0,:ns]
        t=s.integration.trial.numpy()[0,:ns]
        x=s.integration.positions.numpy()[0,:ns]
        def joint1(q):
            j=model.joints[0]
            def point(b,r):
                return q[b,:3]+q[b,3:].reshape(3,3).T@r
            return float(1000*np.linalg.norm(point(j.child,j.child_position)-point(j.parent,j.parent_position)))
        history.append(dict(stage=label,qa_sha=hashlib.sha256(qa.tobytes()).hexdigest(),
            trial_sha=hashlib.sha256(qt.tobytes()+t.tobytes()).hexdigest(),
            soft_pos_is_trial=bool(np.array_equal(x,t)),anchor_joint1_mm=joint1(qa),trial_joint1_mm=joint1(qt),
            cloth_gap_mm=float(1000*np.min(a[:,2]-thick)),trial_cloth_gap_mm=float(1000*np.min(t[:,2]-thick)),
            cloth_violations=int(np.sum(a[:,2]<thick-8e-7)),status=s.integration.status.numpy()[0].tolist()))
    accept=s.accept
    def observed(reset):
        if reset:snapshot('before_prediction_accept')
        accept(reset)
        snapshot('prediction' if reset else 'outer_accept')
    s.accept=observed
    solve=s.pcg.solve
    def pcg():
        snapshot('before_pcg')
        solve()
    s.pcg.solve=pcg
    run._frame()
    (out/'states.json').write_text(json.dumps(history,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--mode',choices=['native','defer','publish'],required=True)
    p.add_argument('--inspect',type=int)
    args=p.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    lib=ROOT/'build/checks/maximal-scalar-endpoint-native/libmaximal_scalar_dat.so'
    backend=ROOT/'build/checks/franka-adaptive951/adaptive.so'
    with ExperimentRecord(out,[__file__,HERE/'run.py',lib,backend,fr.SOURCE/'model.npz',fr.SOURCE/'motion.npz']) as record:
        model,meta,reference,sim,_,_,controller=fr.setup_joint_dat_workspace()
        solver=sim.solvers[0]
        joint=solver.joint_acceptance
        exp=Scalar(joint,model,lib, historical_endpoint=True)
        exp.solver=SharedSimplex(joint,backend)
        model.save(out/'model.npz')
        record.case('initial-'+args.mode,sim,out/'model.npz')
        if args.inspect:
            inspect(out,model,sim,controller,args.mode,args.inspect)
        else:
            install(solver,args.mode)
            meta.update(initial_accept=args.mode,endpoint_bound=True,dat_solver='maximal_scalar_uniform_adaptive')
            try:
                fr.run_replanned(out,model,meta,reference,sim,controller,0.,True)
            finally:
                (out/'simplex.json').write_text(json.dumps(exp.solver.stats.numpy().tolist()))


if __name__=='__main__':
    main()
