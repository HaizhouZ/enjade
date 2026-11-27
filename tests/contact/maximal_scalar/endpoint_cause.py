"""Matched first-fold intervention: choose which joints admit their trial residual."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from run import ROOT, HERE, fr, Scalar, SharedSimplex, Extra, P, ExperimentRecord


class Selected(Scalar):
    def solve(self):
        if self.lib.append_selected_scalar(self.data,self.selection.data_ptr(),int(fr.gpu.current_stream().cuda_stream)):
            raise RuntimeError('Cannot assemble selected endpoint rows')
        self.solver.solve()


def case(lib, backend, starts, reference, control):
    model,meta,_,sim,_,_,controller=fr.setup_joint_dat_workspace()
    j=sim.solvers[0].joint_acceptance
    exp=Selected(j,model,lib)
    exp.solver=SharedSimplex(j,backend)
    exp.selection=fr.gpu.zeros((1,),dtype='int32')
    exp.lib.append_selected_scalar.argtypes=[Extra,P,P]
    run=sim.capture_run(controller=controller,record=420)
    current=0
    for frame,selection in [*starts,(421,None)]:
        count=frame-1-current
        if count:
            run.launch(count)
            assert run.result()['error']==0
        if selection is not None:
            exp.selection.fill_(selection)
        current=frame-1
    rec=run.records[0]
    pose=rec.poses.numpy()
    q=rec.positions.numpy()
    load=rec.body_loads.numpy()[:,8:10]
    end=421 if control else 89
    np.testing.assert_array_equal(q[:end],reference['q'][:end])
    np.testing.assert_array_equal(pose[:end],reference['pose'][:end])
    rest=model.rest[:model.soft_vertex_count]
    ids=np.flatnonzero((abs(rest[:,0]-.22)<.016)&(abs(rest[:,1]+.17525)<.02))
    patch=q[:,ids]
    ctr=patch.mean(1)
    hand=pose[:,7]
    relative=np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),(ctr-hand[:,:3])[...,None])[...,0]
    drift=1000*np.linalg.norm(relative[180:]-relative[180],axis=1).max()
    joint=model.joints[7]
    axis=pose[180,7,3:].reshape(3,3).T @ Rotation.from_quat(np.roll(joint.parent_quaternion,-1)).as_matrix()[:,2]
    axis/=np.linalg.norm(axis)
    owner=np.asarray(model.data.vertex_body)
    left,right=(q[180,owner==finger] for finger in (8,9))
    if axis@(right.mean(0)-left.mean(0))<0:axis=-axis
    force=rec.body_forces[180].numpy()[8:10]
    return dict(gap180_mm=float(1000*((right@axis).min()-(left@axis).max())),
                vertical_force180_n=force[:,2].tolist(),closing_axis_force180_n=(force@axis).tolist(),
                drift_mm=float(drift),both_load_frames=int((load[180:]>.1).all(1).sum()),
                lift_mm=float(1000*(ctr[180:,2].max()-ctr[180,2])),
                load_n={str(i):load[i].tolist() for i in (120,160,180,190,210)},
                patch_top_mm={str(i):float(1000*patch[i,:,2].max()) for i in (88,120,160,180,190,210)})


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--controls-only',action='store_true')
    args=cli.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    lib=ROOT/'build/checks/endpoint-cause-lib/libmaximal_scalar_dat.so'
    backend=ROOT/'build/checks/franka-adaptive951/adaptive.so'
    base=ROOT/'build/checks/scalar-dat-endpoint'
    reference={}
    for tag in ('anchor-control','endpoint-a'):
        with np.load(base/tag/'trajectory.npz') as z:
            reference[tag]={k:z[k][:421] for k in ('q','pose')}
    cases={'anchor':[(89,0)],'all':[(89,511)],'base':[(89,1)],'fingers':[(89,384)],
           'arm_except_base':[(89,126)],'base_and_fingers':[(89,385)],
           'all_except_base':[(89,510)],'all_except_fingers':[(89,127)],
           'all_only_frame89':[(89,511),(90,0)],'all_from_frame90':[(90,511)]}
    if args.controls_only:cases={k:cases[k] for k in ("anchor","all")}
    report={}
    with ExperimentRecord(out,[__file__,lib,backend,HERE/'acceptance.cu',fr.SOURCE/'motion.npz',fr.SOURCE/'model.npz']) as rec:
        for name,starts in cases.items():
            report[name]=case(lib,backend,starts,reference['endpoint-a' if name=='all' else 'anchor-control'],
                              name in ('anchor','all'))
            (out/'cases.json').write_text(json.dumps(report,indent=2))
            print(name,report[name]['drift_mm'],flush=True)
            gc.collect()


if __name__=='__main__':
    main()
