"""First-fold DAT intervention at a single joint residual component."""
import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np

from endpoint_cause import Selected
from run import ROOT, HERE, ExperimentRecord, SharedSimplex, Extra, P, fr
from vertex_lab.common.fields import Field

ALL = (1 << 9) - 1
BASE_Z = 1 << 9
CHECKS = ROOT / 'build/checks'


def frame_input(joint):
    digest = hashlib.sha256()
    def add(array):
        digest.update(np.ascontiguousarray(array).tobytes())
    for buf in (joint.rigid.anchor, joint.rigid.trial, joint.integration.anchor,
                joint.integration.trial, joint.iteration.Caps):
        add(buf.numpy())
    rows = int(joint.Rows.item())
    # Atomic insertion may permute mixed rows without changing the LP.
    fields = [joint.Raw[0,:,:rows].numpy().T, joint.Soft[0,:rows].numpy(),
              joint.SoftId[0,:rows].numpy(), joint.Bound[0,:rows].numpy().reshape(-1,1)]
    packed = np.column_stack(fields)
    add(packed[np.lexsort(packed.T)])
    c = joint.candidates
    count = int(joint.integration.status[0,0].item())
    offset = int(c.I[0,Field.dat_candidates].item())
    pairs = c.I[0,offset:offset+5*count].numpy().reshape(-1,5)
    active = c.Active[0,:int(c.ActiveCount.item())].numpy()
    contacts = np.column_stack((pairs[active],c.Coefficients[0,:count].numpy()[active]))
    add(contacts[np.lexsort(contacts.T)])
    return digest.hexdigest()


def case(schedule, ref, control, lib, backend, out, record):
    model, _, _, sim, _, _, controller = fr.setup_joint_dat_workspace()
    solver = sim.solvers[0]
    j = solver.joint_acceptance
    scalar = Selected(j,model,lib)
    scalar.solver = SharedSimplex(j,backend)
    scalar.lib.append_selected_scalar.argtypes = [Extra,P,P]
    scalar.selection = fr.gpu.zeros(1,dtype='int32')
    phase_masks = [fr.gpu.zeros(1,dtype='int32') for _ in range(2)]
    accept = solver.accept
    def selected_accept(reset):
        scalar.selection.copy_(phase_masks[int(not reset)])
        accept(reset)
    solver.accept = selected_accept
    if not (out/'model.npz').exists():
        model.save(out/'model.npz')
        record.case('same-controller-0N',sim,out/'model.npz')
    run = sim.capture_run(controller=controller,record=420)
    def advance(n):
        run.launch(n)
        assert run.result()['error'] == 0
    def masks(values):
        for buf,value in zip(phase_masks,values):
            buf.fill_(value)
    masks(schedule[0][1:])
    advance(88)
    for frame,pred,outer in schedule[1:]:
        if frame == 89:
            masks((pred,outer))
    observation = {}
    def observed_solve():
        if observation:
            scalar.solve()
            return
        observation['sha'] = frame_input(j)
        joint = model.joints[0]
        def z(buf):
            pose = buf.numpy()[0].astype(float)
            def height(body,local):
                return pose[body,2]+pose[body,3:].reshape(3,3)[:,2]@local
            return 1000*(height(joint.child,joint.child_position)-height(joint.parent,joint.parent_position))
        z0,zt = z(j.rigid.anchor),z(j.rigid.trial)
        scalar.solve()
        a = float(j.JointPrevious.numpy()[0,0])
        observation.update(z_anchor_mm=z0,z_trial_mm=zt,alpha=a,z_after_mm=z0+a*(zt-z0))
    j.solve = observed_solve
    run._frame()
    assert solver.integration.status.numpy()[0,2] == 0
    run.state[1:2].fill_(89)
    current = 89
    for frame,pred,outer in schedule[1:]:
        if frame <= 89:
            continue
        if frame-1>current:
            advance(frame-1-current)
        masks((pred,outer))
        current=frame-1
    advance(420-current)
    rec = run.records[0]
    q, pose = rec.positions.numpy(),rec.poses.numpy()
    stop = 421 if control else 89
    for key,value in [('q',q),('pose',pose)]:
        np.testing.assert_array_equal(value[:stop], ref[key][:stop])
    ids = [1,2,3,42,43,44,83,84,85]
    hand=pose[180:,7]
    relative=np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),
                             (q[180:,ids].mean(1)-hand[:,:3])[...,None])[...,0]
    return dict(prediction89=observation,schedule=schedule,status=run.result(),
                drift_mm=float(1000*np.linalg.norm(relative-relative[0],axis=1).max()),
                top120_mm=float(1000*q[120,ids,2].max()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--single-frame', action='store_true')
    args=parser.parse_args()
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    lib=CHECKS/'base-z-dat-lib/libmaximal_scalar_dat.so'
    backend=CHECKS/'franka-adaptive951/adaptive.so'
    scenarios={
        'anchor':[(1,0,0)], 'endpoint':[(1,ALL,ALL)],
        'only_z':[(1,BASE_Z,BASE_Z)], 'all_except_z':[(1,ALL^BASE_Z,ALL^BASE_Z)],
        'z_prediction':[(1,BASE_Z,0)], 'z_outer':[(1,0,BASE_Z)],
        'all_prediction':[(1,ALL,0)], 'all_outer':[(1,0,ALL)],
        'only_z_frame89':[(1,0,0),(89,BASE_Z,BASE_Z),(90,0,0)],
        'only_z_frame114':[(1,0,0),(114,BASE_Z,BASE_Z),(115,0,0)],
        'z_from90':[(1,0,0),(90,BASE_Z,BASE_Z)],
    }
    if args.single_frame:
        scenarios = {'anchor':[(1,0,0)]}
        for frame in (89,114):
            for key,pred,outer in [('prediction',BASE_Z,0),('outer',0,BASE_Z),
                                   ('both',BASE_Z,BASE_Z),('all_components',ALL,ALL)]:
                scenarios[f'{key}_{frame}']=[(1,0,0),(frame,pred,outer),(frame+1,0,0)]
    ref_dir=CHECKS/'scalar-dat-endpoint'
    with ExperimentRecord(out,[__file__,HERE/'endpoint_cause.py',HERE/'acceptance.cu',lib,backend,
                               fr.SOURCE/'model.npz',fr.SOURCE/'motion.npz']) as record:
        results={}
        for name,schedule in scenarios.items():
            path = ref_dir/('endpoint-a' if name=='endpoint' else 'anchor-control')/'trajectory.npz'
            with np.load(path) as z:
                ref={k:z[k][:421] for k in ('q','pose')}
            results[name]=case(schedule,ref,name in ('anchor','endpoint'),lib,backend,out,record)
            assert results[name]['prediction89']['sha']==results['anchor']['prediction89']['sha']
            (out/'cases.json').write_text(json.dumps(results,indent=2))
            print(name,results[name]['drift_mm'],flush=True)
            gc.collect()


if __name__=='__main__':
    main()
