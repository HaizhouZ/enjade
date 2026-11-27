"""Check native DAT publication and its raw constraints on an identical prefix."""
import json
import numpy as np
from grasp_pad_trace import GraspPadTrace
from shared_scenes import Field


def inspect_calls(solver, model, run, hooks, spatial, replace, frame, reference, out):
    joint = solver.joint_acceptance
    g = solver.integration
    data = solver.dat.candidates
    native = solver.accept
    call = 0
    trace = GraspPadTrace(solver, model)

    def inspect(reset):
        nonlocal call
        scalar = call == replace
        path, rows, solve, publish = hooks['scalar' if scalar else 'spatial']
        capture = replace == -1 or scalar
        snap = {}
        if capture:
            snap.update(anchor=g.anchor[0].numpy(), trial=g.trial[0].numpy(),
                        body_anchor=joint.rigid.anchor[0].numpy(), body_trial=joint.rigid.trial[0].numpy())

        def collect():
            if capture:
                snap['displacement_in'] = g.displacement[0].numpy()
            solve()
            if not capture:
                return
            layout = data.I[0]
            count = int(layout[Field.candidate_count].item())
            offset = int(layout[Field.dat_candidates].item())
            snap.update(pairs=layout[offset:offset+5*count].numpy().reshape(-1,5),
                        geometry=data.Geometry[0,:count].numpy(), coeff=data.Coefficients[0,:count].numpy(),
                        plane=joint.iteration.Caps[0,:joint.soft_count].numpy(), plane_table=solver.plane_table.numpy(),
                        gamma=g.scalars[0,int(layout[Field.dat_gamma].item())].item())
            if scalar:
                snap['scalar_factors'] = g.factors[0,:joint.soft_count].numpy()
            else:
                packed,_,vals,bounds,boxes,joints = spatial.packed_rows
                m = int(packed.item())
                snap.update(columns=spatial.host_columns(m),values=vals[:14*m].numpy().reshape(14,m),
                            bounds=bounds[:m].numpy(),unit=spatial.unit.numpy(),caps=spatial.caps.numpy(),
                            endpoint_ids=spatial.endpoint_ids[:int(spatial.selected_count.item())].numpy(),
                            box_count=boxes,joint_count=joints)
        joint.call_path,joint._call_rows,joint.solve,joint.call_publish=path,rows,collect,publish
        trace.observe(native, reset, frame+1, call)
        if capture:
            snap.update(accepted=g.anchor[0].numpy(), body_accepted=joint.rigid.anchor[0].numpy())
            np.savez_compressed(out/f'call{call}.npz',**snap)
        call+=1
    solver.accept=inspect
    try:
        run._frame()
        assert not run.result()['error'] and call==6
    finally:
        solver.accept=native
        joint.call_path,joint._call_rows,joint.solve,joint.call_publish=hooks['spatial']
    if replace==-1:
        with np.load(reference) as ref:
            np.testing.assert_array_equal(run.records[0].positions[frame+1].numpy(),ref['q'][frame+1])
            np.testing.assert_array_equal(run.records[0].poses[frame+1].numpy(),ref['pose'][frame+1])

    trace.save(out)
    run.state[1:2].fill_(frame+1)
    run.launch(419-frame)
    status = run.result()
    assert status['completed'] == 420 and not status['error']
    positions = run.records[0].positions[:421].numpy()
    poses = run.records[0].poses[:421].numpy()
    if replace == -1:
        with np.load(reference) as ref:
            np.testing.assert_array_equal(positions, ref['q'][:421])
            np.testing.assert_array_equal(poses, ref['pose'][:421])
    patch = positions[:, [1,2,3,42,43,44,83,84,85]]
    hand = poses[180:420,7]
    local = np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),
                            (patch[180:420].mean(1)-hand[:,:3])[...,None])[...,0]
    (out/'transport.json').write_text(json.dumps(dict(
        drift_mm=float(1000*np.linalg.norm(local-local[0],axis=1).max()),
        patch300_mm=float(1000*patch[300,:,2].mean()))))
