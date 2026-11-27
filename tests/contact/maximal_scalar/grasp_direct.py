"""Direct full-system directions for the shared Franka frame-89 state."""
import json

import numpy as np
from scipy.sparse.linalg import splu
from run_bulk_inverse import matrix
from vertex_lab.model.data import TransitionPhase


def compare(run, sim, model, hooks, mode, out):
    s = sim.solvers[0]
    pcg, d, g, j = s.pcg, s.assembly.data, s.integration, s.joint_acceptance
    original_solve, original_accept = pcg.solve, s.accept
    states = []
    initial = g.positions[0].numpy()
    first_direct = 1 if mode == "unclipped-frame" else 2
    saved_sweeps = sim.sweeps
    observations, linear = [], []
    ns = j.soft_count
    origin = weights = None
    vertices = [1976,166,167,208]

    def solve():
        if len(observations) < first_direct or mode == 'native':
            original_solve()
            return
        A, _, free = matrix(d)
        A = A[free][:,free].tocsc()
        b = d.rhs.numpy()[free].astype(float)
        if np.any(d.diagnostic.numpy()):
            raise ValueError('Assembly reported a diagnostic')
        if len(observations) == 2:
            original_solve()
            from scipy.sparse import save_npz
            save_npz(out/'A.npz',A)
            np.savez_compressed(out/'frozen.npz',rhs=b,free=free,basis=d.body_basis.numpy()[0],
                trial=g.trial[0].numpy(),anchor=g.anchor[0].numpy(),rigid_local=j.rigid.points.numpy()[:,:,0],
                body_trial=j.rigid.trial[0].numpy(),native=d.solution.numpy().reshape(-1)[free])
            step = d.solution.numpy().reshape(-1)[free]
            r = d.residual.numpy().reshape(-1)[free]
            decode = np.linalg.norm(b-A@step-r)/np.linalg.norm(b)
            if decode > 1e-3:
                raise ValueError(f'Operator decode error {decode}')
        else:
            decode = None
        x = splu(A,permc_spec='MMD_AT_PLUS_A').solve(b)
        rel = np.linalg.norm(b-A@x)/max(np.linalg.norm(b),1e-30)
        if not np.isfinite(x).all() or rel>1e-7:
            raise ValueError(f'Bad sparse direct residual {rel}')
        p = np.zeros(d.rhs.shape,np.float32)
        p[free] = x
        residual = np.zeros_like(p)
        residual[free] = b-A@p[free].astype(float)
        d.solution.copy_(p.reshape(d.solution.shape))
        d.residual.copy_(residual.reshape(d.residual.shape))
        pcg.soft_result[:ns].copy_(p[:3*ns].reshape(ns,3))
        body = np.einsum('bij,bj->bi',d.body_basis.numpy()[0],p[3*ns:].reshape(d.bodies,d.body_dofs))
        d.body_direction.copy_(body[None].astype(np.float32))
        linear.append(dict(outer=len(observations),dofs=len(b),rhs_norm=np.linalg.norm(b),relative_residual=rel,decode_error=decode))

    def accept(reset):
        nonlocal origin, weights
        c = len(observations)
        anchor = g.anchor[0].numpy()
        trial = g.trial[0].numpy()
        if c == 2:
            h = s.contact.history
            slots = h.rows[0,:int(g.status[0,1].item())].numpy()
            hits = [i for i in slots if i>=0 and np.array_equal(h.keys[0,:,int(i)].numpy(),[1976,7975])]
            assert len(hits)==1
            slot = int(hits[0])
            assert np.array_equal(h.ids[0,:,slot].numpy(),vertices)
            w = h.weights[0,:,slot].numpy().astype(float)
            weights = w[1:]/sum(w[1:])
            origin = anchor.copy()
            np.savez_compressed(out/'start.npz',anchor=anchor,frame_start=initial,weights=weights)
            j.call_path,j._call_rows,j.solve,j.call_publish = hooks['spatial' if mode=='spatial' else 'scalar']
        if mode == 'unclipped-frame' or (c >= 2 and mode == 'unclipped'):
            g.anchor.copy_(g.trial)
            j.rigid.anchor.copy_(j.rigid.trial)
            for stage in s.body_transition.anchor_calls: stage()
            for stage in s.states[TransitionPhase.ANCHOR_BIND]: stage()
        else:
            original_accept(reset)
        end = g.anchor[0].numpy()
        def relative(position,start):
            dx = (position[vertices].astype(float)-start[vertices])*1000
            return (weights@dx[1:]-dx[0]).tolist()
        row = dict(outer=c)
        if c>=2:
            row.update(trial_relative_mm=relative(trial,origin),accepted_relative_mm=relative(end,origin),
                       frame_relative_mm=relative(end,initial),min_floor_gap_mm=float(np.min(end[:ns,2]-model.data.collision_thickness[:ns])*1000),
                       max_step_mm=float(np.linalg.norm((end-anchor)[:ns],axis=1).max()*1000),
                       trial_anchor_max_mm=float(np.linalg.norm((end-trial)[:ns],axis=1).max()*1000))
        states.append(end)
        observations.append(row)


    pcg.solve,s.accept = solve,accept
    try:
        if mode!='native': sim.sweeps = 192
        run._frame()
        (out/'direct.json').write_text(json.dumps(dict(mode=mode,progress=observations,linear=linear),indent=2))
        np.savez_compressed(out/'positions.npz',q=states)
        sim.sweeps = saved_sweeps
        if run.result()['error'] or np.any(g.status[0,2:3].numpy()):
            raise ValueError(run.result())
    finally:
        sim.sweeps = saved_sweeps
        pcg.solve,s.accept = original_solve,original_accept
