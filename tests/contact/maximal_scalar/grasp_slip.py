"""Compare the physical tangential motion of the same grasp under two DAT objectives."""
from copy import copy
import ctypes as C
import csv
import hashlib
import json

import numpy as np

from franka_shared_simplex import recapture_remaining_frames
from recovery_timing import Saved, device_buffers
from shared_scenes import P, gpu, kernel


def loaded_rows(history, owner, *, oriented=False, wrench=False):
    count = int(history.control[0, 1].item())
    slots = history.rows[0, :count].numpy()
    slots = slots[slots >= 0]
    upper = int(slots.max(initial=-1)) + 1
    ids = history.ids[0, :, :upper].numpy()[:, slots].T
    weights = history.weights[0, :, :upper].numpy()[:, slots].T.astype(float)
    owners = owner[ids.clip(min=0)]
    valid = (ids >= 0) & (weights != 0)
    cloth = valid & (owners < 0)
    pad = valid & np.isin(owners, [8, 9])
    select = cloth.any(1) & pad.any(1)
    slots = slots[select]
    state = history.state[0, :upper].numpy()[slots].astype(float)
    force = (state[:, :3]*state[:, 4:7]).sum(1)
    load = force > 1e-6
    body = np.where(pad[select], owners[select], -1).max(1)
    weights = (weights*cloth)[select][load]
    cloth_share = weights.sum(1)
    weights /= cloth_share[:, None]
    keys = history.keys[0, :, :upper].numpy()[:, slots[load]].T
    normal = state[load, 4:7]
    if oriented:
        normal = normal * cloth_share[:, None]
    result = keys, body[load], ids[select][load].clip(min=0), weights, normal, force[load]
    if wrench:
        return result, state[load, :3] * cloth_share[:, None]
    return result


def hybrid_routes(solver, model, library, scalar_type, *, metadata=None):
    # Setup bound the spatial search under body_box_support. Bind native point
    # coverage separately before either spatial LP replaces the joint callbacks.
    point = copy(solver)
    point.joint_acceptance = copy(solver.joint_acceptance)
    point.dat = copy(solver.dat)
    assert point.point_calls and point.point_publish
    header = solver.dat.search[True][-1]
    point.dat.search = {k: (*v, header) for k, v in point.dat.search_builder.bind(point.dat).items()}
    scalar = scalar_type(point.joint_acceptance, model, library, metadata=metadata)
    solver.point_calls = ()
    solver.dat.initializers = solver.dat.scalar_initializers
    # The final spatial accept changes the search envelope after a point pass.
    final = copy(solver)
    final.dat = copy(solver.dat)
    final.dat.search = {False: solver.dat.search[True]}
    return point, scalar, final


def probe(solver, lp, original, *, stats=None, slots=6, offset=0, rings=None):
    g, rigid = solver.integration, solver.joint_acceptance.rigid
    rings = {} if rings is None else rings
    counter = lp.device.stats if stats is None else stats
    def copies(tensors, after):
        launches = []
        for name, value in tensors.items():
            if name not in rings:
                rings[name] = gpu.empty((6, *value.shape), dtype=value.dtype)
            ring = rings[name][offset:]
            launches.append(kernel(lp.geometry_library, 'spatial_trace_words', [P,P,C.c_int,P,C.c_int,C.c_int],
                                   [value.data_ptr(), ring.data_ptr(), value.numel()*value.element_size()//4, counter.data_ptr(), slots, after]))
        return launches
    before = copies(dict(x0=g.anchor, xt=g.trial, p0=rigid.anchor, pt=rigid.trial), 0)
    end = copies(dict(x1=g.anchor, p1=rigid.anchor), 1)
    def accept(reset):
        for op in before: op()
        original(reset)
        for op in end: op()
    return accept, rings


def frame_metrics(frame, previous, now, rings, axis=None):
    keys, bodies, ids, weights, normals, loads = previous
    xyz = [rings[k].numpy()[:, 0].astype(float) for k in ('x0','xt','x1')]
    poses = [rings[k].numpy()[:, 0].astype(float) for k in ('p0','pt','p1')]
    next_keys = set(zip(now[1], *now[0].T))
    results = []
    for body in (8,9):
        take = np.flatnonzero(bodies==body)
        if not len(take): continue
        # Follow each old cloth material point in the moving material frame of the pad.
        # Its matched rigid material point is constant in this frame and cancels.
        B = poses[0][0, body, 3:].reshape(3,3)
        local = []
        for X, Q in zip(xyz,poses):
            cloth = np.einsum('krvc,rv->krc',X[:,ids[take]],weights[take])
            A = Q[:,body,3:].reshape(6,3,3)
            local.append((cloth-Q[:,None,body,:3]) @ np.linalg.inv(A) @ B * 1000)
        begin, trial, end = local
        # The same material metric and tangent plane apply to every intermediate choice.
        n = normals[take]; n = n/np.linalg.norm(n,axis=1)[:,None]
        def tangent(v): return v-np.sum(v*n,axis=-1,keepdims=True)*n
        tip = tangent(np.broadcast_to(B[2] if axis is None else axis,n.shape))
        length = np.linalg.norm(tip,axis=1)
        tip /= np.maximum(length[:,None],1e-12)
        actual = tangent(end[-1]-begin[0])
        predict = tangent(trial[0]-begin[0])
        pcg = tangent((trial[1:]-begin[1:]).sum(0))
        dat = tangent((end-trial).sum(0))
        other = actual-predict-pcg-dat
        keep = np.array([(body,*keys[i]) in next_keys for i in take])
        for label,mask in [('start_loaded',np.ones(len(take),bool)),('persistent',keep)]:
            if not mask.any(): continue
            force = loads[take]
            path = np.average(np.linalg.norm(actual[mask],axis=1),weights=force[mask])
            # Singular tip projections have no defined outward axis.
            outward = mask & (length>1e-6)
            if not outward.any(): continue
            def signed(v):return np.average(np.sum(v*tip,axis=1)[outward],weights=force[outward])
            results.append((frame,body,label,int(mask.sum()),force[mask].sum(),path,
                            *map(signed,(actual,predict,pcg,dat,other))))
    return results, xyz[1][0], poses[1][0]


def paired_transport(grasp, model, solver, first, second, source, out, *, switch_at_lift=False, hybrid=None):
    segment = grasp.segment
    j = solver.joint_acceptance
    owner = np.asarray(model.data.vertex_body)
    def compare(run, reference, fold, end):
        assert (fold,end)==(1,420)
        launch = run.launch
        checkpoint = None
        start = 230
        def capture(count):
            nonlocal checkpoint
            initial = run.result()['completed']
            if initial < start < initial + count:
                capture(start-initial)
                capture(initial+count-start)
                return
            launch(count)
            completed = run.result()['completed']
            if switch_at_lift and completed == 180:
                j.solve = second.solve
                recapture_remaining_frames(run)
            if checkpoint is None and completed == start:
                roots = [run,grasp.sim,vars(grasp.ctrl),vars(first),vars(first.device),vars(second),vars(second.device)]
                if hybrid:
                    point, scalar, final = hybrid
                    roots.extend([point, final, vars(scalar), vars(scalar.solver)])
                checkpoint = Saved(device_buffers(roots))
        run.launch = capture
        try:status = segment(run,reference,fold,end)
        finally:run.launch = launch
        if status['error'] or checkpoint is None: return status
        plan = grasp.ctrl.targets.numpy()
        record = run.records[0]
        commands = record.controls[start+1:421].numpy()
        soft = np.asarray(model.rest)[:model.soft_vertex_count]
        patch = np.flatnonzero((abs(soft[:,0]-.22)<.016)&(abs(soft[:,1]+.17525)<.020))
        diameter = np.linalg.norm(soft[patch,None]-soft[patch][None],axis=2).max()
        xyz = record.positions[start].numpy()
        zpatch = xyz[patch,2].mean()
        pad = xyz[np.isin(owner,[8,9]),2].min()
        load = record.body_loads[start].numpy()[[8,9]]
        acquisition = dict(frame=start, patch_height_mm=1000*float(zpatch), low_pad_mm=1000*float(pad),
                           patch_diameter_mm=1000*float(diameter), loads_N=load.tolist())
        if not (zpatch>diameter and abs(zpatch-pad)<diameter and np.all(load>1e-6)):
            (out/'acquisition.json').write_text(json.dumps(dict(classification='controller',**acquisition),indent=2))
            return status
        original = solver.accept
        raw_final = solver.final_accept
        assert raw_final is None or raw_final==original, 'Expected one spatial LP for all six calls'
        details = {}
        trial_hash = None
        initial_hash = None
        header = 'frame finger selection rows normal_N accepted_tangent_norm_mm accepted_tip_mm prediction_tip_mm PCG_tip_mm DAT_tip_mm continuity_tip_mm'.split()
        types = [(source,first),('alpha' if source=='mm' else 'mm',second)]
        if hybrid:
            types += [('jacobi-'+label, lp) for label, lp in types]
        for label,lp in [*types,*[(name+'-repeat',lp) for name,lp in reversed(types)]]:
            checkpoint.restore()
            grasp.ctrl.targets.copy_(plan)
            assert run.result()['completed']==start
            history = solver.contact.history
            previous = loaded_rows(history, owner)
            def digest(*values):
                h=hashlib.sha256()
                for value in values:h.update(np.ascontiguousarray(value).tobytes())
                return h.hexdigest()
            h=digest(solver.integration.positions.numpy(), j.rigid.anchor.numpy(), *previous)
            if initial_hash is None:initial_hash=h
            assert h==initial_hash
            j.solve = lp.solve
            mixed = label.startswith('jacobi-')
            if mixed:
                point, scalar, final = hybrid
                scalar_start = int(scalar.solver.stats.numpy()[3])
                dual_start = int(lp.device.stats.numpy()[3])
                assert scalar_start % 5 == 0
                solver.accept,rings = probe(solver,lp,point.accept,stats=scalar.solver.stats,slots=5)
                solver.final_accept,_ = probe(solver,lp,final.accept,slots=1,offset=5,rings=rings)
            else:
                solver.accept,rings = probe(solver,lp,original)
                if raw_final is not None:solver.final_accept=solver.accept
            recapture_remaining_frames(run)
            with (out/f'{label}-slip.csv').open('w') as f:
                w=csv.writer(f); w.writerow(header)
                for frame in range(start+1,421):
                    run.launch(1)
                    status=run.result()
                    if status['error']:break
                    assert status['completed']==frame
                    now=loaded_rows(history,owner)
                    rows,xt,pt=frame_metrics(frame,previous,now,rings)
                    if frame==start+1:
                        trial=digest(xt,pt)
                        if trial_hash is None:trial_hash=trial
                        assert trial_hash==trial
                    w.writerows(rows)
                    previous=now
            completed=status['completed']
            control=record.controls[start+1:completed+1].numpy()
            # Column 2 includes gravity compensation recomputed from measured poses.
            fixed_columns = [0,1,3,4]
            np.testing.assert_array_equal(control[:,:,fixed_columns],commands[:len(control),:,fixed_columns])
            # Finger preload is a deterministic function of the verified position targets.
            np.savez_compressed(out/f'{label}-transport.npz',q=record.positions[start:completed+1].numpy(),
                                pose=record.poses[start:completed+1].numpy(),loads=record.body_loads[start:completed+1].numpy()[:,[8,9]])
            details[label]=dict(status=status,position_velocity_and_gains_match=True)
            if mixed:
                calls = [int(scalar.solver.stats.numpy()[3])-scalar_start, int(lp.device.stats.numpy()[3])-dual_start]
                assert calls == [5*(completed-start), completed-start], calls
                details[label]['jacobi_and_final_dual_calls'] = calls
            solver.accept=original;solver.final_accept=raw_final
        (out/'pair.json').write_text(json.dumps(dict(acquisition=acquisition,prefix_objective='alpha' if switch_at_lift else source,acquired_with=source,anchor_hash=initial_hash,
                                   first_trial_hash=trial_hash,branches=details),indent=2))
        return status
    return compare

def from_start_transport(grasp, model, solver, lp, hybrid, out):
    """Run the original controller and observe the selected route without any restore."""
    if hybrid:
        point, scalar, final = hybrid
        solver.accept, rings = probe(solver, lp, point.accept, stats=scalar.solver.stats, slots=5)
        solver.final_accept, _ = probe(solver, lp, final.accept, slots=1, offset=5, rings=rings)
    else:
        solver.accept, rings = probe(solver, lp, solver.accept)
    segment = grasp.segment
    owner = np.asarray(model.data.vertex_body)
    history = solver.contact.history

    def observe(run, reference, fold, end):
        assert (fold, end, run.result()['completed']) == (1, 420, 0)
        launch = run.launch
        header = 'frame finger selection rows normal_N accepted_tangent_norm_mm accepted_tip_mm prediction_tip_mm PCG_tip_mm DAT_tip_mm continuity_tip_mm'
        with (out/'slip.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(header.split())

            def advance(count):
                for _ in range(count):
                    frame = run.result()['completed'] + 1
                    previous = loaded_rows(history, owner) if frame > 80 else None
                    launch(1)
                    if run.result()['error']:
                        break
                    if previous is not None:
                        rows, _, _ = frame_metrics(frame, previous, loaded_rows(history, owner), rings)
                        writer.writerows(rows)
            run.launch = advance
            try:
                status = segment(run, reference, fold, end)
            finally:
                run.launch = launch
        frames = run.result()['completed']
        if not run.result()['error']:
            calls = [int(scalar.solver.stats.numpy()[3]) if hybrid else 0, int(lp.device.stats.numpy()[3])]
            assert calls == ([5*frames, frames] if hybrid else [0, 6*frames])
            (out/'calls.json').write_text(json.dumps(dict(jacobi=calls[0], dual=calls[1])))
        return status
    return observe
