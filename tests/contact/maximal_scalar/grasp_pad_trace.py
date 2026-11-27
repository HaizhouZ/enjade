"""Read current pad rows after force recovery and follow their material points through DAT."""
import numpy as np


class GraspPadTrace:
    def __init__(self, solver, model):
        self.solver = solver
        self.owner = np.asarray(model.data.vertex_body)
        self.soft_count = model.soft_vertex_count
        self.rest = solver.joint_acceptance.rigid.points.numpy()[:,:,0]
        material = np.asarray(model.rest)[:self.soft_count]
        self.patch = np.flatnonzero((abs(material[:,0]-.22)<.016) & (abs(material[:,1]+.17525)<.02))
        self.patch_samples = []
        self.trial_patch = []
        self.trial_geometry = []
        self.pad_poses = []
        self.tracked = np.unique(np.r_[self.patch,4,86,124:129,164:170,204:211,1938:1979])
        self.geometry = []
        self.geometry_labels = []
        self.settings = solver.integration.settings[0].numpy()[:2]
        self.samples = []
        self.rows = []

    def geometry_after(self,frame,outer):
        self.geometry_labels.append((frame,outer))
        self.geometry.append(self.solver.integration.anchor[0].numpy()[self.tracked])

    def observe(self, action, reset, frame, outer):
        if reset:
            action(reset)
            self.geometry_after(frame,outer)
            return
        s = self.solver
        h = s.contact.history
        count = int(s.integration.status[0,1].item())
        slots = h.rows[0,:count].numpy()
        slots = slots[slots >= 0]
        ids = h.ids[0].numpy()[:,slots].T
        weights = h.weights[0].numpy()[:,slots].T.astype(float)
        owners = self.owner[ids.clip(min=0)]
        valid = (ids >= 0) & (weights != 0)
        keep = ((owners < 0) & valid).any(1) & (np.isin(owners,[8,9]) & valid).any(1)
        ids,weights,owners,slots = ids[keep],weights[keep],owners[keep],slots[keep]
        keys = h.keys[0].numpy()[:,slots].T
        state = h.state[0].numpy()[slots]
        normal = state[:,4:7].astype(float)
        force = state[:,:3].astype(float)
        fn = (force*normal).sum(1)
        soft = (ids >= 0) & (owners < 0)
        wi = weights*soft
        orient = wi.sum(1)
        wi /= orient[:,None]
        rigid = (ids >= 0) & np.isin(owners,[8,9]) & (weights!=0)
        body = (owners*rigid).max(1)
        wr = weights*rigid
        wr /= wr.sum(1)[:,None]
        corners = self.rest[(ids-self.soft_count).clip(min=0)].copy()
        data = h.data[0].numpy()[:,slots].T
        if data.shape[1]>=32:
            embedded = data[:,16:20]>0
            corners[embedded] = data[:,20:32].reshape(-1,4,3)[embedded]
        pad_material = (wr[:,:,None]*corners).sum(1)
        # Express the cloth contact location in the moving finger frame.
        def positions():
            xyz = s.integration.anchor[0].numpy()
            pose = s.joint_acceptance.rigid.anchor[0].numpy()[body].astype(float)
            point = (wi[:,:,None]*xyz[ids.clip(min=0)]).sum(1)
            local = np.linalg.solve(pose[:,3:].reshape(-1,3,3).transpose(0,2,1),
                                    (point-pose[:,:3])[:,:,None])[:,:,0]
            return point,local,xyz[self.patch]
        point,local,start_patch = positions()
        trial = s.integration.trial[0].numpy()
        self.trial_patch.append(trial[self.patch])
        self.trial_geometry.append(trial[self.tracked])
        action(reset)
        self.geometry_after(frame,outer)
        endpoint,endlocal,end_patch = positions()
        self.patch_samples.append((start_patch,end_patch))
        self.pad_poses.append(s.joint_acceptance.rigid.anchor[0].numpy()[8:10])
        row = np.column_stack((np.full(len(ids),frame),np.full(len(ids),outer),body,keys,ids,wi,
                               fn,force,normal,point,local,endpoint,endlocal,orient,pad_material))
        self.samples.append((frame,outer,len(row)))
        self.rows.append(row)

    def save(self, out):
        np.savez_compressed(out/'pad-rows.npz',rows=np.concatenate(self.rows),samples=np.array(self.samples),
            tracked=self.tracked,geometry=self.geometry,geometry_labels=self.geometry_labels,settings=self.settings,
            patch_ids=self.patch,patch=self.patch_samples,trial_patch=self.trial_patch,pad_poses=self.pad_poses,
            trial_geometry=self.trial_geometry,
            fields='frame outer body key0 key1 id0 id1 id2 id3 cloth_w0 cloth_w1 cloth_w2 cloth_w3 fn fx fy fz nx ny nz x y z local_x local_y local_z end_x end_y end_z end_local_x end_local_y end_local_z cloth_sign pad_x pad_y pad_z'.split())


def trace_natural(sim, ctrl, reference, last_frame, out, friction_window=None, friction_pad="right"):
    """Read pad rows and verify the committed geometry against the natural film."""
    solver = sim.solvers[0]
    run = sim.capture_run(controller=ctrl, record=420 if friction_window else 0)
    run.launch(88)
    assert run.result()["completed"] == 88
    trace = GraspPadTrace(solver, sim.worlds[0].model)
    original = solver.accept
    refresh = solver.refresh_outer
    finger = 8 if friction_pad == "left" else 9
    changed = []
    with np.load(reference) as saved:
        xyz, poses = saved["q"], saved["pose"]
    try:
        for frame in range(89, last_frame+1):
            phase = 0
            def observe(reset):
                nonlocal phase
                trace.observe(original,reset,frame,phase)
                phase += 1
            def set_pad_friction(first):
                refresh(first)
                h = solver.contact.history
                count = int(solver.integration.status[0,1].item())
                slots = h.rows[0,:count].numpy()
                slots = slots[slots >= 0]
                ids = h.ids[0].numpy()[:,slots]
                owner = trace.owner[ids.clip(min=0)]
                valid = (ids >= 0) & (h.weights[0].numpy()[:,slots] != 0)
                select = slots[np.any(valid & (owner==finger),0) & np.any(valid & (owner<0),0)]
                arr = h.data[0,12].numpy()
                np.testing.assert_allclose(arr[select],sim.worlds[0].model.contact.friction)
                arr[select] = friction_window[2]
                h.data[0,12].copy_(arr)
                changed.append(len(select))
            solver.refresh_outer = (set_pad_friction if friction_window
                                    and friction_window[0] <= frame <= friction_window[1] else refresh)
            solver.accept = observe
            run._frame()
            assert phase == sim.sweeps+1 and not run.result()["error"]
            run.state[1:2].fill_(frame)
            if (not friction_window or frame < friction_window[0]
                    or np.isclose(friction_window[2],sim.worlds[0].model.contact.friction)):
                np.testing.assert_array_equal(sim.worlds[0].positions(), xyz[frame])
                np.testing.assert_array_equal(sim.worlds[0].body_pose.numpy(), poses[frame])
    finally:
        solver.accept = original
        solver.refresh_outer = refresh
    trace.save(out)
    if friction_window:
        import json
        run.launch(420-last_frame)
        status = run.result()
        assert status["completed"] == 420 and not status["error"]
        assert len(changed)==5*(friction_window[1]-friction_window[0]+1) and sum(changed)>0
        q=run.records[0].positions[:421].numpy();pose=run.records[0].poses[:421].numpy()
        if np.isclose(friction_window[2],sim.worlds[0].model.contact.friction):
            np.testing.assert_array_equal(q,xyz[:421])
            np.testing.assert_array_equal(pose,poses[:421])
        points=q[:,trace.patch]
        hand=pose[180:420,7]
        local=np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),
            (points[180:420].mean(1)-hand[:,:3])[...,None])[...,0]
        drift=float(1000*np.linalg.norm(local-local[0],axis=1).max())
        (out/'friction.json').write_text(json.dumps(dict(window=friction_window,finger=friction_pad,rows=changed,
            top120_mm=float(points[120,:,2].max()*1000),top180_mm=float(points[180,:,2].max()*1000),
            drift_mm=drift,completed=status["completed"]),indent=2))



def omit_response_keys(solver, keys):
    """Omit the specified physical feature keys once, before native slot publication."""
    history = solver.contact.history
    cap = history.response_geometry.shape[1]
    heads = history.response_heads[0]
    count = int(heads[4*cap:4*cap+1].item())
    assert 0 <= count <= cap
    order = heads[3*cap:3*cap+count].numpy()
    packed = heads[:2*cap].numpy().reshape(-1,2)
    skip = np.array([tuple(row) in keys for row in packed[order]], dtype=bool)
    found = {tuple(row) for row in packed[order[skip]]}
    if found != keys:
        raise ValueError(f"Missing diagnostic row keys: {keys-found}")
    remaining = order[~skip]
    if len(remaining):
        heads[3*cap:3*cap+len(remaining)].copy_(remaining)
    heads[4*cap:4*cap+1].fill_(len(remaining))
    return dict(input_count=count,omitted=int(skip.sum()),remaining=len(remaining))
