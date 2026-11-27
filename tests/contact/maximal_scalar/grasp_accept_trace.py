"""Snapshot first-grasp DAT inputs and published anchors inside the captured frame."""
import ctypes as C

import numpy as np

from shared_scenes import P, gpu, kernel


def trace_accepts(solver, early_stats, final_stats, spatial_library, output, *, alpha_lp=None):
    lib = C.CDLL(str(spatial_library))
    g = solver.integration
    rigid = solver.joint_acceptance.rigid
    stages = {}

    def wrap(accept, stats, slots, stage):
        buffers = {}
        def copies(tensors, offset):
            launches = []
            for name, tensor in tensors.items():
                buffer = gpu.empty((slots, *tensor.shape), dtype=tensor.dtype)
                buffers[name] = buffer
                launches.append(kernel(lib, 'spatial_trace_words', [P, P, C.c_int, P, C.c_int, C.c_int],
                                       [tensor.data_ptr(), buffer.data_ptr(), tensor.numel()*tensor.element_size()//4,
                                        stats.data_ptr(), slots, offset]))
            return launches

        before = copies(dict(anchor=g.anchor, trial=g.trial, delta=g.displacement,
                             rigid_anchor=rigid.anchor, rigid_trial=rigid.trial), 0)
        after = copies(dict(accepted=g.anchor, rigid_accepted=rigid.anchor), 1)
        stages[stage] = buffers
        def traced(reset):
            for launch in before:
                launch()
            accept(reset)
            for launch in after:
                launch()
        return traced

    solver.accept = wrap(solver.accept, early_stats, 5, 'early')
    solver.final_accept = wrap(solver.final_accept, final_stats, 1, 'final')

    def sample(run):
        last = 0
        for frame in (88, 89, 90, 115, 120, 121, 122, 123, 128, 130, 140, 180, 300):
            run.launch(frame-last)
            status = run.result()
            if status['error'] or status['completed'] != frame:
                raise RuntimeError(status)
            if early_stats.numpy()[3] != frame*5 or final_stats.numpy()[3] != frame:
                raise ValueError('Unexpected acceptance count')
            tensors = {name: np.concatenate([stages[key][name].numpy()[:, 0] for key in ('early', 'final')])
                       for name in stages['early']}
            np.savez_compressed(output/f'accept-{frame}.npz', **tensors)
            if alpha_lp is not None and frame in (89, 90, 120, 122, 130, 140):
                count, _, values, bounds, *_ = alpha_lp.packed_rows
                rows = int(count.item())
                np.savez_compressed(output/f'final-lp-{frame}.npz',
                                    columns=alpha_lp.host_columns(rows), values=values[:14*rows].numpy().reshape(14, rows),
                                    rhs=bounds[:rows].numpy(), caps=alpha_lp.caps.numpy(),
                                    costs=alpha_lp.costs.numpy(), unit=alpha_lp.unit.numpy())
            last = frame
    return sample


def shadow_pricing(solver, live, alternate, out):
    """Compare two coordinate systems on each live proposal, publishing only the live result."""
    import csv
    joint = solver.joint_acceptance
    g = solver.integration
    changed = (joint.rigid.anchor, g.displacement, g.factors, g.status)
    saved = [gpu.empty(v.shape, dtype=v.dtype) for v in changed]
    stats = live.device.stats
    tensors = {}
    def sample_tensor(name, tensor, offset):
        ring = gpu.empty((6, *tensor.shape), dtype=tensor.dtype)
        tensors[name] = ring
        return kernel(live.device.lib, 'spatial_trace_words', [P,P,C.c_int,P,C.c_int,C.c_int],
                      [tensor.data_ptr(),ring.data_ptr(),tensor.numel()*tensor.element_size()//4,stats.data_ptr(),6,offset])

    incoming = [sample_tensor(k,t,0) for k,t in [('a',changed[0]),('qt',joint.rigid.trial),('delta',g.displacement)]]
    other = [sample_tensor(k,t,0) for k,t in [('other_pose',changed[0]),('other_delta',g.displacement),
                                              ('other_unit',alternate.unit),('shadow_status',g.status)]]
    actual = [sample_tensor(k,t,1) for k,t in [('live_pose',changed[0]),('live_delta',g.displacement),('live_unit',live.unit)]]
    def compare():
        for capture in incoming: capture()
        for v,save in zip(changed,saved): save.copy_(v)
        alternate.solve()
        for capture in other: capture()
        for v,save in zip(changed,saved): v.copy_(save)
        live.solve()
        for capture in actual: capture()
    joint.solve = compare
    def read(device):
        model=device.simulation.worlds[0].model
        ns=model.soft_vertex_count
        points=[np.asarray(b.points,dtype='f').astype(float) for b in model.bodies]
        with (out/'same-trial.csv').open('w') as file:
            w=csv.writer(file);w.writerow(['frame','call','maximum_cloth_mm','maximum_left_mm','maximum_right_mm','max_patch_z_mm'])
            for frame in range(1,151):
                device.launch(1)
                status=device.result()
                if status['error']:return
                assert stats.numpy()[3]==frame*6 and alternate.device.stats.numpy()[0]==0
                data={k:v.numpy()[:,0] for k,v in tensors.items()}
                ds=(data['other_delta'][:,:ns].astype(float)-data['live_delta'][:,:ns])*1000
                dp=(data['other_pose'].astype(float)-data['live_pose'])*1000
                tips=[]
                for b in (8,9):
                    poses=dp[:,b]
                    xyz=poses[:,None,:3]+np.einsum('vi,kij->kvj',points[b],poses[:,3:].reshape(6,3,3))
                    tips.append(np.max(np.linalg.norm(xyz,axis=2),axis=1))
                cloth=np.linalg.norm(ds,axis=2).max(1);z=abs(ds[:,[1,2,3,42,43,44,83,84,85],2]).max(1)
                w.writerows((frame,i,cloth[i],tips[0][i],tips[1][i],z[i]) for i in range(6))
                if frame in (1,2,3,85,88,89,97,110,114,122,130) or max(cloth.max(),tips[0].max(),tips[1].max())>.025:
                    np.savez_compressed(out/f'shadow-{frame}.npz',**data)
        from franka_shared_simplex import recapture_remaining_frames
        joint.solve=live.solve
        recapture_remaining_frames(device)
        device.launch(150)
    return read


def first_touch_pads(device, solver, model, baseline, alternate, output, corrections_only=False):
    """Observe trial and accepted material points at first touch, keeping the same recorded controller."""
    from grasp_pad_trace import GraspPadTrace
    from franka_shared_simplex import recapture_remaining_frames
    device.launch(85)
    assert device.result()['completed'] == 85
    trace = GraspPadTrace(solver,model)
    original = solver.accept
    for frame in range(86,97):
        phase = 0
        def sample(reset):
            nonlocal phase
            solver.joint_acceptance.solve = baseline.solve if reset and corrections_only else alternate.solve
            trace.observe(original, reset, frame, phase)
            phase += 1
        solver.accept = sample
        device._frame()
        assert phase == 6
        device.state[1:2].fill_(frame)
    solver.accept = original
    solver.joint_acceptance.solve = baseline.solve
    trace.save(output)
    recapture_remaining_frames(device)
    device.launch(204)
