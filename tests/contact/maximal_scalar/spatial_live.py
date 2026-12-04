"""Bind the bounded spatial LP to the Franka frame graph, using live DAT buffers."""
import ctypes as C

import numpy as np

from shared_scenes import DeviceSimplex, Field, Input, OWNER_BACKEND, P, gpu, kernel, pointers
from spatial_franka import SourceRows, bind_prepared_selection, host_columns, joint_tables


from vertex_lab.solver._hybrid_dat.spatial import MeshSpatial as FrankaSpatial, bind_final_dual


def trace_first_grasp(sim, ctrl, candidate, trajectory, out):
    """Inspect six accepts per sampled frame without moving work out of the CUDA graph."""
    import json

    solver = sim.solvers[0]
    g, j = solver.integration, solver.joint_acceptance
    ns = j.soft_count
    material = np.asarray(sim.worlds[0].model.rest)[:ns]
    patch = np.flatnonzero((abs(material[:,0]-.22)<.016) & (abs(material[:,1]+.17525)<.02))
    frames = [89, 110, 114, *range(116,142), 160, 180]
    before = (g.anchor, g.displacement, j.rigid.anchor, j.rigid.trial)
    after = (g.displacement, j.rigid.anchor, candidate.unit, candidate.caps,
             candidate.device.buffers[0][:5], candidate.selected_count)
    slots = 1+sim.sweeps
    buffers = [gpu.empty((slots,*v.shape),dtype=v.dtype) for v in (*before,*after)]
    def trace_launches(inputs, outputs, offset):
        return [kernel(candidate.geometry_library,"spatial_trace_words",[P,P,C.c_int,P,C.c_int,C.c_int],
                       [src.data_ptr(),dst.data_ptr(),src.numel()*src.element_size()//4,
                        candidate.device.stats.data_ptr(),slots,offset]) for src,dst in zip(inputs,outputs)]
    first = trace_launches(before,buffers,0)
    second = trace_launches(after,buffers[len(before):],1)
    def accept():
        for launch in first: launch()
        candidate.solve()
        for launch in second: launch()
    j.solve = accept
    run = sim.capture_run(controller=ctrl)
    records = []
    with np.load(trajectory) as data:
        expected_q, expected_pose = data['q'], data['pose']
    last = 0
    for frame in frames:
        run.launch(frame-last)
        status = run.result()
        if status['error'] or status['completed'] != frame:
            raise RuntimeError(status)
        last = frame
        np.testing.assert_array_equal(sim.worlds[0].positions(),expected_q[frame])
        np.testing.assert_array_equal(sim.worlds[0].body_pose.numpy(),expected_pose[frame])
        for outer, row in enumerate(zip(*(buf.numpy() for buf in buffers))):
            a,d,qa,qt,step,qp,u,caps,work,kept = row
            point = a[0,:ns]
            proposed = d[0,:ns]
            accepted = step[0,:ns]
            physical = caps*u
            ref_delta = (proposed.astype(float)*physical[:3*ns].reshape(ns,3)).astype('f')
            np.testing.assert_array_equal(ref_delta,accepted)
            expected_rigid = []
            from maximal_scalar.spatial_rotation import velocity_basis
            for b,(anchor,trial) in enumerate(zip(qa[0],qt[0])):
                basis,_,_ = velocity_basis(anchor.astype(float),trial.astype(float),np.zeros((1,3)))
                expected_rigid.append(anchor+physical[3*ns+7*b:3*ns+7*b+7]@basis)
            np.testing.assert_allclose(qp[0],np.asarray(expected_rigid,dtype='f'),atol=1.e-8,rtol=0)
            trial_z = point[patch,2] + proposed[patch,2]
            end_z = point[patch,2] + accepted[patch,2]
            records.append(dict(frame=frame,call=outer,anchor_high_mm=1000*float(point[patch,2].max()),
                trial_high_mm=1000*float(trial_z.max()),accepted_high_mm=1000*float(end_z.max()),
                largest_patch_z_cut_mm=1000*float(np.max(abs(proposed[patch,2]-accepted[patch,2]))),
                vertex1_mm=[1000*float(v) for v in (point[1,2],point[1,2]+proposed[1,2],point[1,2]+accepted[1,2])],
                retained_endpoints=int(kept[0]),pivots=int(work[1])))
    (out/'grasp-accepts.json').write_text(json.dumps(records,indent=2))


def save_capacity_input(spatial, out):
    work = spatial.device.buffers[0][:5].numpy()
    if work[3] in (1,2,3,4,5) and work[0]==spatial.device.stats.numpy()[4]:
        count, columns, values, bounds, *_ = spatial.packed_rows
        m = int(count.item())
        np.savez_compressed(out/'capacity-input.npz',columns=spatial.host_columns(m),
            values=values[:14*m].numpy().reshape(14,m),bounds=bounds[:m].numpy(),
            costs=spatial.costs.numpy(),row_capacity=bounds.numel(),mapping=spatial.device.buffers[1].numpy()[9:],work=work,
            retained=spatial.device.buffers[4].numpy(), mask=spatial.device.buffers[5].numpy()[:(m+31)//32])


def trace_trial_frame(sim, run, candidate, out):
    """Capture the six DAT inputs for the next frame on the existing graph stream."""
    import json
    from franka_shared_simplex import recapture_remaining_frames

    solver = sim.solvers[0]
    g, joint, data = solver.integration, solver.joint_acceptance, solver.dat.candidates
    sources = {
        "anchor": g.anchor,
        "displacement": g.displacement,
        "body_anchor": joint.rigid.anchor,
        "body_trial": joint.rigid.trial,
        "candidate_header_pairs": data.I,
        "candidate_geometry": data.Geometry,
        "candidate_coefficients": data.Coefficients,
    }
    slots = 1 + sim.sweeps
    captures = {name: gpu.empty((slots, *src.shape), dtype=src.dtype) for name, src in sources.items()}
    launches = [
        kernel(candidate.geometry_library, "spatial_trace_words", [P, P, C.c_int, P, C.c_int, C.c_int],
               [src.data_ptr(), captures[name].data_ptr(), src.numel() * src.element_size() // 4,
                candidate.device.stats.data_ptr(), slots, 0])
        for name, src in sources.items()
    ]

    def traced_solve():
        for launch in launches:
            launch()
        candidate.solve()

    joint.solve = traced_solve
    recapture_remaining_frames(run)
    start_frame = run.result()["completed"]
    run.launch(1)
    status = run.result()
    arrays = {name: capture.numpy() for name, capture in captures.items()}
    arrays["stats"] = candidate.device.stats.numpy()
    arrays["status"] = g.status.numpy()
    arrays["previous_positions"] = run.records[0].positions[start_frame].numpy()
    arrays["previous_pose"] = run.records[0].poses[start_frame].numpy()
    arrays["header"] = data.I.numpy()[0, :int(max(Field.dat_candidates, Field.candidate_count)) + 1]
    np.savez_compressed(out / "trial-capture.npz", **arrays)
    count, _, values, bounds, *_ = candidate.packed_rows
    row_count = int(count.item())
    np.savez_compressed(out / "trial-lp.npz", columns=candidate.host_columns(row_count),
                        values=values[:14 * row_count].numpy().reshape(14, row_count),
                        bounds=bounds[:row_count].numpy(), costs=candidate.costs.numpy())
    (out / "trial-capture.json").write_text(json.dumps(dict(
        start_frame=start_frame, status=status, slots=slots, stats=arrays["stats"].tolist(),
        expected_previous_frame=1011), indent=2))
