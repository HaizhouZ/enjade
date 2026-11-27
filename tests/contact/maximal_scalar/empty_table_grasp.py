"""Settle both open pads on the bare plane before commanding finger motion."""
import json

import numpy as np


def observe(sim, ctrl, reference, grasp, out, mode):
    begin, open_frame, closed_frame = 89, 96, 144
    last = 1200
    run = sim.capture_run(controller=ctrl, record=last)
    run.launch(begin-1)
    record = run.records[0]
    dt = sim.dt
    previous_target = ctrl.targets[begin-1, :7].numpy().astype(float)
    _, direct = grasp.supports()
    filtered = direct.copy()
    integral = np.zeros(2)
    trim = np.zeros(2)
    samples, pad_positions = [], []
    settled = None
    freeze_frame = None
    fixed_wrist = mode.startswith("fixed-")
    stable_count = 24
    travel_frames = closed_frame-open_frame
    min_clearance = np.inf
    cloth_stop = sim.worlds[0].model.soft_vertex_count
    for frame in range(begin,last+1):
        source = min(frame,open_frame)
        nominal = reference[source].copy()
        R, t, _ = grasp.fk(nominal[:7])
        previous = record.poses[frame-1,7].numpy()[:3]
        centers = np.array([record.positions[frame-1, ids[0]:ids[-1]+1].numpy().mean(0) for ids in grasp.pads])
        span = centers[0,:2]-centers[1,:2]
        axis = np.array([span[1],-span[0],0.])/np.linalg.norm(span)
        filtered += dt/(.05+dt)*(direct-filtered)
        integral = np.clip(integral+dt*(grasp.force-filtered),-grasp.force,grasp.force)
        previous_xy = grasp.fk(reference[min(frame-1,open_frame),:7])[1][:2]
        trim = np.clip(trim+dt*np.clip(5*(previous_xy-previous[:2]),-.03,.03),-.018,.018)
        if fixed_wrist and freeze_frame is None and frame>=begin+16 and min(direct)>=1.:
            freeze_frame = frame
        if freeze_frame is None:
            nominal[:7] = grasp.compliant_target(nominal,R,t,trim,1.,record,frame,begin,axis,
                                                  centers,previous,filtered,integral,previous_target,dt)
        else:
            nominal[:7] = previous_target
        previous_target = nominal[:7].astype(np.float32).astype(float)
        progress = 0 if settled is None or mode.endswith('hold') else min(frame-settled,travel_frames)
        nominal[7:] = reference[open_frame+progress,7:]
        ctrl.targets[frame].copy_(nominal.astype(np.float32))
        run.launch(1)
        status = run.result()
        if status['error']:
            raise RuntimeError(status)
        total, direct = grasp.supports()
        xyz = record.positions[frame].numpy()
        pad = [xyz[ids] for ids in grasp.pads]
        clearance = xyz[:cloth_stop,0].min()-max(points[:,0].max() for points in pad)
        min_clearance = min(min_clearance,float(clearance))
        if clearance <= .01 or not np.array_equal(total,direct):
            raise RuntimeError("Cloth isolation failed")
        # Include both ends of each sole when checking that the pads are at rest.
        pad_positions.append(np.concatenate([points[-8:] for points in pad]))
        z = [1000*float(points[:,2].min()) for points in pad]
        opening = record.joint_states[frame,7:9,0].numpy()*1000
        samples.append([frame,*direct,*z,*opening,progress,*nominal[7:]*1000])
        eligible = not fixed_wrist or (freeze_frame is not None and frame-freeze_frame+1>=stable_count)
        if eligible and settled is None and frame>=open_frame+stable_count-1:
            recent = np.asarray(samples[-stable_count:])
            spread = np.ptp(pad_positions[-stable_count:],axis=0)
            if np.min(recent[:,1:3]) >= 1. and np.max(np.linalg.norm(spread,axis=1)) <= .0001:
                settled = frame
        if settled is not None and frame == settled+travel_frames+24:
            break
    rows = np.asarray(samples)
    np.savetxt(out/'bare-table.csv',rows,delimiter=',',comments='',header=
               'frame,left_table_N,right_table_N,left_min_mm,right_min_mm,left_joint_mm,right_joint_mm,closure_step,left_target_mm,right_target_mm')
    np.savez_compressed(out/'pad-corners.npz', frame=rows[:,0], xyz=np.stack(pad_positions))
    report = dict(mode=mode,wrist_target_fixed_from=freeze_frame,settled_frame=settled,completed_frame=frame,
                  outer=sim.sweeps,inner=sim.solvers[0].pcg.inner,per_finger_target_N=grasp.force,
                  settle_frames=stable_count,settle_min_force_N=1.,settle_max_position_span_mm=.1,
                  min_cloth_to_pad_x_separation_m=min_clearance)
    if settled is not None:
        test = rows[(rows[:,0]>settled)&(rows[:,0]<=settled+travel_frames)]
        missing = test[test[:,1]<=0]
        report.update(test_frames=len(test),left_zero_frames=len(missing),
                      first_left_zero=int(missing[0,0]) if len(missing) else None)
    (out/'bare-table.json').write_text(json.dumps(report,indent=2))
