"""Franka position targets with two independent vertical support measurements."""
import json

import numpy as np
from scipy.spatial.transform import Rotation

from table_force import TableForce


class SupportedGrasp(TableForce):
    def __init__(self, model, sim, controller, force, out, *, compliant=False, timed=False, tilt_for_cloth=False):
        super().__init__(model, sim, controller, force, out, False)
        self.tilt_for_cloth = tilt_for_cloth
        if tilt_for_cloth:
            # Height from the bare table to a pad resting on one cloth layer.
            half = np.asarray(model.data.collision_thickness)[:model.soft_vertex_count]
            self.layer_height = 2. * (float(half.max()) + model.contact.radius)
            self.pad_frames = []
            # With the right side higher, the lowest contact edges are the
            # outside edge of the left sole and the inside edge of the right sole.
            for side, corners in ((8, [1942,1946]), (9, [1974,1978])):
                joint = model.joints[side-1]
                owner = np.flatnonzero(np.asarray(model.data.vertex_body)==side)
                point = model.bodies[side].points[np.array(corners)-owner[0]].mean(0)
                P = Rotation.from_quat(np.roll(joint.parent_quaternion,-1)).as_matrix()
                C = Rotation.from_quat(np.roll(joint.child_quaternion,-1)).as_matrix()
                self.pad_frames.append((joint.parent_position+P@C.T@(point-joint.child_position), P[:,2]))
        self.timed = timed
        self.compliant = compliant
        self.owner = np.asarray(model.data.vertex_body)
        self.pads = [np.flatnonzero(self.owner == body) for body in (8, 9)]
        self.stiffness = np.array([joint.kp for joint in model.joints[:7]])
        self.damping = np.array([joint.kd for joint in model.joints[:7]])
        self.samples = []
        self.hold_frames = 0

    def compliant_target(self, nominal, R, t, trim, blend, record, frame, begin,
                         axis, centers, previous, filtered, preload_integral, previous_target, dt):
        arm = self.ik(nominal[:7].astype(float), R, t + blend*np.r_[trim,0.])
        q = record.joint_states[frame-1, :7, 0].numpy().astype(float)
        q_last = record.joint_states[frame-2, :7, 0].numpy().astype(float)
        qdot = (q-q_last)/dt
        _, _, jac = self.fk(q)
        # Virtual work for unit wrist heave and unit tilt, at fixed xy.
        task = np.zeros((2,6))
        task[0,2] = 1.
        task[1,3:] = axis
        modes = np.linalg.lstsq(jac, task.T, rcond=None)[0]
        speed = task @ jac @ qdot
        press = np.clip(self.force + .25*(self.force-filtered) + preload_integral, 0., 2*self.force)
        lever = np.cross(centers-previous, [0.,0.,1.]) @ axis
        # A compliant wrist has damping but no return-to-level spring.
        desired = np.array([-press.sum(), -press @ lever]) - [200.*speed[0], 1.5*speed[1]]
        kd_dt = self.damping/dt
        nominal_torque = self.stiffness*(arm-q) + kd_dt*(arm-previous_target) - self.damping*qdot
        correction = (task @ jac).T @ (desired - modes.T @ nominal_torque)
        ramp = np.clip((frame-begin+1)/16, 0., 1.)
        target = arm + blend*ramp*ramp*(3.-2.*ramp)*correction/(self.stiffness+kd_dt)
        return target

    def supports(self):
        plane = self.plane
        table = np.array([
            np.sum(np.maximum(0., plane.state[0, ids[0]:ids[-1]+1, 2, 0].numpy()) *
                   (plane.active[0, ids[0]:ids[-1]+1, 0].numpy() != 0), dtype=float)
            for ids in self.pads
        ])
        history = self.sim.solvers[0].contact.history
        count = int(history.control[0, 1].item())
        slots = history.rows[0, :count].numpy()
        slots = slots[slots >= 0]
        ids = history.ids[0].numpy()[:, slots].T
        weights = history.weights[0].numpy()[:, slots].T.astype(float)
        owners = self.owner[ids.clip(min=0)]
        valid = (ids >= 0) & (weights != 0.)
        cloth = ((owners < 0) & valid).any(axis=1)
        state = history.state[0].numpy()[slots].astype(float)
        pressure = (state[:, :3] * state[:, 4:7]).sum(axis=1).clip(min=0.)
        total = table.copy()
        for index, body in enumerate((8, 9)):
            share = (weights * valid * (owners == body)).sum(axis=1)
            total[index] += np.sort((share * pressure * state[:, 6])[cloth]).sum()
        return total, table

    def extend_timeline(self, targets):
        # Insert the two approach dwells in the original planner timeline.
        return np.repeat(targets, 1 + self.hold_frames * np.isin(np.arange(len(targets)), [96, 744]), axis=0)

    def segment(self, run, reference, fold, end):
        begin, close, closed, lift = (89, 96, 144, 180) if fold == 1 else (735, 744, 804, 840)
        offset = self.hold_frames if self.timed and fold == 2 else 0
        begin, close, closed, lift = (v + offset for v in (begin, close, closed, lift))
        if self.timed:
            closed += self.hold_frames
            lift += self.hold_frames
        elif self.hold_frames:
            reference = np.concatenate((reference[:close], np.repeat(reference[close:close+1], self.hold_frames, axis=0), reference[close:]))
            closed += self.hold_frames
            lift += self.hold_frames
        pregrasp = np.array([reference[closed, 7], reference[close, 8]])
        controlled = bool(self.force or self.tilt_for_cloth)
        if controlled:
            # Land the outer finger at its closing position. Only the inner
            # finger travels along the table to gather the cloth.
            reference = reference.copy()
            first = 25 if fold == 1 else 601 + offset
            # Place the closing line at the near cloth edge. With the original
            # center the outer pad ends its stroke on top of the sheet.
            last = lift+16
            for step in range(first, last+1):
                mix = min(np.clip((step-first)/32, 0., 1.), np.clip((last-step)/16, 0., 1.))
                mix = mix*mix*(3.-2.*mix)
                R, t, _ = self.fk(reference[step,:7])
                target = t + [0., -.008*mix, 0.]
                if self.tilt_for_cloth:
                    left, right = [origin + axis*opening for (origin, axis), opening
                                   in zip(self.pad_frames, pregrasp)]
                    separation = R@(right-left)
                    axis = np.cross(separation, [0.,0.,1.])
                    span = np.linalg.norm(axis)
                    # Once the inner pad lands on cloth, lower the outer pad about that support.
                    settle = np.clip((step-begin+1)/(close-begin+1), 0., 1.)
                    settle = settle*settle*(3.-2.*settle)
                    tilt = Rotation.from_rotvec(axis/span * settle*mix*np.arctan2(self.layer_height, span))
                    tilted = tilt.as_matrix()@R
                    target += (R-tilted)@right
                    R = tilted
                reference[step,:7] = self.ik(reference[step,:7].astype(float), R, target)
            self.ctrl.targets[first:last+1, :7].copy_(reference[first:last+1, :7].astype(np.float32))
            air = np.arange(first, close)
            mix = np.clip((air-first)/32., 0., 1.)
            mix = (mix*mix*(3.-2.*mix))[:, None]
            original = reference[air, 7:]
            self.ctrl.targets[first:close, 7:].copy_((original + mix*(pregrasp-original)).astype(np.float32))
        run.launch(begin - 1 - run.result()['completed'])
        record = run.records[0]
        dt = self.sim.dt
        phase = close+self.hold_frames
        trim = np.zeros(2)
        height = roll = 0.
        preload_integral = np.zeros(2)
        previous_target = self.ctrl.targets[begin-1, :7].numpy().astype(float)
        load, direct = self.supports()
        filtered = np.array([direct[0], load[1]]) if self.compliant else load.copy()
        if not controlled:
            phase = closed
        status = run.result()
        ready = False
        for frame in range(begin, min(lift+16, end)+1):
            if status['error']:
                break
            nominal = reference[frame]
            R, t, jac = self.fk(nominal[:7])
            previous = record.poses[frame-1, 7].numpy()[:3]
            xy_error = self.fk(reference[frame-1, :7])[1][:2] - previous[:2]
            centers = np.array([record.positions[frame-1, ids[0]:ids[-1]+1].numpy().mean(0) for ids in self.pads])
            separation = centers[0, :2]-centers[1, :2]
            span = np.linalg.norm(separation)
            axis = np.array([separation[1], -separation[0], 0.])/span
            current_pose = record.poses[frame-1, 7].numpy()
            measured_roll = Rotation.from_matrix(current_pose[3:].reshape(3,3).T @ R.T).as_rotvec() @ axis
            height_error = current_pose[2] - t[2]
            if frame <= lift and self.force:
                if self.compliant:
                    measured = np.array([direct[0], load[1]])
                    filtered += dt/(.05+dt) * (measured-filtered)
                    preload_integral = np.clip(preload_integral + dt*(self.force-filtered), -self.force, self.force)
                else:
                    filtered += (dt/(.05+dt))*(load-filtered)
                    speed = np.clip(.0005 * (filtered-self.force), -.008, .008)
                    height = np.clip(height + dt*speed.mean(), -.012, .012)
                    roll = np.clip(roll + dt*np.clip((speed[0]-speed[1])/span, -.15, .15), -.12, .12)
            if frame <= lift and controlled:
                trim = np.clip(trim + dt*np.clip(5*xy_error, -.03, .03), -.018, .018)
                if frame > close+self.hold_frames and (self.timed or (direct[0] > 0. and load[1] > 0.
                        and np.linalg.norm(xy_error) <= .003)):
                    phase = min(closed, phase+1)
            release = np.clip((frame-lift)/16., 0., 1.)
            blend = 1.-release*release*(3.-2.*release)
            if controlled:
                command = nominal.copy()
                if self.tilt_for_cloth:
                    command[:7] = self.ik(nominal[:7].astype(float), R, t+blend*np.r_[trim,0.])
                elif self.compliant:
                    command[:7] = self.compliant_target(nominal, R, t, trim, blend, record, frame, begin,
                        axis, centers, previous, filtered, preload_integral, previous_target, dt)
                    previous_target = command[:7].astype(np.float32).astype(float)
                else:
                    tilted = Rotation.from_rotvec(blend*roll*axis).as_matrix() @ R
                    z = height + roll*np.cross(axis,t-centers.mean(axis=0))[2]
                    command[:7] = self.ik(nominal[:7].astype(float), tilted, t+blend*np.r_[trim,z])
                    # Static joint spring deflection for the requested support wrench.
                    ramp = np.clip((frame-begin+1)/16, 0., 1.)
                    ramp = ramp*ramp*(3.-2.*ramp)
                    moment = np.cross(centers-previous, [0., 0., -self.force]).sum(axis=0)
                    wrench = np.r_[0., 0., -2*self.force, moment]
                    command[:7] += blend*ramp*(jac.T@wrench)/self.stiffness
                if frame <= lift:
                    fraction = (reference[phase, 7:]-reference[closed, 7:])/(reference[close, 7:]-reference[closed, 7:])
                    command[7:] = reference[closed, 7:] + fraction*(pregrasp-reference[closed, 7:])
                self.ctrl.targets[frame].copy_(command.astype(np.float32))
            run.launch(1)
            status = run.result()
            if status['error']:
                break
            load, direct = self.supports()
            position = record.poses[frame, 7].numpy()[:3]
            self.samples.append([fold, frame, phase, *load, *(position[:2]-t[:2]), height_error if self.compliant or self.tilt_for_cloth else height, measured_roll if self.compliant or self.tilt_for_cloth else roll, *direct])
            if frame == lift:
                ready = phase == closed and (self.timed or (direct[0] > 0. and load[1] > 0.))
                if controlled and not ready:
                    break
        fields = 'fold frame closure_phase left_N right_N x_error_m y_error_m previous_wrist_height_error_m previous_wrist_tilt_rad left_table_N right_table_N'.split()
        if not (self.compliant or self.tilt_for_cloth):
            fields[7:9] = ['height_m', 'roll_rad']
        np.savetxt(self.out/'supported-grasp.csv', self.samples, delimiter=',', header=','.join(fields), comments='')
        summary_path = self.out/'supported-grasp.json'
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        window = np.asarray([s for s in self.samples if s[0] == fold and close+self.hold_frames < s[1] <= lift])
        self.ready_to_lift = bool(ready)
        summary[str(fold)] = dict(compliant_wrist=self.compliant, target_per_pad_N=self.force, closure_complete=phase==closed,
            left_table_and_right_supported_frames=int(((window[:,9]>0)&(window[:,4]>0)).sum()) if len(window) else 0,
            closure_phase=phase, required_phase=closed, device_status=status,
            frames=len(window), both_positive_frames=int((window[:,3:5].min(axis=1)>0).sum()) if len(window) else 0,
            max_horizontal_error_mm=float(1000*np.linalg.norm(window[:,5:7],axis=1).max()) if len(window) else None)
        summary_path.write_text(json.dumps(summary, indent=2))
        if controlled and status['completed'] == lift and not ready:
            return status
        if not status['error'] and status['completed'] < end:
            run.launch(end-status['completed'])
        return run.result()
