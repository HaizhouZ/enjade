"""Franka position targets with two independent vertical support measurements."""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial.transform import Rotation


Pose = tuple[np.ndarray, np.ndarray, np.ndarray]


class TiltedGrasp:
    def __init__(self, model, sim, controller, out, *, first_fold_nominal=None, world=0):
        self.world = world
        self.sim, self.ctrl, self.out = sim, controller, out
        def rot(quat):
            return Rotation.from_quat(np.roll(quat,-1)).as_matrix()
        self.base = (rot(model.bodies[0].quaternion),model.bodies[0].translation)
        self.arm = [(rot(j.parent_quaternion),rot(j.child_quaternion).T,
                     j.parent_position,j.child_position) for j in model.joints[:7]]
        self.max_command_error = 0.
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
        self.owner = np.asarray(model.data.vertex_body)
        self.pads = [np.flatnonzero(self.owner == body) for body in (8, 9)]
        self.samples = []
        self.feedback = None
        self.first_fold_nominal = first_fold_nominal
        self.opening = None

    def fk(self, angles: np.ndarray) -> Pose:
        angles = np.asarray(angles)
        R, t = self.base
        if angles.ndim > 1:
            R = np.broadcast_to(R, (*angles.shape[:-1], 3, 3))
        origins, axes = [], []
        # Independent poses share arm geometry. Leading axes index poses.
        vectors = np.zeros((*angles.shape, 3))
        vectors[..., 2] = angles
        rotations = Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(*angles.shape, 3, 3)
        for rotation,(parent,child,p,c) in zip(np.moveaxis(rotations, -3, 0), self.arm):
            t = t+R@p
            joint = R@parent
            origins.append(t)
            axes.append(joint[..., :, 2])
            R = joint@rotation@child
            t = t-R@c
        origins = np.stack(origins, axis=-2)
        axes = np.stack(axes, axis=-2)
        jac = np.concatenate((np.cross(axes, t[..., None, :] - origins), axes), axis=-1).swapaxes(-1, -2)
        return R,t,jac

    def ik(self, nominal: np.ndarray, desired_R: np.ndarray, desired: np.ndarray, initial: Pose | None = None) -> np.ndarray:
        angles = nominal.copy()
        for iteration in range(8):
            R,t,J = initial if iteration == 0 and initial is not None else self.fk(angles)
            error = np.r_[desired-t,Rotation.from_matrix(desired_R@R.T).as_rotvec()]
            if np.max(np.abs(error))<1e-9:
                commanded = angles.astype(np.float32)
                _, tc, _ = self.fk(commanded)
                self.max_command_error=max(self.max_command_error,float(np.linalg.norm(desired-tc)))
                return commanded
            angles += np.linalg.lstsq(J,error,rcond=None)[0]
        raise ValueError('Hand IK failed to reach the requested pose')

    @staticmethod
    def flush_ik(pending: list[tuple[TiltedGrasp, int, np.ndarray, np.ndarray, np.ndarray, Pose]]) -> None:
        """Solve one feedback frame for independent worlds of the same arm."""
        if not pending:
            return
        arms, frames, commands, goals, targets, initial = zip(*pending)
        angles = np.stack(commands)[:, :7].astype(float)
        target = np.stack(targets)
        goal = np.stack(goals)
        current = np.arange(len(pending))
        for iteration in range(8):
            if iteration == 0:
                R, t, J = map(np.stack, zip(*initial))
            else:
                R, t, J = arms[0].fk(angles[current])
            rotation = Rotation.from_matrix(goal[current] @ R.swapaxes(-1, -2)).as_rotvec()
            error = np.concatenate((target[current] - t, rotation), axis=1)
            active = np.max(np.abs(error), axis=1) >= 1e-9
            if not np.isfinite(error).all():
                raise ValueError('Nonfinite hand IK residual')
            if not active.any():
                break
            current = current[active]
            # Batched SVD, matching the scalar least-squares rank cutoff.
            rcond = np.finfo(float).eps * max(J.shape[-2:])
            angles[current] += (np.linalg.pinv(J[active], rcond=rcond) @ error[active, :, None])[..., 0]
        else:
            raise ValueError('Hand IK failed to reach the requested pose')
        results = angles.astype(np.float32)
        _, reached, _ = arms[0].fk(results)
        errors = np.linalg.norm(target - reached, axis=1)
        for arm, frame, cmd, q, err in zip(arms, frames, commands, results, errors, strict=True):
            arm.max_command_error = max(arm.max_command_error, float(err))
            cmd[:7] = q
            arm.ctrl.targets[frame].copy_(cmd.astype(np.float32))
        pending.clear()

    def supports(self):
        contact = self.sim.worlds[self.world].contact_snapshot(forces_only=True)
        ids, weights = contact["ids"], contact["weights"].astype(float)
        owners = self.owner[ids.clip(min=0)]
        valid = (ids >= 0) & (weights != 0.)
        plane = contact["keys"][:, 0] < 0
        cloth = ((owners < 0) & valid).any(axis=1) & ~plane
        normal = contact["normals"].astype(float)
        pressure = (contact["lam"].astype(float) * normal).sum(axis=1).clip(min=0.) * normal[:, 2]
        table = np.array([pressure[plane & (owners[:, 0] == body)].sum() for body in (8, 9)])
        total = table.copy()
        for index, body in enumerate((8, 9)):
            share = (weights * valid * (owners == body)).sum(axis=1)
            total[index] += np.sort((share * pressure)[cloth]).sum()
        # World-space resultant on the right jaw, including friction.
        share = (weights * valid * (owners == 9)).sum(axis=1)
        if self.feedback is not None:
            self.reactions = np.array([((weights * valid * (owners == b)).sum(axis=1) * contact["lam"][:,2]).sum() for b in (8,9)])
        reaction = (share[:, None] * contact["lam"]).sum(axis=0)
        return total, table, reaction

    def commands(self, run, reference, fold, end, *, nominal_cache=None, read_status=None, rate_scale=1, pending_ik=None):
        if read_status is None:
            read_status = run.result
        schedule = (89, 96, 144, 180) if fold == 1 else (735, 744, 804, 840)
        begin, close, closed, lift = (round(step * rate_scale) for step in schedule)
        entry_ramp, exit_ramp = (round(step * rate_scale) for step in (32, 16))
        pregrasp = np.array([reference[closed, 7], reference[close, 8]])
        if fold == 1 and self.opening is not None:
            pregrasp[1] = self.opening - pregrasp[0]
        reference = reference.copy()
        first = round((25 if fold == 1 else 601) * rate_scale)
        # Place the closing line at the near cloth edge. With the original
        # center the outer pad ends its stroke on top of the sheet.
        last = lift + exit_ramp
        shared_policy = fold == 1 and self.first_fold_nominal is not None
        if shared_policy:
            reference[first:end+1] = self.first_fold_nominal[first:end+1]
            self.ctrl.targets[first:end+1].copy_(reference[first:end+1].astype(np.float32))
        else:
            if nominal_cache is not None and "angles" in nominal_cache:
                reference[first:last+1, :7] = nominal_cache["angles"]
            else:
                for step in range(first, last+1):
                    mix = min(np.clip((step-first)/entry_ramp, 0., 1.), np.clip((last-step)/exit_ramp, 0., 1.))
                    mix = mix*mix*(3.-2.*mix)
                    R, t, _ = self.fk(reference[step,:7])
                    target = t + [0., -.008*mix, 0.]
                    left, right = [origin + axis*opening for (origin, axis), opening
                                   in zip(self.pad_frames, pregrasp)]
                    separation = R@(right-left)
                    axis = np.cross(separation, [0.,0.,1.])
                    span = np.linalg.norm(axis)
                    # Once the inner pad lands on cloth, lower the outer pad about that support.
                    settle = np.clip((step-begin+rate_scale)/(close-begin+rate_scale), 0., 1.)
                    settle = settle*settle*(3.-2.*settle)
                    tilt = Rotation.from_rotvec(axis/span * settle*mix*np.arctan2(self.layer_height, span))
                    tilted = tilt.as_matrix()@R
                    target += (R-tilted)@right
                    R = tilted
                    reference[step,:7] = self.ik(reference[step,:7].astype(float), R, target)
                if nominal_cache is not None:
                    nominal_cache["angles"] = reference[first:last+1, :7].copy()
            self.ctrl.targets[first:last+1, :7].copy_(reference[first:last+1, :7].astype(np.float32))
            air = np.arange(first, close)
            mix = np.clip((air-first)/entry_ramp, 0., 1.)
            mix = (mix*mix*(3.-2.*mix))[:, None]
            original = reference[air, 7:]
            self.ctrl.targets[first:close, 7:].copy_((original + mix*(pregrasp-original)).astype(np.float32))
        yield begin - 1 - read_status()['completed']
        if self.feedback is not None and shared_policy:
            self.supports()
        record = run.records[self.world]
        current_pose = record.poses[begin-1, 7].numpy()
        dt = self.sim.dt
        phase = close
        trim = np.zeros(2)
        status = read_status()
        ready = False
        poses = {} if nominal_cache is None else nominal_cache
        for frame in range(begin, min(last, end)+1):
            if status['error']:
                break
            nominal = reference[frame]
            if frame not in poses:
                poses[frame] = self.fk(nominal[:7])
            R, t, _ = poses[frame]
            previous = current_pose[:3]
            if frame-1 not in poses:
                poses[frame-1] = self.fk(reference[frame-1, :7])[:2]
            xy_error = poses[frame-1][1][:2] - previous[:2]
            centers = np.array([record.positions[frame-1, ids[0]:ids[-1]+1].numpy().mean(0) for ids in self.pads])
            separation = centers[0, :2]-centers[1, :2]
            span = np.linalg.norm(separation)
            axis = np.array([separation[1], -separation[0], 0.])/span
            measured_roll = Rotation.from_matrix(current_pose[3:].reshape(3,3).T @ R.T).as_rotvec() @ axis
            height_error = current_pose[2] - t[2]
            if frame <= lift:
                trim = np.clip(trim + dt*np.clip(5*xy_error, -.03, .03), -.018, .018)
                if frame > close:
                    phase = min(closed, phase+1)
            release = np.clip((frame-lift)/exit_ramp, 0., 1.)
            blend = 1.-release*release*(3.-2.*release)
            if shared_policy and self.feedback is not None:
                R, t = self.feedback.correct(frame, R, t, nominal[7:], self.reactions, dt)
            command = nominal.copy()
            desired = t + blend*np.r_[trim,0.]
            if frame <= lift and not shared_policy:
                fraction = (reference[phase, 7:]-reference[closed, 7:])/(reference[close, 7:]-reference[closed, 7:])
                command[7:] = reference[closed, 7:] + fraction*(pregrasp-reference[closed, 7:])
            if pending_ik is None:
                command[:7] = self.ik(nominal[:7].astype(float), R, desired, initial=poses[frame])
                self.ctrl.targets[frame].copy_(command.astype(np.float32))
            else:
                pending_ik.append((self, frame, command, R, desired, poses[frame]))
            yield 1
            status = read_status()
            if status['error']:
                break
            if self.feedback is None and self.sim.worlds[self.world].model.contact.reference_area == 0:
                values = record.reactions[frame, 8:10].numpy().astype(float)
                direct = values[:, 4]
                load, right_force = values[:, 3] + direct, values[1, :3]
            else:
                load, direct, right_force = self.supports()
            current_pose = record.poses[frame, 7].numpy()
            position = current_pose[:3]
            self.samples.append([fold, frame, phase, *load, *(position[:2]-t[:2]), height_error, measured_roll, *direct, *right_force])
            if frame == lift:
                ready = phase == closed
                if not ready:
                    break
        if shared_policy and self.feedback is not None:
            np.savetxt(self.out/"feedback.csv", self.feedback.history, delimiter=",")
        fields = 'fold frame closure_phase left_N right_N x_error_m y_error_m previous_wrist_height_error_m previous_wrist_tilt_rad left_table_N right_table_N right_Fx_N right_Fy_N right_Fz_N'.split()
        np.savetxt(self.out/'supported-grasp.csv', self.samples, delimiter=',', header=','.join(fields), comments='')
        summary_path = self.out/'supported-grasp.json'
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        window = np.asarray([s for s in self.samples if s[0] == fold and close < s[1] <= lift])
        self.ready_to_lift = bool(ready)
        summary[str(fold)] = dict(closure_complete=phase==closed,
            left_table_and_right_supported_frames=int(((window[:,9]>0)&(window[:,4]>0)).sum()) if len(window) else 0,
            closure_phase=phase, required_phase=closed, device_status=status,
            frames=len(window), both_positive_frames=int((window[:,3:5].min(axis=1)>0).sum()) if len(window) else 0,
            max_horizontal_error_mm=float(1000*np.linalg.norm(window[:,5:7],axis=1).max()) if len(window) else None)
        summary_path.write_text(json.dumps(summary, indent=2))
        if status['completed'] == lift and not ready:
            return status
        if not status['error'] and status['completed'] < end:
            yield end-status['completed']
        return read_status()
