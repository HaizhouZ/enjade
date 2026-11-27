"""Application-level second-fold feedback; writes only joint reference rows."""
from dataclasses import asdict, dataclass
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from vertex_lab.model.body_model import rotation


@dataclass(frozen=True)
class Settings:
    start_frame: int = 600
    open_target: float = .025
    closed_target: float = .0003
    pad_depth: float = .041
    pad_half_width: float = .00875
    pad_base: float = .036
    pad_tip: float = .0545
    tip_margin: float = .003
    entry_contact_margin: float = 0.
    hand_tolerance: float = .0025
    coverage_vertices: int = 3
    close_aperture_limit: float = .012
    stable_frames: int = 6
    approach_speed: float = .25
    descend_speed: float = .12
    finger_speed: float = .05
    hand_integral_gain: float = 2.0
    hand_integral_limit: float = .010
    transfer_seconds: float = 2.0
    state_timeout_s: float = 4.0


class SecondFoldController:
    def __init__(self, model, meta, reference, dt, *, settings=None):
        self.model, self.dt = model, dt
        self.settings = Settings() if settings is None else settings
        self.patch_ids = np.array(meta['second_fold']['moving_vertex_ids'])
        self.selection = None
        self.aim_offset = np.zeros(3)
        self.receiving_ids = np.array(meta['second_fold']['receiving_vertex_ids'])
        self.angles = reference[self.settings.start_frame, :7].astype(float).copy()
        self.opening = self.settings.open_target
        self.state = 'settle'
        self.events, self.observations = [], []
        self.last_patch = None
        self.stable = self.age = 0
        self.progress = 0.
        self.failure = None
        self.joint_data = [(j.parent, j.child, rotation(j.parent_quaternion),
                            rotation(j.child_quaternion).T, np.array(j.parent_position),
                            np.array(j.child_position)) for j in model.joints[:7]]
        self.base = (rotation(model.bodies[0].quaternion), np.array(model.bodies[0].translation))
        self.orientation, self.command = self.fk(self.angles)
        # Zero-opening pad center in the hand's COM frame. Finger local z is
        # depth toward the tip, not the hand COM coordinate.
        pads, all_points = [], []
        self.finger_frames = []
        for i in (8, 9):
            j = model.joints[i-1]
            rel = rotation(j.parent_quaternion) @ rotation(j.child_quaternion).T
            origin = np.array(j.parent_position) - rel @ np.array(j.child_position)
            self.finger_frames.append((rel,origin))
            pads.append(origin + rel @ np.array([0., 0., self.settings.pad_depth]))
            all_points.append(np.asarray(model.bodies[i].points) @ rel.T + origin)
        self.pad_offset = np.mean(pads, axis=0)
        self.lowest_offset = float((np.concatenate(all_points) @ self.orientation.T)[:,2].min())
        radius = model.contact.plane_radius
        self.ground_clearance = model.contact.radius if radius < 0 else radius
        self.bias = np.zeros(3)

    def fk(self, angles):
        poses = {0: self.base}
        for (parent, child, rp, rc, pp, pc), angle in zip(self.joint_data, angles):
            r, t = poses[parent]
            c, s = np.cos(angle), np.sin(angle)
            turn = np.array([[c,-s,0],[s,c,0],[0,0,1.]])
            child_r = r @ rp @ turn @ rc
            poses[child] = child_r, t + r @ pp - child_r @ pc
        return poses[7]

    def ik(self):
        def residual(a):
            r, p = self.fk(a)
            return np.r_[p-self.command-self.bias, .1*Rotation.from_matrix(self.orientation.T@r).as_rotvec()]
        fit = least_squares(residual, self.angles, max_nfev=20,
                            ftol=1e-9, xtol=1e-9, gtol=1e-9)
        self.angles = fit.x
        if np.linalg.norm(residual(fit.x)) > .0002:
            raise RuntimeError('State-controller IK target unreachable')
        return np.r_[self.angles, self.opening, self.opening].astype(np.float32)

    def observe(self, q, poses):
        patch = np.asarray(q)[self.patch_ids].astype(float)
        left, right = poses[8].astype(float), poses[9].astype(float)
        A = left[3:].reshape(3,3).T
        local = np.linalg.solve(A, (patch-left[:3]).T).T
        right_local = np.linalg.solve(A, right[:3]-left[:3])
        lo, hi = sorted([0., right_local[1]])
        s = self.settings
        covered = ((abs(local[:,0]) <= s.pad_half_width) &
                   (local[:,2] >= s.pad_base) & (local[:,2] <= s.pad_tip-s.tip_margin+s.entry_contact_margin) &
                   (local[:,1] >= lo-.0015) & (local[:,1] <= hi+.0015))
        speed = float(np.linalg.norm(patch-self.last_patch, axis=1).mean()/self.dt) if self.last_patch is not None else float('inf')
        self.last_patch = patch.copy()
        aperture=float(np.linalg.norm(right[:3]-left[:3]))
        return dict(patch=patch, center=patch.mean(0), local=local,
                    covered=int(covered.sum()), covered_ids=self.patch_ids[covered],
                    aperture=aperture,
                    speed=speed, hand=poses[7,:3].astype(float))

    def desired_grab(self, center):
        target = center - self.orientation @ self.pad_offset
        target[2] = max(target[2], self.ground_clearance-self.lowest_offset)
        return target

    def select_patch(self, q):
        rest=np.asarray(self.model.rest)[:self.model.soft_vertex_count]
        region_center=rest[self.patch_ids].mean(0)
        region=np.flatnonzero(np.linalg.norm(rest[:,:2]-region_center[:2],axis=1)<.038)
        points=np.asarray(q)[region].astype(float)
        rel,origin=self.finger_frames[0]
        world_axes=self.orientation@rel
        best=None
        for center in points:
            target=self.desired_grab(center)
            finger_origin=target+self.orientation@origin
            local=(points-finger_origin)@world_axes
            inside=((abs(local[:,0])<self.settings.pad_half_width-.002)&
                    (abs(local[:,1])<.018)&(local[:,2]>.038)&(local[:,2]<.0495))
            count=int(inside.sum())
            if count<3:continue
            span=np.ptp(local[inside][:,[0,2]],axis=0)
            score=count+float(np.minimum(span,.01).sum()*100)
            if best is None or score>best[0]:best=(score,center.copy(),region[inside],count)
        if best is None:
            raise RuntimeError('No cloth patch spans the interior of the finger pads')
        self.patch_ids=best[2]
        self.aim_offset=best[1]-np.asarray(q)[self.patch_ids].mean(0)
        self.last_patch=None
        self.selection=dict(candidate_region=region.tolist(),selected_ids=self.patch_ids.tolist(),
                            center_m=best[1].tolist(),predicted_covered=best[3],score=best[0])

    def move(self, target, speed):
        delta = target-self.command
        self.command += delta*min(1., speed*self.dt/max(np.linalg.norm(delta),1e-12))

    def transition(self, state, frame, obs):
        self.events.append(dict(frame=frame, time_s=frame*self.dt, previous=self.state,
                                state=state, covered=obs['covered'], aperture_m=obs['aperture'],
                                patch_center_m=obs['center'].tolist(), hand_m=obs['hand'].tolist()))
        print('STATE',frame,self.state,'->',state,'coverage',obs['covered'],flush=True)
        self.state, self.age, self.stable = state, 0, 0

    def gate(self, condition):
        self.stable = self.stable+1 if condition else 0
        return self.stable >= self.settings.stable_frames

    def step(self, frame, q, poses):
        o = self.observe(q, poses)
        s = self.settings
        self.age += 1
        error = float(np.linalg.norm(o['hand']-self.command))
        if self.state not in ('done','failed') and self.age*self.dt > s.state_timeout_s:
            self.failure = 'timeout in '+self.state
            self.transition('failed',frame,o)
        if self.state == 'settle':
            if self.gate(o['aperture']>.04 and o['speed']<.025):
                self.select_patch(q)
                self.transition('approach',frame,o)
        elif self.state == 'approach':
            target = self.desired_grab(o['center']+self.aim_offset); target[2] += .12
            self.move(target,s.approach_speed)
            if self.gate(np.linalg.norm(o['hand']-target)<s.hand_tolerance):
                self.transition('descend',frame,o)
        elif self.state == 'descend':
            target = self.desired_grab(o['center']+self.aim_offset)
            self.move(target,s.descend_speed)
            if self.gate(np.linalg.norm(o['hand']-target)<s.hand_tolerance and o['covered']>=s.coverage_vertices):
                self.transition('close',frame,o)
        elif self.state == 'close':
            self.opening = max(s.closed_target, self.opening-s.finger_speed*self.dt)
            if self.opening<=s.closed_target and o['aperture']<s.close_aperture_limit and o['covered']>=s.coverage_vertices:
                self.start = self.command.copy()
                self.destination = self.desired_grab(q[self.receiving_ids].mean(0))
                self.progress = 0.
                self.transition('transfer',frame,o)
        elif self.state == 'transfer':
            # Selected material may leave the pad while other cloth remains held.
            # Keep coverage as an observation, not a whole-grasp failure gate.
            self.progress=min(1.,self.age*self.dt/s.transfer_seconds)
            # Recorded fold timing: cubic angle, zero endpoint velocity.
            t=self.progress
            u=t*t*(3-2*t)
            theta=np.pi*u
            travel=self.destination-self.start
            self.command=self.start+(1-np.cos(theta))*travel/2
            self.command[2]+=.4*np.linalg.norm(travel[:2])*np.sin(theta)
            if self.progress>=1:
                self.transition('place',frame,o)
        elif self.state == 'place':
            # Transport already ends at the placement target. Wait for the hand,
            # not for cloth coordinates or coverage to converge while held.
            if self.gate(np.linalg.norm(o['hand']-self.destination)<s.hand_tolerance):
                self.transition('release',frame,o)
        elif self.state == 'release':
            self.opening=min(s.open_target,self.opening+s.finger_speed*self.dt)
            if self.gate(o['aperture']>.04 and self.opening==s.open_target):
                self.retreat=self.command+np.array([0,0,.12])
                self.transition('retreat',frame,o)
        elif self.state == 'retreat':
            self.move(self.retreat,.2)
            if self.gate(np.linalg.norm(o['hand']-self.retreat)<s.hand_tolerance):
                self.transition('done',frame,o)
        if self.state in ('transfer','place','release','retreat'):
            self.bias = np.clip(self.bias+s.hand_integral_gain*self.dt*(self.command-o['hand']),
                                -s.hand_integral_limit, s.hand_integral_limit)
        self.observations.append(dict(frame=frame,state=self.state,covered=o['covered'],
            aperture_m=o['aperture'],hand_error_m=error,patch_center_m=o['center'].tolist(),
            target_m=self.command.tolist(),tracking_bias_m=self.bias.tolist(),opening_target_m=self.opening,progress=self.progress))
        return self.ik()

    def export(self, out):
        (out/'state-controller.json').write_text(json.dumps(dict(settings=asdict(self.settings),
            state=self.state,failure=self.failure,selection=self.selection,events=self.events,observations=self.observations,
            patch_ids=self.patch_ids.tolist(),receiving_ids=self.receiving_ids.tolist()),indent=2))
