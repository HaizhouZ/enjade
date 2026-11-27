"""Experimental left-finger table-normal admittance on the recorded Franka grasp."""
import json
import numpy as np
from scipy.spatial.transform import Rotation


class TableForce:
    def __init__(self, model, sim, controller, force, out, effort, *, roll=False, right_support=None):
        self.sim, self.ctrl, self.force, self.out = sim, controller, force, out
        def rot(quat):
            return Rotation.from_quat(np.roll(quat,-1)).as_matrix()
        self.base = (rot(model.bodies[0].quaternion),model.bodies[0].translation)
        self.arm = [(rot(j.parent_quaternion),rot(j.child_quaternion).T,
                     j.parent_position,j.child_position) for j in model.joints[:7]]
        self.finger = np.flatnonzero(np.asarray(model.data.vertex_body)==8)
        self.trace = []
        self.wrench = None
        self.effort = effort
        self.max_command_error = 0.
        self.plane = sim.solvers[0].plane.data
        self.metadata = dict(mode="effort" if effort else "admittance",setpoint_N=force, gripper_preload_N=0, gain_m_per_Ns=.006,
                             max_vertical_speed_m_s=.04, max_offset_m=.015, effort_integral_gain_per_s=8., max_press_N=80.)

        self.right_support = right_support
        self.roll = roll
        if roll:
            self.roll_trace = []
            self.owner = np.asarray(model.data.vertex_body)
            self.roll_limit = np.deg2rad(10.)
            self.roll_gain = .006/.05
            self.roll_rate_limit = .04/.05
            joint = model.joints[8]
            right = np.flatnonzero(np.asarray(model.data.vertex_body)==9)
            corners = np.array([1972,1974,1976,1978])-right[0]
            sole_center = model.bodies[9].points[corners].mean(0)
            U = rot(joint.parent_quaternion)
            self.right_center = joint.parent_position + U@rot(joint.child_quaternion).T@(sole_center-joint.child_position)
            self.right_axis = U[:,2]
            self.metadata = dict(mode="world_x_roll_admittance",setpoint_N=force,gripper_preload_N=0,
                                 angular_gain_rad_per_Ns=self.roll_gain, angular_rate_limit_rad_s=self.roll_rate_limit,
                                 angular_limit_rad=self.roll_limit,right_support_target_N=right_support)

    def fk(self, angles):
        R, t = self.base
        origins, axes = [], []
        for angle,(parent,child,p,c) in zip(angles,self.arm):
            t = t+R@p
            joint = R@parent
            origins.append(t)
            axes.append(joint[:,2])
            R = joint@Rotation.from_rotvec([0,0,angle]).as_matrix()@child
            t = t-R@c
        jac = np.column_stack((np.cross(axes,t-origins),axes)).T
        return R,t,jac

    def target(self, nominal, offset):
        if offset==0:
            return nominal
        desired_R, desired, _ = self.fk(nominal)
        desired = desired+np.array([0,0,offset])
        return self.ik(nominal, desired_R, desired)

    def ik(self, nominal, desired_R, desired):
        angles = nominal.copy()
        for _ in range(8):
            R,t,J = self.fk(angles)
            error = np.r_[desired-t,Rotation.from_matrix(desired_R@R.T).as_rotvec()]
            if np.max(np.abs(error))<1e-9:
                commanded = angles.astype(np.float32)
                Rc,tc,_=self.fk(commanded)
                self.max_command_error=max(self.max_command_error,float(np.linalg.norm(desired-tc)))
                return commanded
            angles += np.linalg.lstsq(J,error,rcond=None)[0]
        raise ValueError('Hand IK failed to reach the requested pose')

    def load(self):
        sl=slice(self.finger[0],self.finger[-1]+1)
        active=self.plane.active[0,sl,0].numpy()!=0
        return float(self.plane.state[0,sl,2,0].numpy()[active].clip(min=0).sum(dtype=float))

    def right_load(self):
        sl = slice(1947,1979)
        active = self.plane.active[0,sl,0].numpy()!=0
        table = self.plane.state[0,sl,2,0].numpy()[active].clip(min=0).sum(dtype=float)
        # Logging may reduce FP32 loads in different orders. A feedback signal
        # changes future commands, so sum the active physical rows reproducibly.
        h = self.sim.solvers[0].contact.history
        count = int(h.control[0,1].item())
        slots = h.rows[0,:count].numpy()
        slots = slots[slots>=0]
        ids = h.ids[0].numpy()[:,slots].T
        weights = h.weights[0].numpy()[:,slots].T.astype(float)
        owners = self.owner[ids.clip(min=0)]
        valid = (ids>=0)&(weights!=0)
        selected = (valid&(owners<0)).any(1)&(valid&(owners==9)).any(1)
        weight = (weights[selected]*valid[selected]*(owners[selected]==9)).sum(1)
        state = h.state[0].numpy()[slots[selected]].astype(float)
        pressure = (state[:,:3]*state[:,4:7]).sum(1).clip(min=0)
        cloth = np.sort(weight*pressure*state[:,6]).sum()
        return max(0.,cloth) + table

    def apply_effort(self,run,frame,press,blend):
        # Cancel the nominal arm spring along a pure vertical hand translation.
        # Keep the recorded xy/orientation commands, native damping and gravity effort.
        rec=run.records[0]
        angles=rec.joint_states[frame-1].numpy()[:7,0]
        _,_,J=self.fk(angles)
        pose=rec.poses[frame-1].numpy()
        pad=rec.positions[frame-1,1939:1947].numpy()
        lever=pad[[1,5]].mean(0)-pose[7,:3]
        lip_gradient=J[2]+np.cross(J[3:].T,lever)[:,2]
        vertical=np.linalg.lstsq(J,[0.,0.,1.,0.,0.,0.],rcond=None)[0]
        assert abs(lip_gradient@vertical-1)<1e-7
        control=self.sim.worlds[0].joint_control
        def drive():
            arm=control[:7].numpy()
            spring=arm[:,3]*(arm[:,0]-angles)
            effort=arm[:,2]-blend*lip_gradient*(press+vertical@spring)
            if self.wrench is not None:
                self.wrench.command(frame, press, blend, vertical, lip_gradient, arm.copy(), angles, effort)
            control[:7,2].copy_(effort.astype(np.float32))
        original=run.controller
        try:
            run.controller=(*original,drive) if self.force else original
            if self.wrench is None:
                run._frame()
            else:
                self.wrench.observe_frame(run,frame)
        finally:
            run.controller=original
        if not run.result()['error']:
            run.state[1:2].fill_(frame)

    def segment(self, run, reference, fold, end):
        begin,lift=(90,180) if fold==1 else (744,840)
        run.launch(begin-1-run.result()['completed'])
        status = run.result()
        offset=0.
        integral=0.
        press=0.
        angle=0.
        support_offset=0.
        right_force=self.right_load() if self.right_support else 0.
        for frame in range(begin,min(end,lift+16)+1):
            if status['error']:break
            load=self.load()
            if self.roll:
                R,t,_ = self.fk(reference[frame,:7])
                if frame<=lift:
                    last = run.records[0].positions[frame-1,1939:1979].numpy()
                    arm_y = last[[1,5],1].mean()-last[[33,35,37,39],1].mean()
                    speed = np.clip(np.sign(arm_y)*self.roll_gain*(load-self.force),
                                    -self.roll_rate_limit,self.roll_rate_limit)
                    if self.force:
                        angle = np.clip(angle+self.sim.dt*speed,-self.roll_limit,self.roll_limit)
                    if self.right_support:
                        dz = self.sim.dt*np.clip(.006*(right_force-self.right_support),-.04,.04)
                        support_offset = np.clip(support_offset+dz,-.015,.015)
                    release_offset = support_offset
                    release_angle = angle
                else:
                    phase=(frame-lift)/16
                    angle=release_angle*(1-phase*phase*(3-2*phase))
                    support_offset=release_offset*(1-phase*phase*(3-2*phase))
                tilted = Rotation.from_rotvec([angle,0,0]).as_matrix()@R
                pivot = self.right_center+self.right_axis*reference[frame,8]
                offset = ((R-tilted)@pivot)[2]+support_offset
                target = t + [0,0,offset]
                if angle or support_offset:
                    self.ctrl.targets[frame,:7].copy_(self.ik(reference[frame,:7].astype(float),tilted,target))
            elif self.effort:
                if frame<=lift:
                    integral=np.clip(integral+8*self.sim.dt*(self.force-load),-self.force,80-self.force)
                    press=self.force+integral
                    blend=min(1.,(frame-begin+1)/6)
                else:
                    phase=(frame-lift)/16
                    blend=1-phase*phase*(3-2*phase)
                self.apply_effort(run,frame,press,blend)
            elif frame<=lift:
                speed=np.clip(.006*(load-self.force),-.04,.04)
                if self.force:
                    offset=np.clip(offset+self.sim.dt*speed,-.015,.015)
                release_offset=offset
            else:
                phase=(frame-lift)/16
                offset=release_offset*(1-phase*phase*(3-2*phase))
            if not self.effort and not self.roll and self.force:
                self.ctrl.targets[frame,:7].copy_(self.target(reference[frame,:7],offset))
            if not self.effort:
                if self.wrench is not None and self.roll and frame<=144 and fold==1:
                    self.wrench.observe_motion(run,frame)
                    if not run.result()['error']:
                        run.state[1:2].fill_(frame)
                else:
                    run.launch(1)
            status=run.result()
            if status['error']:break
            xyz=run.records[0].positions[frame].numpy()
            if self.roll:
                rec=run.records[0]
                pose=rec.poses[frame,7].numpy()
                actual_roll=Rotation.from_matrix(pose[3:].reshape(3,3).T@R.T).as_rotvec()[0]
                plane=self.plane.state[0,1915:1947,2,0].numpy()
                active=self.plane.active[0,1915:1947,0].numpy()!=0
                right_force = self.right_load()
                self.roll_trace.append(dict(frame=frame,command_rad=angle,actual_rad=actual_roll,
                    support_offset_m=support_offset,right_support_N=right_force,
                    xy_error_m=pose[:2]-t[:2],finger_plane_N=np.where(active,plane,0),
                    right_z_m=xyz[[1972,1974,1976,1978],2],mesh_normal_load_N=rec.body_loads[frame,8:10].numpy()))
            # The leading edge connects these two material corners of the left pad.
            self.trace.append([fold,frame,load,self.load(),offset,*xyz[[1940,1944],2],press])
        if not status['error'] and status['completed']<end:
            run.launch(end-status['completed'])
            status=run.result()
        if self.roll and self.roll_trace:
            np.savez_compressed(self.out/'roll.npz',**{k:np.stack([r[k] for r in self.roll_trace]) for k in self.roll_trace[0]})
        if self.wrench is not None:
            self.wrench.save()
        record=run.records[0]
        f=status['completed']
        np.savez_compressed(self.out/'closure.npz', trace=np.asarray(self.trace),
            # Include six neighboring cloth strips through the full closing window.
            cloth=record.positions[:min(f,196)+1,:246].numpy(),
            left_pad=record.positions[:min(f,196)+1,1939:1947].numpy(),
            positions=record.positions[f].numpy(),pose=record.poses[f].numpy(),
            commands=record.controls[1:f+1].numpy())
        (self.out/'table-force.json').write_text(json.dumps(dict(**self.metadata,status=status,
            max_ik_position_error_m=self.max_command_error)))
        return status
