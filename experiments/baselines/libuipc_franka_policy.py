"""Existing tilted first-grasp policy, extracted without simulation code."""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R

def pinch_across_hem(ctrl, nominal):
    """Keep the outer jaw beside the hem and pinch before the crease relaxes."""
    offset = np.array([0., .003, -.001])
    for frame in range(25, 197):
        blend = min(np.clip((frame-25)/32., 0., 1.), np.clip((196-frame)/16., 0., 1.))
        rotation, position, _ = ctrl.fk(nominal[frame, :7])
        target = position + blend*blend*(3.-2.*blend)*offset
        nominal[frame, :7] = ctrl.ik(nominal[frame, :7].astype(float), rotation, target)

    # Traverse the last 20 samples in five frames, then hold the original target.
    start, closed = 124, 144
    samples = start + 4*np.arange(1, closed-start+1)
    nominal[start+1:closed+1, 8] = nominal[np.minimum(samples, closed), 8]


def gather_along_hem(ctrl, nominal, pad_frames, stiffness):
    """Close along the free hem, then turn the wrist back during transfer."""
    first, close, lift, end_turn = 25, 96, 180, 360
    opening = max(nominal[close, 7:])
    rotation, position, _ = ctrl.fk(nominal[close, :7])
    open_center = np.mean([p + axis * opening for p, axis in pad_frames], axis=0)
    shift = np.array([.220, -.176]) - (position + rotation @ open_center)[:2]
    nominal[first:lift+1, 7] = nominal[first:lift+1, 8]

    for frame in range(first, end_turn + 1):
        blend = min(np.clip((frame-first)/32., 0., 1.),
                    np.clip((end_turn-frame)/(end_turn-lift), 0., 1.))
        blend = blend*blend*(3.-2.*blend)
        rotation, position, jacobian = ctrl.fk(nominal[frame, :7])
        center = np.mean([p + axis*nominal[frame, joint]
                          for joint, (p, axis) in enumerate(pad_frames, 7)], axis=0)
        rotated = R.from_rotvec([0., 0., blend*np.pi/2]).as_matrix() @ rotation
        jz = jacobian[2] + np.cross(jacobian[3:].T, rotation @ center)[:, 2]
        # Convert nominal 40 N vertical support into a wrist position offset.
        down = 40. * np.sum(jz*jz/stiffness) * np.clip((lift+16-frame)/16., 0., 1.)
        target = position + (rotation-rotated) @ center + blend*np.r_[shift, -down]
        nominal[frame, :7] = ctrl.ik(nominal[frame, :7].astype(float), rotated, target)


def build_policy(model, meta, cmd, tilt_scale=1.0, layer_height=0.0012, adaptive_tilt=False, along_hem=False, cross_hem=False):
    def rr(q): return R.from_quat(np.roll(q,-1))
    X=model["rest"][:1681]
    joints=meta['joints'];kp=np.array([j['kp'] for j in joints]); kd=np.array([j['kd'] for j in joints]); patch=(abs(X[:,0]-.22)<.016)&(abs(X[:,1]+.17525)<.02)
    # Same tilted position policy and live wrist-error correction as the first fold.
    sys.path.insert(0,str(Path('experiments/contact/maximal_scalar').resolve()))
    from supported_grasp import TiltedGrasp
    ctrl=TiltedGrasp.__new__(TiltedGrasp);ctrl.max_command_error=0
    ctrl.base=(rr(meta['bodies'][0]['quaternion']).as_matrix(),np.array(meta['bodies'][0]['translation']))
    ctrl.arm=[(rr(j['parent_quaternion']).as_matrix(),rr(j['child_quaternion']).as_matrix().T,np.array(j['parent_position']),np.array(j['child_position'])) for j in joints[:7]]
    pre=np.array([cmd[144,7],cmd[96,8]])
    pads=[]
    pad_frames=[]
    for i,edge in [(8,[1942,1946]),(9,[1974,1978])]:
     j=joints[i-1];verts=np.flatnonzero(model['vertex_body']==i)
     p=np.array(meta['bodies'][i]['points'])[edge-verts[0]].mean(axis=0)
     P=rr(j['parent_quaternion']).as_matrix();C=rr(j['child_quaternion']).as_matrix()
     pad_frames.append((j['parent_position']+P@C.T@(p-j['child_position']),P[:,2]))
     pads.append(j['parent_position']+P@C.T@(p-j['child_position'])+P[:,2]*pre[i-8])
    nom=cmd.copy();trim=np.zeros(2);layer=layer_height
    for f in range(25,197):
     mix=min(np.clip((f-25)/32,0,1),np.clip((196-f)/16,0,1)); mix=mix*mix*(3-2*mix)
     rot,pos,_=ctrl.fk(nom[f,:7]);axis=np.cross(rot@(pads[1]-pads[0]),[0,0,1]);span=np.linalg.norm(axis)
     v=np.clip((f-88)/8,0,1);v=v*v*(3-2*v)
     tilted=R.from_rotvec(axis/span*v*mix*tilt_scale*np.arctan2(layer,span)).as_matrix()@rot
     nom[f,:7]=ctrl.ik(nom[f,:7].astype(float),tilted,pos+np.array([0,-.008*mix,0])+(rot-tilted)@pads[1])
     if f<96: nom[f,7:]+=mix*(pre-nom[f,7:])
     elif f<=180: nom[f,7:]=cmd[144,7:]+(cmd[min(f,144),7:]-cmd[144,7:])/(cmd[96,7:]-cmd[144,7:])*(pre-cmd[144,7:])
    if adaptive_tilt:
        from scipy.optimize import brentq
        _, original_nom = build_policy(model, meta, cmd, tilt_scale=tilt_scale)
        # Match sole-height difference at the CURRENT commanded opening.
        # Keep the original right-sole target as the downward reference.
        for f in range(25,197):
            mix=min(np.clip((f-25)/32,0,1),np.clip((196-f)/16,0,1));mix=mix*mix*(3-2*mix)
            settle=np.clip((f-88)/8,0,1);settle=settle*settle*(3-2*settle)
            rot,pos,_=ctrl.fk(cmd[f,:7])
            soles=[]
            for i in (8,9):
                j=joints[i-1];P=rr(j['parent_quaternion']).as_matrix();C=rr(j['child_quaternion']).as_matrix()
                pts=np.asarray(meta['bodies'][i]['points'])
                soles.append((pts-j['child_position'])@(P@C.T).T+j['parent_position']+P[:,2]*nom[f,i-1])
            separation=rot@(soles[1].mean(0)-soles[0].mean(0));axis=np.cross(separation,[0,0,1]);axis/=np.linalg.norm(axis)
            def rotated(t):return R.from_rotvec(axis*t).as_matrix()@rot
            def difference(t):
                Q=rotated(t)
                return (soles[1]@Q.T)[:,2].min()-(soles[0]@Q.T)[:,2].min()-layer_height*settle*mix
            angle=brentq(difference,-.35,.35)
            Q=rotated(angle)
            pivot=soles[1][np.argmin((soles[1]@rot.T)[:,2])]
            target=pos+np.array([0,-.008*mix,0])+(rot-Q)@pivot
            # Preserve the original controller's actual right-sole height,
            # not the height of a newly selected pivot vertex.
            original_R,original_pos,_=ctrl.fk(original_nom[f,:7])
            desired_right_z=(soles[1]@original_R.T+original_pos)[:,2].min()
            target[2]+=desired_right_z-(soles[1]@Q.T+target)[:,2].min()
            nom[f,:7]=ctrl.ik(cmd[f,:7].astype(float),Q,target)
    if cross_hem:
        pinch_across_hem(ctrl, nom)
    if along_hem:
        gather_along_hem(ctrl, nom, pad_frames, kp[:7])
    return ctrl, nom


class LoadFeedback:
    """Adjust the two support heights from the previous step's vertical reactions."""

    def __init__(self, model, meta):
        self.soles = []
        for body in (8, 9):
            joint = meta["joints"][body-1]
            parent = R.from_quat(np.roll(joint["parent_quaternion"], -1)).as_matrix()
            child = R.from_quat(np.roll(joint["child_quaternion"], -1)).as_matrix()
            points = np.asarray(meta["bodies"][body]["points"])
            local = (points-joint["child_position"]) @ child @ parent.T + joint["parent_position"]
            self.soles.append((local, parent[:, 2]))
        self.offset = np.zeros(2)
        self.filtered = None
        self.history = []

    def correct(self, frame, rotation, position, opening, reaction, dt):
        load = np.maximum(reaction, 0.)
        self.filtered = load if self.filtered is None else .7*self.filtered + .3*load
        if frame <= 144:
            velocity = np.clip(.0006*(self.filtered-30.), -.018, .018)
            self.offset = np.clip(self.offset + dt*velocity, -.003, .003)
        release = np.clip((frame-180)/16., 0., 1.)
        dz = self.offset * (1.-release**2*(3.-2.*release))
        points = []
        for (local, axis), distance in zip(self.soles, opening):
            world = (local+axis*distance) @ rotation.T
            points.append(world[world[:, 2] < world[:, 2].min()+.002].mean(axis=0))
        left, right = points
        axis = np.cross(right-left, [0., 0., 1.])
        span = np.linalg.norm(axis)
        angle = np.arctan2(dz[1]-dz[0], span)
        turn = R.from_rotvec(angle*axis/span).as_matrix()
        pivot = .5*(left+right)
        self.history.append([frame, *reaction, *dz, angle])
        return turn @ rotation, position + pivot - turn @ pivot + [0., 0., dz.mean()]
