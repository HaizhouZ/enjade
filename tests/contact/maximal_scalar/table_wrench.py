"""Read-only wrench diagnostics on the direct-effort Franka replay."""
from copy import copy
import numpy as np
from vertex_lab.common import runtime as gpu


def wrench(pose, generalized, origin):
    force = generalized[..., :3]
    columns = pose[..., 3:].reshape(*pose.shape[:-1],3,3)
    moments = generalized[..., 3:].reshape(columns.shape)
    torque = np.cross(pose[..., :3]-origin, force) + np.cross(columns,moments).sum(axis=-2)
    return np.concatenate([force, torque],axis=-1)


class WrenchTrace:
    def __init__(self, sim, model, out):
        self.s = sim.solvers[0]
        self.dt = sim.dt
        self.out = out
        self.owner = np.asarray(model.data.vertex_body)
        self.bodies = len(model.bodies)
        self.ns = model.soft_vertex_count
        self.mass = np.array([b.mass for b in model.bodies])
        self.moment = np.stack([np.trace(b.inertia)*np.eye(3)/2-b.inertia for b in model.bodies])
        assert model.contact.reference_area == 0 and len(model.planes)==1
        self.commands = []
        self.samples = []
        self.motion = []
        self.responses = []
        # Evaluate the native joint forces at the recovered trial with the same
        # preceding multipliers. Direct every PREPARE output to private storage.
        self.probe = copy(self.s.joint)
        self.probe.data = copy(self.s.joint.data)
        for name in ('partial','response','cross'):
            setattr(self.probe.data,name,gpu.empty_like(getattr(self.s.joint.data,name)))
        self.probe.assembly = copy(self.s.joint.assembly)
        self.probe.assembly.diagnostic = gpu.zeros_like(self.s.joint.assembly.diagnostic)

    def command(self, frame, press, blend, vertical, lip_gradient, arm, angles, effort):
        self.commands.append(dict(frame=frame,press=press,blend=blend,vertical=vertical,
                                  lip_gradient=lip_gradient,original=arm,angles=angles,effort=effort))

    def contacts(self, xyz, pose, origin):
        h = self.s.contact.history
        n = int(self.s.integration.status[0,1].item())
        slots = h.rows[0,:n].numpy()
        slots = slots[slots>=0]
        # Only active rows contribute. Most FD rows need only vertex witnesses.
        ids = h.ids[0].numpy()[:,slots].T
        w = h.weights[0].numpy()[:,slots].T
        f = h.state[0].numpy()[slots,:3]
        embedded_data = h.data.shape[1] >= 32
        if embedded_data:
            data = h.data[0].numpy()[:,slots].T
        body = self.owner[ids.clip(min=0)]
        soft = ((body<0)&(ids>=0)&(w!=0)).any(1)
        result = np.zeros((3,self.bodies+1,6))
        for col in range(4):
            vertices = ids[:,col]
            valid = (vertices>=0)&(w[:,col]!=0)
            b = body[valid,col]
            p = xyz[vertices[valid]].copy()
            if embedded_data:
                embedded = (data[valid,16+col]>0)&(b>=0)
                material = data[valid,20+3*col:23+3*col][embedded]
                bp=pose[b[embedded]]
                p[embedded]=bp[:,:3]+np.einsum('nij,ni->nj',bp[:,3:].reshape(-1,3,3),material)
            force = f[valid]*w[valid,col,None]
            np.add.at(result,(1-soft[valid].astype(int),b),
                      np.column_stack([force,np.cross(p-origin,force)]))
        plane=self.s.plane.data
        valid=plane.active[0].numpy()[:,0]!=0
        force=plane.state[0].numpy()[valid,:3,0].astype(float)
        np.add.at(result[2],self.owner[valid],np.column_stack([force,np.cross(xyz[valid]-origin,force)]))
        return result

    def observe_frame(self,run,frame):
        s=self.s
        dual,accept=s.joint.dual,s.accept
        outer=0
        def inspect_joint():
            self.probe.prepare()
            dual()
        def inspect_contact(reset):
            nonlocal outer
            if not reset:
                outer+=1
                r=s.joint.rigid
                pose=r.trial[0].numpy().astype(float)
                xyz=s.integration.trial[0].numpy().astype(float)
                origin=xyz[[1940,1944]].mean(0)
                inputs=self.probe.data.partial[0].numpy()[:,:12].astype(float)
                parents=s.joint.data.ids.numpy()[:,:2].reshape(-1)
                joint=wrench(pose[parents],inputs,origin)
                response=self.probe.data.response[0].numpy()[:,-1]
                delta=(r.inertia[0].numpy()-pose)/self.dt**2
                delta[:,:3]*=self.mass[:,None]
                delta[:,3:]=np.einsum('bij,bjk->bik',self.moment,delta[:,3:].reshape(-1,3,3)).reshape(-1,9)
                sample=dict(frame=frame,outer=outer,tip=origin,joint=joint,drive=response,
                            inertia=wrench(pose,delta,origin),contact=self.contacts(xyz,pose,origin))
                self.samples.append(sample)
            accept(reset)
        s.joint.dual,s.accept=inspect_joint,inspect_contact
        try:
            run._frame()
        finally:
            s.joint.dual,s.accept=dual,accept
        assert outer==5 and not self.probe.assembly.diagnostic.numpy().any()

    def observe_motion(self,run,frame):
        s=self.s
        rigid=s.joint.rigid
        solve,accept=s.pcg.solve,s.accept
        stages=[]
        direction=None
        start=None

        def read_solve():
            nonlocal direction,start
            start=rigid.trial[0,7,:3].numpy()
            solve()
            direction=s.assembly.data.body_direction[0,7,:3].numpy()
            if frame in (97,102,105,110,143,144):
                from palm_response import horizontal_response
                self.responses.append([frame,len(stages),*horizontal_response(s,self.owner)])

        def read_accept(reset):
            before=rigid.anchor[0,7,:3].numpy()
            trial=rigid.trial[0,7,:3].numpy()
            pose=rigid.trial[0].numpy()
            accept(reset)
            stages.append(dict(frame=frame,stage=len(stages),before=before,trial=trial,
                               accepted=rigid.anchor[0,7,:3].numpy(),pose=pose,
                               solve_start=before if reset else start,
                               raw_direction=trial-before if reset else direction))

        s.pcg.solve,s.accept=read_solve,read_accept
        try:
            self.observe_frame(run,frame)
        finally:
            s.pcg.solve,s.accept=solve,accept
        assert len(stages)==6
        self.motion.extend(stages)

    def save(self):
        fields={name:np.stack([r[name] for r in self.samples]) for name in self.samples[0]}
        if self.commands:
            fields.update({'cmd_'+name:np.stack([r[name] for r in self.commands]) for name in self.commands[0]})
        if self.responses:
            fields['horizontal_response']=np.asarray(self.responses)
        if self.motion:
            fields.update({'motion_'+k:np.stack([r[k] for r in self.motion]) for k in self.motion[0]})
        np.savez_compressed(self.out/'wrenches.npz',**fields)
