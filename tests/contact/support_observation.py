"""Read-only native contact support, queued on the simulation stream."""
import numpy as np
import warp as wp
from vertex_lab.common import runtime as gpu

def tensor_view(tensor, dtype):
    """Borrow a Tensor's allocation. The adapter retains its owning data object."""
    return wp.array(ptr=tensor.data_ptr(), shape=tuple(tensor.shape),
                    strides=tuple(s*tensor.element_size() for s in tensor.strides),
                    dtype=dtype, device='cuda:0', copy=False)


FIELDS=('normal_z_N','tangent_z_N','loaded_rows','soft_contact_z_N','rigid_contact_z_N','plane_contact_z_N')

@wp.kernel
def forces(status:wp.array(dtype=int),slots:wp.array(dtype=int),
           ids:wp.array2d(dtype=int),weights:wp.array2d(dtype=float),history:wp.array2d(dtype=float),
           body:wp.array(dtype=int),plane_active:wp.array2d(dtype=int),plane_state:wp.array3d(dtype=float),
           table:wp.array2d(dtype=float),target:int,capacity:int,vertices:int,outer:int,
           values:wp.array2d(dtype=float)):
    row=wp.tid();f=wp.vec3(0.0);normal=wp.vec3(0.0);weight=float(0.0);soft=bool(False)
    if row<capacity:
        if row>=status[1]:return
        slot=slots[row]
        if slot<0:return
        for k in range(4):
            v=ids[slot,k]
            if v>=0:
                if body[v]==target:weight+=weights[slot,4+k]
                if body[v]<0 and weights[slot,4+k]!=0.0:soft=True
        for k in range(3):f[k]=history[slot,k];normal[k]=history[slot,4+k]
    else:
        at=row-capacity;p=at//vertices;v=at%vertices
        if body[v]!=target or plane_active[p,v]==0:return
        weight=1.0
        for k in range(3):f[k]=plane_state[p,v,k];normal[k]=table[p,k]
    if weight==0.0:return
    fn=wp.dot(normal,f)
    channel=int(4)
    if soft:channel=3
    if row>=capacity:channel=5
    wp.atomic_add(values,outer,channel,weight*f[2])
    wp.atomic_add(values,outer,0,weight*fn*normal[2])
    wp.atomic_add(values,outer,1,weight*(f[2]-fn*normal[2]))
    if fn>0.0:wp.atomic_add(values,outer,2,1.0)


class SupportObservation:
    def __init__(self,solver,model,capacity=1000):
        self.solver=solver;self.outer=0
        self.values=wp.zeros((capacity,len(FIELDS)),device='cuda:0')
        h=solver.contact.history;p=solver.plane.data
        self.vertices=solver.integration.trial.shape[1];self.capacity=h.rows.shape[1]
        self.target=len(model.bodies)-1
        self.body=wp.array(model.data.vertex_body.numpy().astype(np.int32),device='cuda:0')
        self.inputs=[tensor_view(solver.integration.status[0],wp.int32),tensor_view(h.rows[0],wp.int32),
            tensor_view(solver.contact.inputs[0].view("int32"),wp.int32),tensor_view(solver.contact.inputs[0],wp.float32),tensor_view(h.state[0],wp.float32),
            self.body,tensor_view(p.active[:,:,0],wp.int32),tensor_view(p.state[:,:,:,0],wp.float32),tensor_view(p.table[0],wp.float32)]
        self.count=self.capacity+p.active.shape[0]*self.vertices
        self.stream=wp.Stream(device='cuda:0',cuda_stream=gpu.current_stream().cuda_stream)
        solver.dual_calls+=(self.after,)
        wp.load_module(module=__name__,device='cuda:0')
    def after(self):
        with wp.ScopedStream(self.stream):
            wp.launch(forces,self.count,inputs=[*self.inputs,self.target,self.capacity,self.vertices,self.outer,self.values])
        self.outer+=1
    def export(self,path):
        np.savez_compressed(path,values=self.values.numpy()[:self.outer],fields=np.asarray(FIELDS))

