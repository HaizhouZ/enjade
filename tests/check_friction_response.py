"""Physical friction response and full world-space curvature at arbitrary normals."""
from pathlib import Path
import sys

import cutlass
from cutlass import cute
from cuda.bindings import driver as cuda
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fb_reference import reference
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.response import projected_force, project_recovered_force


@cute.kernel
def _response(form: cutlass.Constexpr, inputs: cute.Tensor, out: cute.Tensor):
    i = cute.arch.block_idx()[0] * 32 + cute.arch.thread_idx()[0]
    if i < cute.size(inputs,mode=[0]):
        normal = cute.make_rmem_tensor(3, cutlass.Float32)
        slip = cute.make_rmem_tensor(3, cutlass.Float32)
        history = cute.make_rmem_tensor(3, cutlass.Float32)
        force = cute.make_rmem_tensor(3, cutlass.Float32)
        tangent = cute.make_rmem_tensor(2, cutlass.Float32)
        stiffness = cute.make_rmem_tensor((3,3), cutlass.Float32)
        for j in cutlass.range_constexpr(3):
            normal[j], slip[j], history[j] = inputs[i,j], inputs[i,3+j], inputs[i,6+j]
        tangent[0],tangent[1] = inputs[i,11],inputs[i,12]
        projected_force(normal,slip,history,-inputs[i,9],inputs[i,13],force,
                        form,inputs[i,10],tangent,stiffness)
        for j in cutlass.range_constexpr(3):
            out[i,j] = force[j]
            for k in cutlass.range_constexpr(3):
                out[i,3+3*j+k] = stiffness[j,k]
                force[j] -= stiffness[j,k]*inputs[i,14+k]
        project_recovered_force(normal,inputs[i,13],force)
        for j in cutlass.range_constexpr(3):
            out[i,12+j] = force[j]


@cute.jit
def _launch(form: cutlass.Constexpr, inputs: cute.Tensor, out: cute.Tensor, stream: cuda.CUstream):
    _response(form,inputs,out).launch(grid=(cute.ceil_div(cute.size(inputs,mode=[0]),32),1,1),
                                      block=(32,1,1),stream=stream)


def main():
    from check_shared_contact_response import cone
    rng = np.random.default_rng(120)
    x = rng.normal(size=(128,17)).astype("float32")
    x[:,:3] /= np.linalg.norm(x[:,:3],axis=1)[:,None]
    x[:,3:6] *= .001
    x[:,6:9] += 2*x[:,:3]
    x[:,9] *= .001
    x[:,10:13] = np.exp(rng.uniform(-5,-2,size=(len(x),3)))
    x[:,13] = rng.uniform(0,1,len(x))
    x[::4,13] = 0
    x[:,14:] *= .0001
    inputs = gpu.tensor(x)
    out = gpu.empty((len(x),15))
    stream = cuda.CUstream(gpu.current_stream().cuda_stream)
    for form in (1,2):
        args = inputs.as_cute(1),out.as_cute(1),stream
        cute.compile(_launch,form,*args)(*args)
        actual = out.numpy()
        for row,result in zip(x.astype(float),actual):
            n = row[:3]
            axis = np.eye(3)[np.argmin(abs(n))]
            t = np.cross(n,axis)
            t /= np.linalg.norm(t)
            frame = np.array([n,t,np.cross(n,t)])
            gap = frame @ row[3:6]
            gap[0] = row[9]
            f,k,*_ = reference(gap,row[10:13],frame@row[6:9],row[13],fb=form==2)
            force,stiffness = frame.T@f,frame.T@np.diag(k)@frame
            recovered = cone(force-stiffness@row[14:],n,row[13])
            np.testing.assert_allclose(result[:3],force,rtol=5e-5,atol=1e-5)
            np.testing.assert_allclose(result[3:12].reshape(3,3),stiffness,rtol=5e-5,atol=.0005)
            np.testing.assert_allclose(result[12:],recovered,rtol=5e-5,atol=1e-5)
        print(f"PASS form {form}, {len(x)} arbitrary contact frames and projected recovery")


if __name__ == "__main__":
    main()
