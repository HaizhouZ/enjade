"""Compare the installed embedded-plane BSR blocks and forces to dense assembly."""
from pathlib import Path
import sys

import numpy as np
from cuda.bindings import driver as cuda

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "src"), str(root / "tests")]
from fb_reference import reference
from vertex_lab.aot.dispatch import programs
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field


def check(form):
    # Four geometric grid slots, two embedded samples and an independent FEM vertex.
    # Three grid rows are active. Row 2 is prescribed. The first sample repeats row 1.
    count, nodes = 7, 4
    header = np.zeros((1, 72), "int32")
    header[0, Field.particle_flags] = 65
    header[0, 65:] = [1, 1, 0, 0, 1, 1, 1]
    header[0, Field.contact_normal_form] = form
    header[0, Field.collision_thickness] = 3 * count
    header[0, Field.contact_area] = 4 * count
    header[0, Field.contact_area_enabled] = 1
    scalars = np.zeros((1, 5*count), "float32")
    areas = np.array([.5, 1.5, 2], "float32")
    scalars[0, -3:] = areas
    q = np.zeros((1,count,3), "float32")
    q[0,4:] = [[.0002, .0003, -.001], [-.0003, .0001, -.0005], [.0001,-.0002,-.0008]]
    mapped = np.array([[0,1,1,2], [1,2,-1,-1]], "int32")
    weights = np.array([[.25,.2,.3,.25], [.4,.6,0,0]], "float32")
    jacobian = np.array([[.25,.5,0,0],[0,.4,0,0],[0,0,0,1.]])
    table = np.zeros((1,1,22), "float32")
    table[0,0,[2,8]] = [1,.5]
    history = np.zeros((1,count,4,1), "float32")
    history[0,:,0,0], history[0,:,2,0] = .1, 2.
    scales = np.array([.002,.003,.004], "float32")
    tangent = np.zeros((1,count,2,1), "float32")
    tangent[0,:,:,0] = scales[1:]
    rows = np.zeros(4*nodes+1, "int32")
    rows[0:-1:4] = np.arange(nodes) * nodes
    rows[1::4] = rows[0:-1:4] + nodes
    metadata = np.zeros((nodes*nodes,2), "int32")
    metadata[:,0] = np.tile(np.arange(nodes), nodes)
    arrays = [header,scalars,q,table,np.ones((1,count,1),"int32"),history,tangent,
              np.full((1,count,1),scales[0],"float32"),np.arange(4,dtype="int32"),
              np.array([3,4,4],"int32"),mapped,weights,rows,metadata]
    inputs = [gpu.tensor(a) for a in arrays]
    coefficients = gpu.zeros(9*nodes*nodes)
    inverse = gpu.zeros((3*nodes,6))
    rhs = gpu.zeros(3*nodes)
    diagnostic = gpu.zeros((1,1),dtype="int32")
    args = [a.as_cute(a.ndim-1) for a in (*inputs,coefficients,inverse,rhs,diagnostic)]
    programs().model.mpm_solver.plane_blocks(*args,count,cuda.CUstream(gpu.current_stream().cuda_stream))
    np.testing.assert_array_equal(diagnostic.numpy(), 0)

    frame = np.array([[0,0,1],[0,1,0],[-1,0,0.]])
    dense = np.zeros((nodes,3,nodes,3))
    force = np.zeros((nodes,3))
    for i, jac in enumerate(jacobian):
        f,k,*_ = reference(frame @ q[0,4+i], areas[i]*scales.astype(float),
                           frame @ history[0,4+i,:3,0], .5, fb=form==2)
        force += areas[i]*jac[:,None]*(frame.T @ f)
        dense += areas[i]*np.einsum("i,ab,j->iajb",jac,frame.T @ np.diag(k) @ frame,jac)
    blocks = coefficients.numpy().reshape(nodes,nodes,3,3)
    pre = inverse.numpy().reshape(nodes,3,6)
    np.testing.assert_allclose(rhs.numpy().reshape(nodes,3), force, rtol=5e-5, atol=1e-6)
    for i in range(nodes):
        np.testing.assert_allclose(pre[i,:,3:],dense[i,:,i,:],rtol=5e-5,atol=1e-6)
        for j in range(nodes):
            np.testing.assert_allclose(blocks[i,j],dense[i,:,j,:] if j>=i else 0,rtol=5e-5,atol=1e-6)
    print(f"PASS form {form} embedded-plane forces, BSR blocks and preconditioner")


if __name__ == "__main__":
    for form in (1,2):
        check(form)
