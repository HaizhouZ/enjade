"""Conditional solutions of the recorded arm equations; never publish a diagnosis."""
import numpy as np
from scipy.sparse import block_diag, csr_matrix
from scipy.sparse.linalg import splu
from run_bulk_inverse import matrix


def horizontal_response(s,owner):
    d=s.assembly.data
    A,_,free=matrix(d)
    x=d.solution.numpy().reshape(-1).astype(float)
    b=d.rhs.numpy().astype(float)
    basis=d.body_basis[0].numpy().astype(float)
    ns=d.soft
    wrist=np.zeros_like(x)
    hand_start=3*ns+7*12
    wrist[hand_start:hand_start+12]=basis[7,1]
    A=A[free][:,free].tocsc()
    residual=b[free]-A@x[free]
    rigid=s.joint.rigid
    partial=rigid.partial[0].numpy().astype(float)
    material=rigid.points.numpy()[:,:,0]
    history=s.contact.history
    slots=history.rows[0,:int(s.integration.status[0,1].item())].numpy()
    packet=s.assembly.contact_inputs[0].numpy()[slots[slots>=0]]
    ids=packet[:,:4].copy().view(np.int32)
    weights=packet[:,4:8]
    mesh=np.zeros_like(partial[:,:3])
    two_body=False
    for vertices,ww,f in zip(ids,weights,packet[:,8:11]):
        valid=(vertices>=ns)&(ww!=0)
        bodies=owner[vertices[valid]]
        two_body |= len(np.unique(bodies))>1
        for body in np.unique(bodies):
            mask=valid&(owner[vertices.clip(min=0)]==body)
            # _chunk_contact publishes the entire owner's force at its first corner,
            # including a zero-weight first corner when present.
            first=vertices[(vertices>=ns)&(owner[vertices.clip(min=0)]==body)][0]
            mesh[first-ns]+=ww[mask].sum()*f
    plane=partial[:,:3]-mesh
    rawK=rigid.plane_tangent[0].numpy()
    fb=np.zeros((len(basis),12))
    kb=np.zeros((len(basis),12,12))
    plane_operator=[]
    for axes in ([0,1],[0,1,2]):
        kb.fill(0);fb.fill(0)
        for i in np.flatnonzero(s.plane.data.active[0,ns:,0].numpy()):
            body=owner[i+ns]
            J=np.kron(np.r_[1.,material[i]],np.eye(3))@basis[body]
            h=rawK[i,[0,1,2,1,3,4,2,4,5]].reshape(3,3)
            js=J[axes];kb[body]+=js.T@h[np.ix_(axes,axes)]@js
            fb[body]+=js.T@plane[i,axes]
        plane_operator.append((block_diag(kb,format='csr'),fb.ravel().copy()))
    v=wrist[free];free_r=free[3*ns:]
    orig=splu(A,permc_spec='MMD_AT_PLUS_A').solve(b[free])
    results=[v@x[free],v@orig]
    for h,force in plane_operator:
        soft_dim=free[:3*ns].sum()
        H=block_diag([csr_matrix((soft_dim,soft_dim)),h[free_r][:,free_r]],format='csc')
        F=np.r_[np.zeros(soft_dim),force[free_r]]
        delta=splu(A-H,permc_spec='MMD_AT_PLUS_A').solve(H@x[free]-F)
        results.append(v@(x[free]+delta))
    if not two_body:
        # With every arm-surface contact removed, the arm decouples from the cloth.
        # Subtract each body's actual native contact RHS and diagonal in its PCG basis.
        upper=np.triu_indices(12)
        for body,B in enumerate(basis):
            entries=partial[owner[ns:]==body].sum(0)
            mat=np.zeros((12,12));mat[upper]=entries[12:]
            mat+=np.triu(mat,1).T
            kb[body]=B.T@mat@B
            fb[body]=B.T@entries[:12]
        H=block_diag(kb,format='csr')[free_r][:,free_r]
        count=free_r.sum(); bare=A[-count:,-count:]-H
        rhs=b[3*ns:][free_r]-fb.ravel()[free_r]-residual[-count:]
        results.append(v[-count:]@np.linalg.solve(bare.toarray(),rhs))
    else:
        results.append(np.nan)
    return results
