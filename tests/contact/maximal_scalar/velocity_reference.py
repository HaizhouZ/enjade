"""Independent same-step checks for the G1 bounded velocity decomposition."""
import numpy as np
from scipy.sparse import coo_matrix, vstack

from check_maximal_scalar_dat import g1_ground, joint_rows


def check_step(anchor, trial, alpha, lp, meta, audit, publish, buffer):
    n=len(anchor)
    m=((anchor[:,3:]+trial[:,3:])*.5).reshape(n,3,3).transpose(0,2,1)
    delta=(trial[:,3:]-anchor[:,3:]).reshape(n,3,3).transpose(0,2,1)
    grad=delta@np.linalg.inv(m)
    spin=(grad-grad.transpose(0,2,1))*.5
    modes=np.zeros((n,4,3,3))
    for k in range(3):
        u,v=(k+1)%3,(k+2)%3
        modes[:,k,u]=-spin[:,v,u,None]*m[:,v]
        modes[:,k,v]=spin[:,v,u,None]*m[:,u]
    modes[:,3]=delta-modes[:,:3].sum(axis=1)
    np.testing.assert_allclose(modes,lp.modes.numpy(),rtol=1e-12,atol=2e-15)
    scale=alpha.reshape(n,7)
    step=np.empty_like(anchor)
    step[:,:3]=scale[:,:3]*(trial[:,:3]-anchor[:,:3])
    step[:,3:]=np.einsum('nm,nmij->nji',scale[:,3:],modes).reshape(n,9)
    bound=lp.bound.numpy().astype(float)
    ids=lp.ids.numpy()
    rows=coo_matrix((lp.val.numpy().astype(float).ravel(),
                    (np.repeat(np.arange(len(bound)),8),ids.ravel())),shape=(len(bound),7*n)).tocsr()
    audit.check(rows,bound,np.ones(7*n),alpha)
    G,h,gap=g1_ground(meta,anchor,trial)
    J,j,polys=joint_rows(meta,anchor,trial,.0001,.01)
    # Every interpolation plane goes through the zero and full corners.
    nj=len(j)
    order=np.arange(nj).reshape(-1,12)[:,[0,1,2,6,7,8,3,4,5,9,10,11]].ravel()
    base=vstack((J,G)).tocsr()
    # Check owner columns separately, even if their combined movement cancels.
    diagonal=rows.toarray().reshape(len(bound),n,7).sum(2)
    # Each coefficient was rounded toward +infinity before summing its owner.
    # Cancellation makes a tolerance relative to the final small sum inappropriate.
    pieces=rows.toarray().reshape(len(bound),n,7).astype(np.float32)
    envelope=np.abs(np.spacing(np.abs(pieces))).astype(float).sum(2)+2e-13
    def check_diagonal(actual,expected,error):
        difference=actual-expected
        assert np.all(difference>=-2e-13) and np.all(difference<=error)
    check_diagonal(diagonal[order],base[:nj].toarray(),envelope[order])
    check_diagonal(diagonal[nj:],np.repeat(G.toarray(),6,axis=0),envelope[nj:])
    np.testing.assert_allclose(bound[order],j,rtol=2e-7,atol=2e-14)
    np.testing.assert_allclose(bound[nj:],np.repeat(h,6),rtol=2e-7,atol=2e-14)
    publish()
    accepted=buffer.numpy()[0].astype(float)
    np.testing.assert_array_equal(accepted,(anchor+step).astype('f'))
    for q in ((anchor+accepted)*.5,accepted):
        _,_,actual=joint_rows(meta,q,q,.0001,.01)
        jerr=max(float(np.max(abs(r[2])-initial[-2])) for r,initial in zip(actual,polys))
        gerr=float(np.max(gap(anchor)-h-gap(q)))
        audit.fp64_residual=max(audit.fp64_residual,jerr,gerr)
        assert max(jerr,gerr)<2e-7,(audit.calls,jerr,gerr)
    audit.min_floor=min(audit.min_floor,float(gap(accepted).min()))
    audit.max_pos=max(audit.max_pos,max(np.linalg.norm(r[2]) for r in actual if r[-1]=='position'))
    sv=np.linalg.svd(accepted[:,3:].reshape(n,3,3),compute_uv=False)
    audit.max_stretch=max(getattr(audit,'max_stretch',0.),float(abs(sv-1).max()))
