"""Reference LP with independent world translations and one common ABD matrix ratio."""
import numpy as np
from scipy.sparse import csr_matrix, vstack
from check_maximal_scalar_dat import g1_ground, joint_rows, solve


def g1_system(model, qa, qt):
    n=len(qa)
    ground,h,gap=g1_ground(model,qa,qt)
    J,j,polys=joint_rows(model,qa,qt,1e-4,.01)
    rows=[]
    for i,body in enumerate(model['bodies']):
        for primitive in body['primitives']:
            for _ in range(2 if primitive['kind']=='capsule' else 1):
                row=np.zeros((n,4))
                dt=qt[i,2]-qa[i,2]
                row[i,2]=-dt
                row[i,3]=ground[len(rows),i]+dt
                rows.append(row.ravel())
    dt=qt[:,:3]-qa[:,:3]
    for p,c,r,gp,gc,_,_,_,kind in polys:
        for sign in (1.,-1.):
            for k in range(3):
                row=np.zeros((n,4))
                if kind=='position':
                    row[p,k]=-sign*dt[p,k]
                    row[c,k]=sign*dt[c,k]
                row[p,3]=sign*gp[k]-row[p,k]
                row[c,3]=sign*gc[k]-row[c,k]
                rows.append(row.ravel())
    A=csr_matrix(rows)
    weight=np.zeros((n,4))
    for i,body in enumerate(model['bodies']):
        I=np.asarray(body['inertia'])
        second=np.trace(I)/2*np.eye(3)-I
        da=(qt[i,3:]-qa[i,3:]).reshape(3,3)
        weight[i,:3]=body['mass']*dt[i]**2
        weight[i,3]=np.sum(da*(second@da))
    weight=np.maximum(weight,0.)
    total=weight.sum(1,keepdims=True)
    weight=np.divide(weight,total,out=np.full_like(weight,.25),where=total>0)
    return A,np.r_[h,j],weight.ravel(),vstack((ground,J)).tocsr(),gap,polys


def accepted(qa, qt, alpha):
    a=alpha.reshape(len(qa),4)
    return qa+(qt-qa)*np.column_stack((a[:,:3],np.repeat(a[:,3:],9,axis=1)))


def frozen(model,qa,qt):
    A,b,w,scalar,gap,polys=g1_system(model,qa,qt)
    caps=np.ones(len(w))
    n=len(qa)
    a0=solve(scalar,b,np.ones(n),np.ones(n))
    np.testing.assert_allclose(A@np.repeat(a0,4),scalar@a0,atol=1e-12)
    x=solve(A,b,caps,w)
    assert w@x+2e-7>=a0.sum()
    worst=0.
    hcount=len(b)-6*len(polys)
    for t in (0.,.25,.5,.75,1.):
        q=accepted(qa,qt,t*x)
        g=gap(q)
        np.testing.assert_array_less(gap(qa)-b[:hcount]-2e-9,g)
        _,_,actual=joint_rows(model,q,q,.0001,.01)
        for a,c in zip(actual,polys):
            worst=max(worst,float(np.max(abs(a[2])-c[-2])))
    assert worst<2e-9
    singular=np.linalg.svd(q[:,3:].reshape(n,3,3),compute_uv=False)
    return dict(progress=float(w@x/n), max_length_change=float(abs(singular-1).max()),
                joint_excess=worst)
