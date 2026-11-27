"""Independent FP64 certificate for prismatic joints with row-wise ABD acceptance."""
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation


def attachment(state, joint, side):
    matrix = state[3:].reshape(3, 3).T
    axes = Rotation.from_quat(np.roll(joint[side+'_quaternion'], -1)).as_matrix()
    return state[:3] + matrix @ joint[side+'_position'], matrix @ axes


def slide_certificate(qa, qt, joint, tolerance):
    p,c=joint['parent'],joint['child']
    x,frame=attachment(qa[p],joint,'parent')
    xt,end_frame=attachment(qt[p],joint,'parent')
    y,_=attachment(qa[c],joint,'child')
    yt,_=attachment(qt[c],joint,'child')
    df=end_frame-frame
    sep, dx, dy=y-x, xt-x, yt-y
    limit=np.maximum(tolerance/np.sqrt(2),np.abs(np.linalg.solve(frame,sep)[:2]))
    corners=np.array(list(product((0.,1.),repeat=6)))
    matrices=frame+corners[:,:3,None]*df
    rhs=sep-corners[:,:3]*dx+corners[:,3:]*dy
    det=np.linalg.det(matrices)
    if det.min() <= 0:
        raise ValueError('Parent frame may become singular within the acceptance box')
    actual=np.linalg.solve(matrices,rhs[...,None])[...,0]
    rows, bounds=[], []
    for k in range(2):
        # Separate the constant, parent and child parts of each world row.
        base=frame.copy(); base[:,k]=sep
        parent=df.copy(); parent[:,k]=-dx
        child=np.zeros((3,3)); child[:,k]=dy
        for sign in (1.,-1.):
            row=np.zeros(6)
            value=0.
            for term in product(range(3),repeat=3):
                indices=[axis+(3 if tag==2 else 0) for axis,tag in enumerate(term) if tag]
                numerator=np.array([(base,parent,child)[tag][axis] for axis,tag in enumerate(term)])
                denominator=0. if 2 in term else np.linalg.det(
                    [(frame,df)[tag][axis] for axis,tag in enumerate(term)])
                coefficient=sign*np.linalg.det(numerator)-limit[k]*denominator
                if not indices:
                    value=coefficient
                elif len(indices)==1 or coefficient>0:
                    row[indices]+=coefficient/len(indices)
            bound=max(0.,-value)
            exact=det*(sign*actual[:,k]-limit[k])
            assert np.max(exact-(corners@row-bound)) < 2e-14
            rows.append(row)
            bounds.append(bound)
    return np.array(rows), np.array(bounds), float(det.min())


def frozen_slides(model, qa, qt):
    report={}
    for joint in model['joints']:
        if joint['kind']!='prismatic':
            continue
        p,c=joint['parent'],joint['child']
        rows,b,det=slide_certificate(qa,qt,joint,.0001)
        report[str(c)]=dict(parent=p, child=c, inequalities=len(b), min_det=det,
                            zero_step_excess=float(np.maximum(-b,0).max()),
                            full_trial_excess=float(np.maximum(rows.sum(axis=1)-b,0).max()))
    assert report
    return report


def axis_joint_system(model,qa,qt,pos_tol,axis_tol):
    """Dense reference rows for a small articulated chain; never run in a frame graph."""
    n=len(qa)
    rows,bounds=[],[]
    for joint in model['joints']:
        p,c=joint['parent'],joint['child']
        x,u=attachment(qa[p],joint,'parent'); y,v=attachment(qa[c],joint,'child')
        xt,ut=attachment(qt[p],joint,'parent'); yt,vt=attachment(qt[c],joint,'child')
        if joint['kind']=='prismatic':
            local,b,_=slide_certificate(qa,qt,joint,pos_tol)
            for row,budget in zip(local,b):
                wide=np.zeros((n,3));wide[p]=row[:3];wide[c]=row[3:]
                rows.append(wide.ravel());bounds.append(budget)
            parts=[]
            axes=range(3)
        else:
            assert joint['kind']=='revolute'
            parts=[(y-x,x-xt,yt-y,pos_tol)]
            axes=[2]
        parts.extend((v[:,k]-u[:,k],u[:,k]-ut[:,k],vt[:,k]-v[:,k],axis_tol) for k in axes)
        for residual,parent,child,tol in parts:
            limit=np.maximum(abs(residual),tol/np.sqrt(3))
            for sign in (1.,-1.):
                for k in range(3):
                    row=np.zeros((n,3));row[p,k]=sign*parent[k];row[c,k]=sign*child[k]
                    rows.append(row.ravel());bounds.append(limit[k]-sign*residual[k])
    return np.asarray(rows),np.asarray(bounds)
