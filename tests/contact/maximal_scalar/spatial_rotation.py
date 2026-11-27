"""Frozen LP for independent angular corrections inside the original vertex sweep."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, vstack
from scipy.spatial.transform import Rotation

from check_maximal_scalar_dat import g1_ground, joint_rows, solve


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def basis_and_bounds(qa, qt, points, bounded_spin=False):
    # Column zero contains the original ABD chord. Signed translation and angular
    # columns supplement it. Column scaling changes units only, never the set.
    d = qt - qa
    mid = ((qt[3:] + qa[3:]) * .5).reshape(3, 3).T
    chord = d[:3] + points @ d[3:].reshape(3, 3)
    size = max(np.linalg.norm(chord, axis=1).max(), 1e-10)
    arm = max(np.linalg.norm(points @ mid.T, axis=1).max(), 1e-10)
    basis = np.zeros((7, 12))
    basis[0] = d
    basis[1:4, :3] = np.eye(3)*size
    for k in range(3):
        basis[4+k, 3:] = ((size/arm)*skew(np.eye(3)[k]) @ mid).T.ravel()
    if bounded_spin:
        # The skew part of the midpoint velocity gradient is the spatial spin.
        # Reassemble its three planes separately. Equal factors recover the chord.
        gradient = np.linalg.solve(mid.T, d[3:].reshape(3,3)).T
        rotation = (gradient-gradient.T)*.5
        spin = rotation[[2,0,1],[1,2,0]]
        for k in range(3):
            basis[4+k,3:] = (spin[k]*skew(np.eye(3)[k]) @ mid).T.ravel()
        basis[0,3:] -= basis[4:,3:].sum(axis=0)
    motion = np.einsum('vk,bkj->vjb', points, basis[:, 3:].reshape(7, 3, 3)) + basis[:, :3].T
    motion = motion.reshape(-1, 7)
    flat = chord.ravel()
    return basis, np.r_[motion, -motion], np.r_[np.maximum(0., flat), np.maximum(0., -flat)]


def velocity_basis(qa,qt,points):
    """Unit-box ratios for the existing trial velocity, in the native ABD pose layout."""
    mid=(.5*(qa[3:]+qt[3:])).reshape(3,3).T
    delta=(qt[3:]-qa[3:]).reshape(3,3).T
    if np.linalg.det(mid)<=1e-12:
        raise ValueError("Degenerate ABD midpoint in velocity decomposition")
    grad=np.linalg.solve(mid.T,delta.T).T
    spin=(grad-grad.T)*.5
    basis=np.zeros((7,12))
    basis[:3,:3]=np.diag(qt[:3]-qa[:3])
    for k in range(3):
        u,v=(k+1)%3,(k+2)%3
        basis[3+k,3:]=(spin[v,u]*skew(np.eye(3)[k])@mid).T.ravel()
    basis[6,3:]=qt[3:]-qa[3:]-basis[3:6,3:].sum(0)
    rows=(np.einsum("vj,mjk->vkm",points,basis[:,3:].reshape(7,3,3))+basis[:,:3].T).reshape(-1,7)
    chord=((qt[:3]-qa[:3])+points@delta.T).ravel()
    return basis,np.r_[rows,-rows],np.r_[np.maximum(chord,0.),np.maximum(-chord,0.)]


def motion_at(basis, material, translate):
    return (material @ basis[:, 3:].reshape(7, 3, 3) + (basis[:, :3] if translate else 0.)).T


def blocked_rod():
    # A thin bar moves vertically towards a horizontal stop at its right end.
    # Its material midline admits a rotation about y even with zero trial angle.
    points = np.array([[-1., 0., 0.], [1., 0., 0.]])
    qa = np.r_[np.zeros(3), np.eye(3).ravel()]
    qt = qa.copy()
    qt[2] = .01
    basis, rows, bounds = basis_and_bounds(qa, qt, points)
    right = motion_at(basis, points[1], True)[2]
    left = motion_at(basis, points[0], True)[2]
    sol = linprog(-left, A_ub=np.vstack([rows,right]), b_ub=np.r_[bounds,0.],
                  bounds=[(0.,1.)]+[(None,None)]*6, method='highs')
    assert sol.success and abs(left@sol.x-.01)<1e-9 and abs(right@sol.x)<1e-9
    return dict(left_mm=float(1000*left@sol.x), right_mm=float(1000*right@sol.x),
                trial_angle=0., accepted_angular_coefficient_rad=float(sol.x[5]*.01))


def blocked_volume():
    """Repeat the pure-translation proposal on a bar with finite thickness."""
    from itertools import product
    points=np.array(list(product((-1.,1.),(-.01,.01),(-.01,.01))))
    qa=np.r_[np.zeros(3),np.eye(3).ravel()]
    qt=qa.copy(); qt[2]=.01
    basis,rows,bounds=basis_and_bounds(qa,qt,points)
    right=motion_at(basis,np.array([1.,0.,0.]),True)[2]
    left=motion_at(basis,np.array([-1.,0.,0.]),True)[2]
    sol=linprog(-left,A_ub=np.vstack([rows,right]),b_ub=np.r_[bounds,0.],
                bounds=[(0.,1.)]+[(None,None)]*6,method='highs')
    assert sol.success and abs(left@sol.x)<1e-9
    return dict(left_mm=float(left@sol.x*1000),right_mm=float(right@sol.x*1000))


def frozen(model, qa, qt, allow_angular=True, bounded_spin=False, return_pose=False, device_compare=None):
    n = len(qa)
    parts=[]
    for a,t,b in zip(qa,qt,model['bodies']):
        inertia=np.asarray(b['inertia'])
        moment=(np.trace(inertia)/2*np.eye(3)-inertia)/b['mass']
        eig, axes=np.linalg.eigh(moment)
        assert min(eig)>0.
        mass_points=axes.T * np.sqrt(3*eig[:,None])
        points=np.vstack((np.asarray(b['points']).reshape(-1,3),mass_points,-mass_points))
        parts.append(basis_and_bounds(a,t,points,bounded_spin))
    basis = np.array([p[0] for p in parts])
    point_rows = block_diag([p[1] for p in parts],format='csr')
    b_point = np.concatenate([p[2] for p in parts])
    H,h,gap = g1_ground(model,qa,qt)
    J,j,polys = joint_rows(model,qa,qt,.0001,.01)
    old = None if return_pose else solve(vstack((H,J)),np.r_[h,j],np.ones(n),np.ones(n))
    joints=[]; budgets=[]
    for part in model['joints']:
        p,c = part['parent'],part['child']
        for pos in (True,False):
            values=[]; columns=[]
            for body,side in ((p,'parent'),(c,'child')):
                r=np.array(part[side+'_position'] if pos else Rotation.from_quat(
                    np.roll(part[side+'_quaternion'],-1)).as_matrix()[:,2])
                values.append(r@qa[body,3:].reshape(3,3)+(qa[body,:3] if pos else 0.))
                columns.append(motion_at(basis[body],r,pos))
            r=values[1]-values[0]
            limit=np.maximum(abs(r),(.0001 if pos else .01)/np.sqrt(3))
            rows=np.zeros((3,n,7)); rows[:,p]=-columns[0]; rows[:,c]=columns[1]
            joints.extend([rows.reshape(3,-1),-rows.reshape(3,-1)])
            budgets.extend([limit-r,limit+r])
    ground=[]
    for i,b in enumerate(model['bodies']):
        for prim in b['primitives']:
            for sign in ((-1,1) if prim['kind']=='capsule' else (0,)):
                center=np.asarray(prim['translation'])+sign*prim['size'][-1]*np.asarray(prim['rotation'])[:,2]
                ground.append((i,center,prim['size'][0]))
    required=gap(qa)-h
    A=vstack((point_rows,csr_matrix(np.vstack(joints)))).tocsr()
    rhs=np.r_[b_point,np.concatenate(budgets)]
    weights=np.zeros((n,7))
    for i,b in enumerate(model['bodies']):
        d=qt[i]-qa[i]; I=np.asarray(b['inertia']); M=np.trace(I)/2*np.eye(3)-I
        mass_d=np.r_[b['mass']*d[:3],(M@d[3:].reshape(3,3)).ravel()]
        energy=d@mass_d
        if energy>0: weights[i]=basis[i]@mass_d/energy
        else: weights[i,0]=1.
    limits=[(0.,1.)]+[(None,None)]*3+([(None,None)] if allow_angular else [(0.,0.)])*3
    if bounded_spin: limits[4:]=[(0.,1.)]*3
    x=np.zeros((n,7))
    # The true ground condition is a norm inequality. Each tangent is a necessary
    # linear inequality; a feasible relaxed optimum is also a full optimum.
    for it in range(24):
        state=qa+np.einsum('ib,ibk->ik',x,basis)
        ids=np.arange(len(ground)) if it==0 else np.flatnonzero(gap(state)<required-1e-10)
        if not len(ids): break
        cuts=[]; new=[]
        for t in ids:
            i,center,radius=ground[t]
            u=state[i,5::3]; unit=u/np.linalg.norm(u)
            local=radius*unit-center
            a=np.zeros((n,7))
            a[i]=basis[i,:,5::3]@local-basis[i,:,2]
            cuts.append(a.ravel()); new.append(qa[i,2]-local@qa[i,5::3]-required[t])
        A=vstack((A,csr_matrix(cuts))).tocsr()
        rhs=np.r_[rhs,new]
        scale=np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(),abs(rhs))
        scale[scale==0]=1.
        res=linprog(-weights.ravel(),A_ub=A.multiply((1/scale)[:,None]),b_ub=rhs/scale,
                    bounds=limits*n,method='highs-ds',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
        assert res.success,res.message
        x=res.x.reshape(n,7)
    else: raise ValueError('Ground cuts did not converge')
    if return_pose:
        return state
    native=np.zeros((n,7));native[:,0]=old
    if bounded_spin: native[:,4:]=old[:,None]
    np.testing.assert_allclose(np.einsum("ib,ibk->ik",native,basis),old[:,None]*(qt-qa),atol=1e-13)
    assert np.max(A@native.ravel()-rhs)<2e-9
    residual=float((A@x.ravel()-rhs).max())
    assert residual<2e-9 and np.min(gap(state)-required)>=-1e-10
    _,_,actual=joint_rows(model,state,state,.0001,.01)
    joint_excess=max(float(np.max(abs(row[2])-src[-2])) for row,src in zip(actual,polys))
    assert joint_excess<2e-9
    def strain(q): return float(abs(np.linalg.svd(q[:,3:].reshape(-1,3,3),compute_uv=False)-1).max())
    scalar_pose=qa+old[:,None]*(qt-qa)
    device_result=device_compare(A,rhs,weights,x,parts,limits) if device_compare else None
    return dict(**({"device":device_result} if device_compare else {}), progress=float(np.sum(weights*x)/n),scalar_progress=float(old.mean()),
                max_stretch=strain(state),scalar_stretch=strain(scalar_pose),trial_stretch=strain(qt),
                angular_columns_used=int((abs(x[:,4:])>1e-7).sum()),
                ground_lp_solves=it, original_row_residual=residual, joint_excess=max(0.,joint_excess))



def run_g1(out, bounded_spin):
    """Replay the complete analytic G1 fall with the same step, joints and ground."""
    import json
    from pathlib import Path
    import shared_scenes as sc

    out.mkdir(parents=True,exist_ok=False)
    model=sc.fr.Model.load(sc.G1)
    metadata=json.loads(str(sc.oracle.read(sc.G1)["metadata"]))
    assert not metadata["contact"]["self_contact"]
    sim=sc.fr.Simulation([model],dt=.02,sweeps=20,gravity=(0,0,-9.81),cache_capacity=4096,
            solver_options=sc.fr.SolverSettings(inner=10,linesearch=False,joint_dat=True,
                                                 dat_max_passes=8,affine_bodies=True))
    joint=sim.solvers[0].joint_acceptance
    assert not joint.has_coverage and np.max(sc.oracle.read(sc.G1)["collision_thickness"])==0
    poses=[]; progress=dict(calls=0,limited=0,max_joint_excess=0.,max_floor_excess=0.,
                            max_accept_stretch=0.,min_floor=float("inf"))
    def publish():
        qa=joint.rigid.anchor.numpy()[0].astype(float)
        qt=joint.rigid.trial.numpy()[0].astype(float)
        _,budget,gap=g1_ground(metadata,qa,qt)
        floor=gap(qa)-budget
        _,_,anchors=joint_rows(metadata,qa,qa,.0001,.01)
        def joint_excess(q):
            _,_,rows=joint_rows(metadata,q,q,.0001,.01)
            return max(0.,max(float(np.max(abs(row[2])-ref[-2])) for row,ref in zip(rows,anchors)))
        if np.all(gap(qt)>=floor) and joint_excess(qt)<=1e-13:
            accepted=qt
        else:
            accepted=frozen(metadata,qa,qt,bounded_spin=bounded_spin,return_pose=True)
            progress["limited"]+=1
        q=accepted.astype(np.float32)
        q64=q.astype(float)
        j=joint_excess(q64);height=gap(q64)
        fe=max(0.,float(np.max(floor-height)))
        if max(j,fe)>2e-7:
            raise AssertionError(f"FP32 publication {progress['calls']+1}, joint {j}, ground {fe}")
        progress["max_joint_excess"]=max(progress["max_joint_excess"],j)
        progress["max_floor_excess"]=max(progress["max_floor_excess"],fe)
        progress["min_floor"]=min(progress["min_floor"],float(height.min()))
        sv=np.linalg.svd(q64[:,3:].reshape(-1,3,3),compute_uv=False)
        progress["max_accept_stretch"]=max(progress["max_accept_stretch"],float(abs(sv-1).max()))
        joint.rigid.anchor[0].copy_(q)
        progress["calls"]+=1
    with sc.ExperimentRecord(out,[__file__,sc.G1,Path(sc.oracle.__file__)]) as record:
        model.save(out/"model.npz")
        record.case("g1-fp64-bounded-spin" if bounded_spin else "g1-fp64-angular",sim,out/"model.npz")
        joint.call_path=lambda: None
        joint._call_primitive=lambda: None
        joint.solve=lambda: None
        joint.call_publish=publish
        for f in range(100):
            sim.step()
            poses.append(sim.worlds[0].body_pose.numpy().copy())
            if (f+1)%10==0: print(f+1,progress,flush=True)
        assert progress["calls"]==2100 and np.isfinite(poses).all()
        np.savez_compressed(out/"poses.npz",poses=poses)
        (out/"run.json").write_text(json.dumps(progress,indent=2))
