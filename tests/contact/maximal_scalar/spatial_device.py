"""Exercise the existing shared simplex on independently assembled spatial G1 rows."""
import numpy as np
from scipy.sparse import block_diag, csr_matrix, vstack
from time import perf_counter


def material_coordinates(rows, weight):
    """Express a spatial step in at most seven actual point-coordinate fractions."""
    mass=rows[:len(rows)//2][-18:]
    trial=mass[:,0]
    size=np.linalg.norm(mass,axis=1)
    signed=np.where(trial<0.,-1.,1.)
    directions=(mass*signed[:,None])/size[:,None]
    # The eighteen signed mass-sample rows have known nonnegative coefficients.
    # Eliminate linear dependencies in this representation, retaining its exact cost.
    energy=trial@trial
    value=abs(trial)*size/energy if energy else np.zeros(len(size))
    directions=np.vstack((directions,np.eye(7)[0]))
    value=np.r_[value,0. if energy else 1.]
    np.testing.assert_allclose(value@directions,weight,rtol=2e-8,atol=1e-8)
    chosen=np.flatnonzero(value[:-1]>0.).tolist()
    while chosen:
        _,singular,V=np.linalg.svd(directions[chosen,1:].T,full_matrices=True)
        rank=int(np.count_nonzero(singular>1e-13*singular[0]))
        if len(chosen)==rank: break
        dependence=V[-1]
        # Keep the merit left for the scalar chord nonnegative. The chord
        # variable provides an independent coordinate even for pure translation.
        if dependence@directions[chosen,0]<0.: dependence=-dependence
        if not np.any(dependence>1e-13): dependence=-dependence
        positive=np.flatnonzero(dependence>1e-13)
        pivot=positive[np.argmin(value[np.array(chosen)[positive]]/dependence[positive])]
        step=value[chosen[pivot]]/dependence[pivot]
        value[chosen]-=step*dependence
        chosen.pop(pivot)
    chosen.append(len(directions)-1)
    while len(chosen)<7:
        q,_=np.linalg.qr(directions[chosen].T,mode='reduced')
        away=directions-(directions@q)@q.T
        distances=np.linalg.norm(away,axis=1)
        ix=int(np.argmax(distances))
        assert distances[ix]>1e-10
        chosen.append(ix)
    U=directions[chosen]
    # Each selected coordinate equals its signed step divided by its trial.
    # A zero-trial coordinate enforces its exact equality throughout the box.
    T=np.linalg.solve(U,np.diag(U[:,0]))
    np.testing.assert_allclose(T.sum(axis=1),np.eye(7)[0],atol=2e-9)
    profit=weight@T
    assert profit.min()>=-1e-8,(profit,np.linalg.cond(U))
    return T


def run_packed(H,b,costs,repeats=0):
    from shared_scenes import gpu, OWNER_BACKEND, DeviceSimplex, Input

    n=len(costs); rows=len(b)
    stride=int(np.diff(H.indptr).max())
    assert stride<=14
    ids=np.zeros((rows,stride),dtype=np.int32)
    data=np.zeros((rows,stride),dtype=np.float64)
    for i in range(rows):
        a,z=H.indptr[i:i+2]; ids[i,:z-a]=H.indices[a:z]; data[i,:z-a]=H.data[a:z]
    coeff=gpu.tensor(np.ascontiguousarray(data.T)); index=gpu.tensor(np.ascontiguousarray(ids.T)); bound=gpu.tensor(b.astype('d'))
    packed=gpu.tensor(np.r_[np.ones(n,'f'),np.zeros(9,'f'),costs])
    zero=gpu.zeros((1,),dtype="int32"); count=gpu.tensor(np.array([rows],dtype=np.int32))
    out=gpu.zeros((n,)); dummy=gpu.zeros((9,)); status=gpu.zeros((3,),dtype='int32')
    q=Input(0,coeff.data_ptr(),bound.data_ptr(),packed.data_ptr(),0,index.data_ptr(),0,0,
            stride,n,count.data_ptr(),zero.data_ptr(),0,0,1.)
    device=DeviceSimplex(OWNER_BACKEND.with_name("libspatial_simplex.so"),q,rows,dummy,out,status,8e-7)
    device.solve()
    gpu.current_stream().synchronize()
    samples=[]
    for _ in range(repeats):
        start=perf_counter()
        device.solve()
        gpu.current_stream().synchronize()
        samples.append(1000*(perf_counter()-start))
    stats=device.stats.numpy().tolist()
    result=dict(rows=rows,columns=n,stride=stride,stats=stats,device_status=status.numpy().tolist(),
                workspace_bytes=sum(a.numel()*a.element_size() for a in device.buffers))
    if samples: result["replay_ms"]=samples
    return out.numpy().astype(float), result


def row_generation(H,b,costs):
    # Start with every owner's trial. At each relaxed optimum, re-price the
    # whole system; omitted columns are exactly at an upper box optimum.
    start=perf_counter()
    y=np.ones(len(costs))
    chosen=np.zeros(len(b),dtype=bool)
    rounds=[]
    while len(rounds)<64:
        excess=H@y-b
        pending=np.flatnonzero((excess>1e-8)&~chosen)
        if not len(pending): break
        best=np.full(len(costs),-1,dtype=int)
        for row in pending[np.argsort(excess[pending],kind="stable")]:
            best[H.indices[H.indptr[row]:H.indptr[row+1]]]=row
        chosen[best[best>=0]]=True
        selected=H[chosen]
        cols=np.unique(selected.indices)
        local,stats=run_packed(selected[:,cols],b[chosen],costs[cols])
        rounds.append(dict(rows=int(chosen.sum()),cols=len(cols),pivots=stats["stats"][2],status=stats["stats"][0]))
        if stats["device_status"][2]: break
        y[cols]=local
    return y,dict(rounds=rounds,host_and_device_ms=(perf_counter()-start)*1000,
                  packed_residual=float((H@y-b).max()))


def owner_generation(H,b,costs):
    """Retain the whole local polytope as soon as a rigid owner is implicated."""
    from scipy.sparse.csgraph import connected_components
    time_start=perf_counter()
    owner_count=len(costs)//7
    pattern=csr_matrix((np.ones(H.nnz,dtype=np.int32),H.indices//7,H.indptr.copy()),
                       shape=(H.shape[0],owner_count))
    pattern.sum_duplicates()
    pattern.data[:]=1
    degree=np.diff(pattern.indptr)
    active=np.zeros(owner_count,dtype=bool)
    y=np.ones(len(costs))
    cached=set()
    iterations=[]
    while True:
        bad=np.flatnonzero(H@y-b>1e-7)
        if not len(bad): break
        affected=active.copy(); affected[pattern[bad].indices]=True
        if np.array_equal(affected,active): break
        active=affected
        keep=(pattern@active.astype(int)==degree)
        local=pattern[keep][:,active]
        _,labels=connected_components(local.T@local,directed=False)
        stage=[]
        for label in np.unique(labels):
            owners=np.flatnonzero(active)[labels==label]
            key=tuple(owners)
            if key in cached: continue
            cached.add(key)
            rows=keep & (np.asarray(pattern[:,owners].sum(axis=1)).ravel()>0)
            cols=(7*owners[:,None]+np.arange(7)).ravel()
            c=H[rows][:,cols]
            if np.max(c@np.ones(len(cols))-b[rows])<=1e-9:
                y[cols]=1.; continue
            q,stats=run_packed(c,b[rows],costs[cols])
            stage.append(dict(owners=owners.tolist(),rows=int(rows.sum()),pivots=stats["stats"][2],
                              status=stats["stats"][0]))
            if stats["device_status"][2]:
                return y,dict(failed=stage,rounds=iterations)
            y[cols]=q
        iterations.append(stage)
    return y,dict(rounds=iterations,packed_residual=float((H@y-b).max()),
                  host_and_device_ms=1000*(perf_counter()-time_start))


def material_extremes(parts):
    """Keep both box faces for the extreme ratios of each spatial coordinate."""
    from scipy.spatial import ConvexHull, QhullError

    masks=[]
    for _,rows,_ in parts:
        step=rows[:len(rows)//2]
        selected=np.ones(len(step),dtype=bool)
        for k in range(3):
            idx=np.arange(k,len(step),3)
            idx=idx[step[idx,0]!=0.]
            if len(idx)<=4:
                continue
            # ratio = s + z dot (translation_k, omega_{k+1}, omega_{k+2}).
            cols=[1+k,4+(k+1)%3,4+(k+2)%3]
            z=step[idx][:,cols]/step[idx,0,None]
            z-=z.mean(0)
            scale=np.max(abs(z),axis=0)
            z/=np.where(scale>0,scale,1.)
            _,sv,v=np.linalg.svd(z,full_matrices=False)
            rank=int(np.count_nonzero(sv>sv[0]*1e-13))
            if rank==0:
                extreme=[0]
            elif rank==1:
                coord=z@v[0]
                extreme=[coord.argmin(),coord.argmax()]
            else:
                try:
                    extreme=ConvexHull(z@v[:rank].T).vertices
                except QhullError:
                    continue
            selected[idx]=False
            selected[idx[extreme]]=True
        masks.append(np.tile(selected,2))
    return np.concatenate(masks)


def compare(A, rhs, weights, reference, parts, limits):

    trial=np.zeros_like(reference);trial[:,0]=1.
    trial_residual=float((A@trial.ravel()-rhs).max())
    if trial_residual<=1e-13:
        return dict(full=True,original_residual=trial_residual,
                    original_objective_gap=float(np.sum(weights*(reference-trial))))
    assert limits==[(0.,1.)]+[(None,None)]*6
    transforms=[material_coordinates(rows,w) for (_,rows,_),w in zip(parts,weights)]
    T=block_diag(transforms,format='csr')
    w=weights.ravel()
    # If s was not selected, its bounds remain explicit rows.
    identity=csr_matrix(np.eye(len(w))[::7])
    original=vstack((A,identity,-identity)).tocsr()
    all_rhs=np.r_[rhs,np.ones(len(parts)),np.zeros(len(parts))]
    H=(original@T).tocsr()
    b=all_rhs
    H.eliminate_zeros()
    top=np.asarray(H.maximum(0.).sum(axis=1)).ravel()
    rounding=64*np.finfo(float).eps*(abs(b)+abs(original)@np.asarray(abs(T).sum(axis=1)).ravel())
    take=top>b+rounding
    H,b=H[take],b[take]
    assert len(b)
    scale=np.maximum(np.asarray(abs(H).max(axis=1).toarray()).ravel(),abs(b))
    scale[scale==0]=1.
    H=H.multiply((1/scale)[:,None]).tocsr()
    b=b/scale
    costs=np.maximum(0.,T.T@w).astype('f')
    y,result=run_packed(H,b,costs,3)
    start=perf_counter()
    geometry=material_extremes(parts)
    selected=np.r_[geometry, np.ones(original.shape[0]-len(geometry),dtype=bool)][take]
    select_ms=(perf_counter()-start)*1000
    compressed,hull=run_packed(H[selected],b[selected],costs,5)
    q=T@compressed
    hull.update(select_cpu_ms=select_ms, all_original_residual=float((original@q-all_rhs).max()),
                original_objective_gap=float(w@(reference.ravel()-q)))
    result["spatial_extremes"]=hull
    sparse,measure=row_generation(H,b,costs)
    pub=T@sparse
    measure["original_objective_gap"]=float(w@(reference.ravel()-pub))
    measure["original_row_residual"]=float((original@pub-all_rhs).max())
    result["constraint_generation"]=measure
    grouped,measure=owner_generation(H,b,costs)
    pub=T@grouped
    measure["original_objective_gap"]=float(w@(reference.ravel()-pub))
    measure["original_row_residual"]=float((original@pub-all_rhs).max())
    result["owner_generation"]=measure
    from scipy.optimize import linprog
    diagnostics={}
    for name,mat,limit in (("packed64",H,b),("packed32",H.astype("f").astype(float),b.astype("f").astype(float))):
        checked=linprog(-costs.astype(float),A_ub=mat,b_ub=limit,bounds=(0.,1.),method="highs-ds",
                        options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
        diagnostics[name]=float(w@reference.ravel()+checked.fun) if checked.success else checked.message
    result["oracle_gaps"]=diagnostics
    if not result["stats"][0] and not result["device_status"][2]:
        x=T@y
        result.update(original_residual=float((original@x-all_rhs).max()),
                      original_objective_gap=float(w@(reference.ravel()-x)))
    return result
