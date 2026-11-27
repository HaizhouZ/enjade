"""Frozen Franka mesh rows, geometric sweep audit and reference LP."""
import json

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack


def pair_rows(pairs, coeff, normals, chord, owners, caps, gamma, soft_only=False):
    row_ids, col_ids, values, bounds, keys = [], [], [], [], []
    pairs = np.asarray(pairs)
    ids = pairs[:,1:]
    vt = pairs[:,0] == 0
    ns = len(caps)-10
    for side in range(4):
        left = np.where(vt,0,side//2)
        right = np.where(vt,min(3,side+1),2+side%2)
        idx = np.arange(len(pairs))
        u, v = ids[idx,left], ids[idx,right]
        soft = (u<ns)&(v<ns)
        ix = idx[(soft == soft_only)&((~vt)|(side<3))]
        u, v = u[ix], v[ix]
        if soft_only:
            va, vb = -coeff[ix,4+left[ix]], -coeff[ix,4+right[ix]]
            h = gamma*coeff[ix,side].astype(float)
        else:
            va = -np.einsum('ij,ij->i',normals[ix],chord[u])
            vb = np.einsum('ij,ij->i',normals[ix],chord[v])
            h = np.maximum(0.,(np.float32(gamma)*coeff[ix,side]).astype(float)-8e-7)
        ca = np.where(u<ns,u+10,owners[u])
        cb = np.where(v<ns,v+10,owners[v])
        top = np.where(ca==cb,np.maximum(0,va+vb)*caps[ca],
                       np.maximum(0,va)*caps[ca]+np.maximum(0,vb)*caps[cb])
        keep = top>h
        rid = sum(map(len,bounds))+np.arange(keep.sum())
        row_ids.extend([rid,rid])
        col_ids.extend([ca[keep],cb[keep]])
        values.extend([va[keep],vb[keep]])
        bounds.append(h[keep])
        keys.append(pair_key(pairs[ix[keep]]))
    b = np.concatenate(bounds)
    A = coo_matrix((np.concatenate(values),(np.concatenate(row_ids),np.concatenate(col_ids))),
                   shape=(len(b),len(caps))).tocsr()
    return A,b,np.unique(np.concatenate(keys))


def pair_key(pairs):
    key = pairs[:,0].astype(np.int64)
    for column in pairs[:,1:].T:
        key = 4096*key+column
    return key


def sweep(z, chord, keys):
    q,own,tri,edge = z['xyz'].astype(float),z['own'],z['tri'],z['edges'][:,2:]
    groups = {g:np.zeros(5,dtype=int) for g in ('cloth/cloth','cloth/arm','arm/arm')}
    found = []
    for vt in (True,False):
        for idx in np.array_split(np.flatnonzero((z['primary']<len(tri))==vt),16):
            i,j = z['primary'][idx],z['secondary'][idx]
            a,b = (j[:,None],tri[i]) if vt else (edge[i-len(tri)],edge[j])
            axis = z['axis'][idx].astype(float)
            def interval(vertices):
                base = np.einsum('nvd,nd->nv',q[vertices],axis)
                move = np.einsum('nvd,nd->nv',chord[vertices],axis)
                return (base+np.minimum(0,move)).min(1),(base+np.maximum(0,move)).max(1)
            lo,hi = interval(a)
            blo,bhi = interval(b)
            dist = np.maximum(lo-bhi,blo-hi)
            l1 = abs(axis).sum(1)
            now = float(z['settings'][1])*np.linalg.norm(axis,axis=1)+2e-6*np.maximum(1,l1)
            cache = now+2*float(z['slack'])*l1
            source = pair_key(np.column_stack((np.full(len(i),int(not vt)),a,b)))
            active = np.isin(source,keys)
            found.append(source[active])
            oa,ob = own[a[:,0]],own[b[:,0]]
            columns = np.column_stack((np.ones(len(i)),dist<=now,dist<=cache,active,(dist<=cache)|active))
            for name,mask in [('cloth/cloth',(oa<0)&(ob<0)),('cloth/arm',(oa<0)^(ob<0)),('arm/arm',(oa>=0)&(ob>=0))]:
                groups[name] += columns[mask].sum(0).astype(int)
    np.testing.assert_array_equal(np.unique(np.concatenate(found)),keys)
    return {k:dict(zip(('source','geometry','geometry_cache','nonredundant_pair','cache_union'),map(int,v))) for k,v in groups.items()}


def frozen(out):
    from check_maximal_scalar_dat import FR, FR_MODEL,read,weights,joint_rows,solve,errors
    z = read(FR/'pairs-1135.npz')
    s = read(FR/'lp-1135-sources.npz')
    old = read(FR/'lp-1135-0.npz')
    model = read(FR_MODEL)
    meta = json.loads(str(model['metadata']))
    qa,qt = z['anchor'].astype(float),z['trial'].astype(float)
    delta = qt-qa
    own = z['own']
    ns = len(old['caps'])
    chord = z['chord'].astype(float)
    bd = delta[own[ns:]]
    rigid = bd[:,:3]+np.einsum('ni,nij->nj',z['points'],bd[:,3:].reshape(-1,3,3))
    np.testing.assert_allclose(rigid,chord[ns:],atol=1e-7,rtol=0)
    chord[ns:] = rigid
    np.testing.assert_array_equal(s['positions'],z['xyz'])
    caps = np.r_[0.,np.ones(9),old['caps']]
    gamma = float(old['gamma'])
    mixed,h,mk = pair_rows(s['pairs'],s['coeff'],s['g'][:,:3],chord,own,caps,gamma)
    soft,t,sk = pair_rows(old['pairs'],old['coeff'],None,chord,own,caps,gamma,True)
    # All rigid vertices have redundant ground rows at these endpoints.
    gap = s['positions'][ns:,2]-model['collision_thickness'][ns:]
    assert (np.maximum(0,-rigid[:,2])<=np.maximum(0,gamma*np.maximum(0,gap-8e-7)-8e-7)).all()
    assert np.array_equal(model['planes'], [[0,0,1,0]])
    H = vstack((mixed,soft)).tocsr()
    h = np.r_[h,t]
    w = np.r_[weights(meta,delta),model['particle_mass'][:ns]*(chord[:ns]**2).sum(1)]
    groups = sweep(z,chord,np.union1d(mk,sk))
    old_motion = np.einsum('bjd,j->bd',s['path'].astype(float),old['solution'][:9])
    old_proj = (weights(meta,delta+old_motion)-weights(meta,delta-old_motion)).sum()/(4*w[:10].sum())
    results = dict(groups=groups,mesh_rows=H.shape[0],joint_reference_body_progress=float(old_proj),
                   original_joint_factors=old['solution'][:9].tolist(),
                   body_sweep_mm=[float(1000*np.linalg.norm(chord[own==i],axis=1).max()) for i in range(10)],
                   joint_sweep_mm=[float(1000*z['coverage'][own==i,-1].max()) for i in range(10)],tolerances={})
    for mm in (.001,.1,1.):
        J,j,polys = joint_rows(meta,qa,qt,mm/1000,.01)
        old_polys = joint_rows(meta,qa,qa+old_motion,mm/1000,.01)[2]
        Jpad = hstack((J,csr_matrix((len(j),ns)))).tocsr()
        A,b = vstack((Jpad,H)).tocsr(),np.r_[j,h]
        a = solve(A,b,caps,w)
        a2 = solve(A,b,caps,w,'highs-ipm')
        np.testing.assert_allclose(w@a,w@a2,rtol=1e-8,atol=1e-13)
        free = solve(J,j,caps[:10],w[:10])
        for step in np.linspace(0,1,11):
            assert errors(polys,a[:10]*step)['excess']<2e-9
        results['tolerances'][str(mm)] = dict(body=float(w[:10]@a[:10]/w[:10].sum()),
                cloth=float(w[10:]@a[10:]/w[10:].sum()),body_upper_without_contact=float(w[:10]@free/w[:10].sum()),
                alpha=a[:10].tolist(),anchor=errors(polys,np.zeros(10)),trial=errors(polys,np.ones(10)),
                accepted=errors(polys,a[:10]),reference=errors(old_polys,np.ones(10)))
    (out/'franka.json').write_text(json.dumps(results,indent=2))


def constraint_generation(A, b, caps, weights):
    """Price every saved row. Unused columns attain their box optima exactly."""
    from scipy.optimize import linprog
    from time import perf_counter

    start = perf_counter()
    A = A.tocsr()
    chosen = np.zeros(len(b), dtype=bool)
    x = caps.copy()
    dual = np.zeros(len(b))
    history = []
    while True:
        violation = A @ x - b
        pending = np.flatnonzero((violation > 2e-9) & ~chosen)
        if not len(pending):
            break
        # Include the worst row for each column to avoid retaining duplicate contacts.
        best = np.full(len(x), -1, dtype=int)
        for row in pending[np.argsort(violation[pending], kind='stable')]:
            best[A.indices[A.indptr[row]:A.indptr[row + 1]]] = row
        chosen[best[best >= 0]] = True
        selected = A[chosen]
        cols = np.unique(selected.indices)
        result = linprog(-weights[cols], A_ub=selected[:, cols], b_ub=b[chosen],
                         bounds=np.c_[np.zeros(len(cols)), caps[cols]], method='highs-ds',
                         options={'primal_feasibility_tolerance': 1e-9,
                                  'dual_feasibility_tolerance': 1e-9})
        assert result.success, result.message
        x[cols] = result.x
        dual[chosen] = -result.ineqlin.marginals
        history.append(dict(violated=len(pending), rows=int(chosen.sum()), columns=len(cols)))
    upper = b @ dual + caps @ np.maximum(weights - A.T @ dual, 0.)
    gap = float(upper - weights @ x)
    excess = float(violation.max(initial=0.))
    assert dual.min() >= -1e-12 and abs(gap) < 1e-6 and excess <= 2e-9
    return x, dict(rounds=history, normalized_violation=excess, dual_gap=gap,
                   cpu_seconds=perf_counter()-start)


def axis_frozen(out):
    """Price all saved geometric source rows, including the previously inactive pairs."""
    from scipy.sparse.csgraph import connected_components
    from check_maximal_scalar_dat import FR, FR_MODEL, read, solve, body_axis_weights, joint_rows
    from maximal_scalar.axis_joints import axis_joint_system
    z=read(FR/'pairs-1135.npz');s=read(FR/'lp-1135-sources.npz');old=read(FR/'lp-1135-0.npz')
    model=read(FR_MODEL);meta=json.loads(str(model['metadata']))
    qa,qt=z['anchor'].astype(float),z['trial'].astype(float)
    ns,nb=len(old['caps']),len(qa)
    same=np.r_[np.arange(ns)+nb,z['own'][ns:]]
    chord=z['chord'].astype(float)
    n=3*(ns+nb)
    caps=np.ones((ns+nb,3));caps[0]=0.;caps[nb:,2]=old['caps']
    soft_d2=chord[:ns]**2; total=soft_d2.sum(axis=1,keepdims=True)
    weights=np.r_[body_axis_weights(meta,qt-qa),
                  np.divide(soft_d2,total,out=np.zeros_like(soft_d2),where=total>0).ravel()]
    matrices=[];budgets=[]; tested=0
    for h in range(4):
        for idx in np.array_split(np.arange(len(s['pairs'])),32):
            src=s['pairs'][idx];edge=src[:,0]!=0
            use=edge|(h<3)
            idx=idx[use];src=src[use];edge=edge[use]
            i=np.arange(len(idx))
            va=src[i,1+np.where(edge,h//2,0)]
            vb=src[i,1+np.where(edge,2+h%2,min(h+1,3))]
            a,b=same[va],same[vb];normal=s['g'][idx,:3].astype(float)
            ca=-normal*chord[va];cb=normal*chord[vb]
            budget=float(old['gamma'])*s['coeff'][idx,h].astype(float)
            # The saved mixed-contact scalar experiment subtracted this FP32 geometry allowance.
            rigid=(va>=ns)|(vb>=ns)
            budget[rigid]=np.maximum(0.,budget[rigid]-8e-7)
            top=np.where((a==b)[:,None], np.maximum(0.,ca+cb)*caps[a],
                         np.maximum(0.,ca)*caps[a]+np.maximum(0.,cb)*caps[b]).sum(axis=1)
            select=top>budget
            tested+=len(idx)
            if not select.any():continue
            cols=np.c_[3*a[select,None]+np.arange(3),3*b[select,None]+np.arange(3)]
            vals=np.c_[ca[select],cb[select]]
            m=len(cols)
            matrices.append(csr_matrix((vals.ravel(),cols.ravel(),np.arange(0,6*m+1,6)),shape=(m,n)))
            budgets.append(budget[select])
    mesh=vstack(matrices).tocsr();mesh.sum_duplicates();mesh.eliminate_zeros()
    J,j=axis_joint_system(meta,qa,qt,.0001,.01)
    A=vstack((mesh,hstack((csr_matrix(J),csr_matrix((len(j),3*ns)))))).tocsr()
    budget=np.r_[np.concatenate(budgets),j]
    x=solve(A,budget,caps.ravel(),weights)
    dual=solve(A,budget,caps.ravel(),weights,'highs-ipm')
    np.testing.assert_allclose(weights@x, weights@dual,rtol=1e-8,atol=1e-8)
    tA=A.maximum(0.)@caps.ravel()>budget
    binding=A[tA].copy();binding.eliminate_zeros()
    active=np.unique(binding.indices)
    pattern=binding[:,active].astype(bool)
    comps,labels=connected_components(pattern.T@pattern,directed=False)
    components=sorted(np.bincount(labels).tolist(),reverse=True)
    owner_scale=x[:3*nb].reshape(nb,3)
    joint_excess=0.
    _,_,initial=joint_rows(meta,qa,qa,.0001,.01)
    for step in np.linspace(0.,1.,9):
        accepted=qa+step*(qt-qa)*np.tile(owner_scale,(1,4))
        _,_,actual=joint_rows(meta,accepted,accepted,.0001,.01)
        for base,row in zip(initial,actual):
            value=np.linalg.solve(row[5],row[2])[:2] if row[-1]=='slide' else row[2]
            joint_excess=max(joint_excess,float(np.max(np.abs(value)-base[-2])))
    assert joint_excess < 2e-9
    from scipy.optimize import linprog
    scale=np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(),abs(budget))
    scale[scale==0]=1.
    dual_info=linprog(-weights,A_ub=A.multiply((1/scale)[:,None]),b_ub=budget/scale,
                      bounds=np.c_[np.zeros(n),caps.ravel()],method='highs-ds',
                      options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert dual_info.success
    np.testing.assert_allclose(dual_info.fun,-weights@x,rtol=1e-9)
    interior=(dual_info.x>1e-7)&(dual_info.x<caps.ravel()-1e-7)
    supporting=abs(dual_info.ineqlin.marginals)>1e-10
    support=A[supporting].copy()
    support.eliminate_zeros()
    support_cols=np.unique(support.indices)
    connectivity=support[:,support_cols].astype(bool)
    _,dual_components=connected_components(connectivity.T@connectivity,directed=False)
    generated, generation = constraint_generation(A.multiply((1/scale)[:,None]),budget/scale,caps.ravel(),weights)
    np.testing.assert_allclose(weights@generated,weights@x,rtol=0,atol=1e-6)
    generation["different_ratio_count"]=int((abs(generated-x)>1e-6).sum())
    results=dict(constraint_generation=generation,variables_away_from_upper=int((dual_info.x<caps.ravel()-1e-7).sum()),
                 interior_variables=int(interior.sum()),supporting_rows=int(supporting.sum()),
                 supporting_columns=len(support_cols),
                 largest_dual_components=sorted(np.bincount(dual_components).tolist(),reverse=True)[:10],
                 source_pairs=len(s['pairs']),original_endpoint_rows=tested,mesh_rows=len(np.concatenate(budgets)),
                 joint_rows=len(j),variables=n,coupled_columns=len(active),connected_component_sizes=components,
                 other_source_pairs_excluded_from_claim=True,objective=float(weights@x),
                 objective_gap=float(abs(weights@(x-dual))),residual=float((A@x-budget).max()),
                 joint_excess=joint_excess)
    (out/'axis-franka.json').write_text(json.dumps(results,indent=2))
