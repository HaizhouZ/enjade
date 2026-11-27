"""Freeze the native contact solve during the first-fold edge lift."""
import json
import numpy as np
from scipy.sparse import diags, save_npz
from scipy.sparse.linalg import splu
from run_bulk_inverse import matrix
from shared_scenes import Field


def cloth_rhs_components(s, model, dt, b):
    """Split the assembled cloth RHS with the native element and contact weights."""
    g,d=s.integration,s.assembly.data
    ns=s.joint_acceptance.soft_count
    pos=g.positions[0].numpy()
    offsets=s.assembly.material.offsets.numpy()
    inc=s.assembly.material.incidence.numpy()
    codes=inc[:offsets[ns]]
    els=codes//4
    vertex=np.repeat(np.arange(ns),np.diff(offsets[:ns+1]))
    forces=d.forces.numpy()
    components={}
    for name,mask in [('membrane',els<s.assembly.local.plan.tri_count),('bend',els>=s.assembly.local.plan.tri_count)]:
        total=np.zeros((ns,3))
        for k in range(3):
            np.add.at(total[:,k],vertex[mask],forces[(codes[mask]%4)*3+k,els[mask]])
        components[name]=total
    addr=int(g.integers[0,Field.inertia].item())
    target=g.scalars[0,addr:addr+ns*3].numpy().reshape(ns,3)
    inertia=(target-pos[:ns])*np.asarray(model.data.particle_mass[:ns])[:,None]/dt**2
    h=s.contact.history
    slots=h.rows[0,:int(g.status[0,1].item())].numpy()
    slots=slots[slots>=0]
    packet=s.assembly.contact_inputs[0].numpy()[slots]
    ids=packet[:,:4].copy().view(np.int32)
    weights=packet[:,4:8]
    mesh=np.zeros((ns,3))
    for col in range(4):
        v=ids[:,col]; use=(v>=0)&(v<ns)&(weights[:,col]!=0)
        np.add.at(mesh,v[use],weights[use,col,None]*packet[use,8:11])
    components.update(inertia=inertia,mesh=mesh)
    components['plane']=b[:ns*3].reshape(ns,3)-sum(components.values())
    return components,target,h,slots,packet


def inspect_frame(sim, model, run, prefix, reference, mode, out, cloth_floor_delta=None):
    s=sim.solvers[0]
    g,d,j=s.integration,s.assembly.data,s.joint_acceptance
    if mode in ('unload-window', 'unload-frame', 'unload-control'):
        return inspect_unloading(sim, model, run, prefix, reference, mode, out)
    solve,accept=s.pcg.solve,s.accept
    ns,dt=j.soft_count,sim.dt
    snapshots=[]
    tail=[]
    dat_stages=[]
    settled=mode in ("settle","continue")
    sweeps=sim.sweeps
    floor_delta = np.load(cloth_floor_delta) if cloth_floor_delta else None
    if floor_delta is not None:
        assert floor_delta.shape == (ns,) and np.all(np.isfinite(floor_delta))
    def inspect_solve():
        A,M,free=matrix(d)
        A=A[free][:,free].tocsc()
        b=d.rhs.numpy()
        pos=g.positions[0].numpy()
        short=settled and len(snapshots)>=5
        components,target,h,slots,packet=cloth_rhs_components(s,model,dt,b)
        history=s.pcg.history.numpy().reshape(-1)
        solve()
        x=d.solution.numpy().reshape(-1)
        residual=d.residual.numpy().reshape(-1)
        err=np.linalg.norm(b[free]-A@x[free]-residual[free])/max(np.linalg.norm(b[free]),1.e-30)
        assert err<1e-3,err
        k=len(snapshots)
        factor=splu(A,permc_spec='MMD_AT_PLUS_A')
        direct=factor.solve(b[free])
        s0=dict(rhs=b,free=free,trial_before=pos,anchor=g.anchor[0].numpy(),target=target,
                plane_table=s.plane_table.numpy(),plane_state=s.plane.data.state.numpy(),
                plane_compliance=s.plane.data.compliance.numpy(),
                basis=d.body_basis.numpy()[0],rigid_local=j.rigid.points.numpy()[:,:,0],
                mesh_history=h.data[0].numpy()[:,slots].T,
                native=x,history=history,direct=direct,decode_error=err,active=s.plane.data.active.numpy(),
                stiffness_packet=packet,normals=h.state[0].numpy()[slots,4:7],**components)
        published=None
        if mode in ('direct','settle') or (mode=='direct4' and k==3) or (mode=='continue' and k>=5):
            published=direct
        if (mode.startswith('hold') or mode=='raise4') and int(mode[-1])==k+1:
            axes=[0,1] if mode.startswith('holdxy') else [2]
            dofs=[i for i in range(12) if i%3 in axes]
            C=np.zeros((len(dofs),len(free)))
            C[:,3*ns+9*12:3*ns+10*12]=s0['basis'][9,dofs,:]
            C=C[:,free]
            J=factor.solve(C.T)
            unchanged=x[free].astype(float)
            target=np.zeros(len(dofs))
            if mode=='raise4': target[0]=.001
            published=unchanged+J@np.linalg.solve(C@J,target-C@unchanged)
            assert np.max(np.abs(C@published-target))<1e-9
        if floor_delta is not None and int(mode[-1]) == k+1 and np.any(floor_delta):
            assert np.all(free[:3*ns])
            # Hold the native rigid direction, cloth loads and PCG defect fixed.
            change = np.zeros(3*ns)
            change[2::3] = floor_delta
            old = x[:3*ns].astype(float)
            cloth = (A[:3*ns,:3*ns] + diags(change)).tocsc()
            step = splu(cloth).solve(-change*old)
            assert np.max(np.abs(cloth@step + change*old)) < 1e-7
            modified = x.copy()
            modified[:3*ns] = old + step
            rr = np.zeros_like(b)
            rr[free] = b[free] - A@modified[free].astype(float)
            d.solution.copy_(modified.reshape(d.solution.shape))
            d.residual.copy_(rr.reshape(d.residual.shape))
            s.pcg.soft_result[:ns].copy_(modified[:3*ns].reshape(ns,3))
        if published is not None:
            xx=np.zeros_like(x);xx[free]=published
            rr=np.zeros_like(b);rr[free]=b[free]-A@xx[free].astype(float)
            d.solution.copy_(xx.reshape(d.solution.shape));d.residual.copy_(rr.reshape(d.residual.shape))
            s.pcg.soft_result[:ns].copy_(xx[:3*ns].reshape(ns,3))
            body=np.einsum('bij,bj->bi',d.body_basis.numpy()[0],xx[3*ns:].reshape(d.bodies,d.body_dofs))
            d.body_direction.copy_(body[None].astype(np.float32))
        if not short:
            save_npz(out/f'A{k+1}.npz',A)
            save_npz(out/f'M{k+1}.npz',M[free][:,free])
        snapshots.append({} if short else s0)
    def inspect_accept(reset):
        trial = g.trial[0].numpy()
        if not reset: snapshots[-1]['trial_after']=trial
        if mode in ('native','swap-dat'):
            dat_stages.append(dict(anchor=g.anchor[0].numpy(),trial=trial,body_anchor=j.rigid.anchor[0].numpy(),body_trial=j.rigid.trial[0].numpy()))
        accept(reset)
        if mode in ('native','swap-dat'):
            dat_stages[-1].update(accepted=g.anchor[0].numpy(),body_accepted=j.rigid.anchor[0].numpy())
        if not reset:
            snapshots[-1]['accepted']=g.anchor[0].numpy()
            edge=snapshots[-1]['accepted'][[1,42,83,124,166,1972],2]*1000
            tail.append(edge.tolist())
            if len(snapshots)<=5:
                np.savez_compressed(out/f'outer{len(snapshots)}.npz',**snapshots[-1])
            else:
                snapshots[-1].clear()
    try:
        s.pcg.solve,s.accept=inspect_solve,inspect_accept
        if settled: sim.sweeps=192
        run._frame()
    finally:
        sim.sweeps=sweeps
        s.pcg.solve,s.accept=solve,accept
    assert len(snapshots)==(192 if settled else sim.sweeps) and not run.result()['error']
    if dat_stages:
        np.savez_compressed(out/'dat-stages.npz',**{name:np.stack([r[name] for r in dat_stages]) for name in dat_stages[0]})
    run.state[1:2].fill_(prefix+1)
    run.launch(419-prefix)
    status=run.result()
    assert status['completed']==420 and not status['error'],status
    rec=run.records[0];points=rec.positions[:421].numpy();poses=rec.poses[:421].numpy()
    if mode=='native' or (floor_delta is not None and not np.any(floor_delta)):
        with np.load(reference) as z:
            np.testing.assert_array_equal(points,z['q'][:421]);np.testing.assert_array_equal(poses,z['pose'][:421])
    patch=points[:,[1,2,3,42,43,44,83,84,85]]
    hand=poses[180:420,7];local=np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),(patch[180:420].mean(1)-hand[:,:3])[...,None])[...,0]
    drift=float(np.linalg.norm(local-local[0],axis=1).max()*1000)
    (out/'outcome.json').write_text(json.dumps(dict(mode=mode,outer_z_mm=tail,top120_mm=float(patch[120,:,2].max()*1000),drift_mm=drift,edge_z_mm=(points[100:141,1,2]*1000).tolist())))


def unilateral_step(matrix_soft, native, coordinates, stiffness, force):
    """Hold PCG defect fixed and stop removing positive support at zero pressure."""
    factor = splu(matrix_soft.tocsc())
    unit = np.zeros((len(native), len(coordinates)))
    unit[coordinates, np.arange(len(coordinates))] = 1
    influence = factor.solve(unit)
    reduced = stiffness[:, None] * influence[coordinates]
    initial = stiffness * native[coordinates] - force
    correction = np.zeros(len(coordinates))
    for _ in range(40):
        excess = initial + reduced @ correction
        residual = correction - np.maximum(excess, 0)
        if np.max(np.abs(residual)) < 1e-9:
            break
        jacobian = np.eye(len(coordinates)) - (excess > 0)[:, None] * reduced
        step = np.linalg.solve(jacobian, residual)
        for halvings in range(20):
            candidate = correction - step * 0.5**halvings
            error = candidate - np.maximum(initial + reduced @ candidate, 0)
            if np.linalg.norm(error) < np.linalg.norm(residual):
                correction = candidate
                break
        else:
            raise ArithmeticError("Cloth unloading line search stalled")
    else:
        raise ArithmeticError("Unresolved cloth unloading residual")
    delta = influence @ correction
    check = matrix_soft @ delta
    check[coordinates] -= np.maximum(0, stiffness * (native+delta)[coordinates] - force)
    assert np.max(np.abs(check)) < 1e-7
    return delta, np.count_nonzero(correction > 1e-8)


def inspect_unloading(sim, model, run, prefix, reference, mode, out):
    solver = sim.solvers[0]
    plane = solver.plane.data
    data = solver.assembly.data
    original = solver.pcg.solve
    ns = solver.joint_acceptance.soft_count
    nodes = (41*np.arange(3)[:, None] + np.arange(5)).ravel()
    table = solver.plane_table.numpy()[0,0]
    assert ns == 41**2 and prefix < 150 and np.array_equal(table[:3], [0,0,1]) and table[9] == 0
    height = table[3] + np.asarray(model.data.collision_thickness)[nodes]
    records = []

    def probe():
        original()
        native = data.solution.numpy().reshape(-1)
        pos = solver.integration.positions[0].numpy()
        gap = (pos[nodes,2] - height).astype(float)
        compliance = plane.compliance[0].numpy()[nodes,0].astype(float)
        load = np.maximum(0, plane.state[0].numpy()[nodes,2,0].astype(float))
        scaled = compliance * load
        radius = np.hypot(gap, scaled)
        denom = np.where(radius > 0, radius, 1)
        w = np.where(radius > 0, 1 - gap/denom, 0)
        h = np.where(radius > 0, 1 - scaled/denom, 1)
        d = compliance*(1.01*h + .01*w*w)
        # FB value rationalized on the separated side.
        phi = np.where(gap > 0, -2*gap*scaled/np.where(radius+gap+scaled>0,radius+gap+scaled,1),
                       radius-gap-scaled)
        k = np.divide(w,d,out=np.zeros_like(w),where=d>0)
        f = load + np.divide(phi,d,out=np.zeros_like(w),where=d>0)
        valid = (plane.active[0].numpy()[nodes,0] != 0) & (k > 0) & (f >= 0)
        z = 3*nodes[valid]+2
        exposed = np.count_nonzero(k[valid]*native[z] > f[valid])
        corrected = 0
        edge_before = float(native[5]*1000)
        if exposed and (mode == 'unload-window' or (mode == 'unload-frame' and frame == prefix + 1)):
            A,_,free = matrix(data)
            assert np.all(free[:3*ns])
            delta,corrected = unilateral_step(A[:3*ns,:3*ns],native[:3*ns].astype(float),z,k[valid],f[valid])
            native[:3*ns] += delta
            data.solution.copy_(native.reshape(data.solution.shape))
            solver.pcg.soft_result[:ns].copy_(native[:3*ns].reshape(ns,3))
            residual = np.zeros_like(native)
            residual[free] = (data.rhs.numpy() - A @ native.astype(float))[free]
            data.residual.copy_(residual.reshape(data.residual.shape))
        records.append((frame,len(records)%sim.sweeps+1,int(exposed),int(corrected),edge_before,float(native[5]*1000)))
    solver.pcg.solve = probe
    try:
        for frame in range(prefix+1,151):
            run._frame()
            assert not run.result()['error']
            run.state[1:2].fill_(frame)
    finally:
        solver.pcg.solve = original
    assert len(records) == (150-prefix)*sim.sweeps
    run.launch(270)
    status = run.result()
    assert status['completed']==420 and not status['error']
    rec=run.records[0]
    q=rec.positions[:421].numpy()
    poses=rec.poses[:421].numpy()
    if mode=='unload-control':
        with np.load(reference) as source:
            np.testing.assert_array_equal(q,source['q'][:421])
            np.testing.assert_array_equal(poses,source['pose'][:421])
    patch=q[:,[1,2,3,42,43,44,83,84,85]]
    hand=poses[180:420,7]
    local=np.linalg.solve(hand[:,3:].reshape(-1,3,3).transpose(0,2,1),
                          (patch[180:420].mean(1)-hand[:,:3])[...,None])[...,0]
    drift=float(1000*np.linalg.norm(local-local[0],axis=1).max())
    np.savez_compressed(out/'unloading.npz',patch=patch,records=np.array(records))
    (out/'unloading.json').write_text(json.dumps(dict(prefix=prefix,mode=mode,completed=420,drift_mm=drift,
        edge_at_120_124_150_mm=(q[[120,124,150],1,2]*1000).tolist(),patch180_mm=float(1000*patch[180,:,2].max()),
        active_outers=sum(r[2]>0 for r in records),total_outers=len(records))))
