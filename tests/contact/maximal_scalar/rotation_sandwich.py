"""Eager FP64 live reference for signed rigid angular corrections on the sandwich."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from spatial_rotation import basis_and_bounds, velocity_basis
import shared_scenes as sc


def run(out, motion, angular_pulse=None, vertex_plane=False, switch_frame=None):
    from cartesian_points import CartesianPoints, LIBRARY
    from point_support import search_kernels

    out.mkdir(parents=True, exist_ok=False)
    mesh=sc.fr.Model.load(sc.SANDWICH)
    library=LIBRARY.with_name('libbody_cartesian.so')
    sources=[__file__,Path(__file__).with_name('spatial_rotation.py'),sc.SANDWICH,
             library,library.with_name('body_box_support.so'),Path(__file__).with_name("cartesian_points.py")]
    velocity=motion=="velocity"
    if motion=="scalar" or velocity: sources.append(LIBRARY)
    with sc.ExperimentRecord(out,sources) as rec:
        with search_kernels(library.parent,'body_box_support'):
            sim=sc.fr.Simulation([mesh],dt=.01,sweeps=20,gravity=(0,0,-9.81),cache_capacity=16384,
                 solver_options=sc.fr.SolverSettings(inner=10,linesearch=True,joint_dat=False,
                                                     dat_max_passes=8,affine_bodies=True))
        mesh.save(out/'model.npz')
        rec.case('sandwich-fp64-'+motion,sim,out/'model.npz')
        solver=sim.solvers[0]; dat=solver.dat
        base=CartesianPoints(solver,mesh,LIBRARY if velocity else library)
        native=CartesianPoints(solver,mesh,LIBRARY) if motion=="scalar" else None
        bounded_spin=motion=="bounded-spin"
        packed_full=[1.,0.,0.,0.]+[float(bounded_spin)]*3
        if velocity: packed_full=np.ones(7)
        paired=[]
        witnesses=[]
        g=solver.integration
        rigid=solver.body_transition.data
        ns,nb=mesh.soft_vertex_count,len(mesh.bodies)
        owner=np.asarray(mesh.data.vertex_body)
        indices=[np.flatnonzero(owner==i) for i in range(nb)]
        n=3*ns+7*nb
        header=dat.candidates.I.numpy()[0]
        pair_offset=header[sc.Field.dat_candidates]
        gamma=base.simplex.q.gamma
        if vertex_plane:
            thickness=np.asarray(mesh.data.collision_thickness)
            offset=int(header[sc.Field.reference])
            mask=int(header[sc.Field.collision_vertex_mask])
            enabled=(header[mask:mask+len(owner)]!=0 if mask else np.ones(len(owner),dtype=bool))
        matrices=[]; supports=[]
        for body in mesh.bodies:
            if velocity:
                supports.append(np.asarray(body.points))
                continue
            I=np.asarray(body.inertia)
            moment=np.trace(I)/2*np.eye(3)-I
            eig,Q=np.linalg.eigh(moment/body.mass)
            mass_points=Q.T*np.sqrt(3*eig[:,None])
            supports.append(np.vstack((body.points,mass_points,-mass_points)))
            matrices.append(moment)
        result=dict(rigid_motion=motion,translation_optimal=0,rotation_improves=0,max_gain=0.,vertex_plane=vertex_plane,plane_owner_caps_checked=0,calls=0, limited=0, max_published_stretch=0., max_row_violation=0.,
                    max_published_pose_error=0., max_vertex_box_excess=0.)
        initial_motion=motion
        final_motion=[]
        reference_start=int(header[sc.Field.reference])
        result["switch_frame"]=switch_frame
        def refine():
            frame_number=result["calls"]//21+1
            motion=initial_motion
            if switch_frame is not None and frame_number>=switch_frame:
                motion="translation" if initial_motion=="prefer-translation" else "prefer-translation"
            base.header()
            layout=dat.candidates.I.numpy()[0]
            count=int(layout[sc.Field.candidate_count])
            pairs=layout[pair_offset:pair_offset+5*count].reshape(-1,5)
            geometry=dat.candidates.Geometry.numpy()[0,:count,:3].astype(float)
            coeff=dat.candidates.Coefficients.numpy()[0,:count].astype(float)
            caps=dat.iteration.Caps.numpy()[0].astype(float)
            delta=g.displacement.numpy()[0].astype(float)
            qa=rigid.anchor.numpy()[0].astype(float); qt=rigid.trial.numpy()[0].astype(float)
            chord=qt-qa
            if vertex_plane:
                plane=dat.plane_data.table.numpy()[0,0]
                assert dat.plane_count==1 and np.array_equal(plane[:3],[0.,0.,1.]), (dat.plane_count,plane.tolist())
                reference=g.scalars[0,offset:offset+3*len(owner)].numpy().reshape(-1,3)
                curve=dat.body.curve.numpy()[0]
                assert np.all(curve[ns:len(owner),3]==0.), "Affine vertex sweep must be straight"
                gap=reference[:,2]-plane[7]-thickness
                closing=-curve[:len(owner),2]
                limited=enabled & (gap>=0.) & (closing>gap)
                per_vertex=np.ones(len(owner))
                per_vertex[enabled & (gap<0.)]=0.
                root=gap[limited]/closing[limited]
                per_vertex[limited]=np.maximum(0.,np.minimum(gamma*root,root-1e-3))
            # Each vertex exposes its three components as linear forms on at most seven columns.
            cols=np.zeros((len(owner),7),dtype=int)
            local=np.zeros((len(owner),3,7))
            cols[:ns,:3]=3*np.arange(ns)[:,None]+np.arange(3)
            for k in range(3): local[:ns,k,k]=delta[:ns,k]
            costs=np.zeros(n)
            energy=np.sum(delta[:ns]**2,axis=1,keepdims=True)
            costs[:3*ns]=np.divide(delta[:ns]**2,energy,out=np.zeros_like(delta[:ns]),where=energy>0).ravel()
            cap=np.ones((ns,3));cap[:,2]=caps[:ns]
            translation=(0.,0.) if motion=="scalar" else (None,None)
            angular=(None,None) if motion in ("angular","prefer-translation") else (0.,0.)
            if bounded_spin: angular=(0.,1.)
            bounds=[(0.,v) for v in cap.ravel()]+([(0.,1.)]+[translation]*3+[angular]*3)*nb
            if velocity: bounds=[(0.,v) for v in cap.ravel()]+[(0.,1.)]*(7*nb)
            A=[];rhs=[]; bases=[]
            for b,vs in enumerate(indices):
                sl=slice(3*ns+7*b,3*ns+7*(b+1))
                basis,rows,budget=(velocity_basis(qa[b],qt[b],supports[b]) if velocity else
                                   basis_and_bounds(qa[b],qt[b],supports[b],bounded_spin))
                bases.append(basis)
                # Vertical movement of each endpoint may use only the accepted ground budget.
                budget=budget.reshape(2,-1,3)
                if vertex_plane:
                    np.testing.assert_allclose(per_vertex[vs].min(),caps[len(owner)+b],atol=5e-7)
                    budget[:,:len(vs),2]*=per_vertex[vs]
                    result["plane_owner_caps_checked"]+=1
                else:
                    budget[:,:,2]*=caps[len(owner)+b]
                cols[vs]=np.arange(sl.start,sl.stop)
                local[vs]=rows[:3*len(vs)].reshape(-1,3,7)
                np.testing.assert_allclose(local[vs]@packed_full,delta[vs],rtol=0,atol=2e-7)
                A.append(hstack((csr_matrix((len(rows),sl.start)),csr_matrix(rows),
                                 csr_matrix((len(rows),n-sl.stop)))))
                rhs.append(budget.ravel())
                if velocity:
                    costs[sl]=1/7
                    continue
                d=chord[b]; mass_d=np.r_[mesh.bodies[b].mass*d[:3],(matrices[b]@d[3:].reshape(3,3)).ravel()]
                if d@mass_d>0: costs[sl]=basis@mass_d/(d@mass_d)
                else: costs[sl.start]=1.
            edge=pairs[:,0]!=0
            ix,h=np.where(edge[:,None] | (np.arange(4)<3))
            va=pairs[ix,1+np.where(edge[ix],h//2,0)]
            vb=pairs[ix,1+np.where(edge[ix],2+h%2,1+h)]
            vals=np.c_[-np.einsum('ij,ijk->ik',geometry[ix],local[va]),np.einsum('ij,ijk->ik',geometry[ix],local[vb])]
            mat=coo_matrix((vals.ravel(),(np.repeat(np.arange(len(ix)),14),np.c_[cols[va],cols[vb]].ravel())),
                           shape=(len(ix),n)).tocsr()
            A.append(mat); rhs.append(gamma*coeff[ix,h])
            A=vstack(A).tocsr(); A.eliminate_zeros(); rhs=np.concatenate(rhs)
            x=np.r_[cap.ravel(),np.tile(packed_full,nb)]
            if (A@x-rhs).max()>1e-13:
                scale=np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(),abs(rhs));scale[scale==0]=1.
                normal=A.multiply((1/scale)[:,None]).tocsr()
                def opt(box):
                    for method,presolve in (('highs-ds',True),('highs-ipm',True),('highs-ds',False)):
                        sol=linprog(-costs,A_ub=normal,b_ub=rhs/scale,bounds=box,method=method,
                                    options={'presolve':presolve,'primal_feasibility_tolerance':1e-9,
                                             'dual_feasibility_tolerance':1e-9})
                        if sol.success: return sol
                    np.savez_compressed(out/'failed-lp.npz',data=normal.data,indices=normal.indices,
                              indptr=normal.indptr,shape=normal.shape,rhs=rhs/scale,objective=costs,caps=cap)
                    raise ValueError(f"call {result['calls']}, minimum rhs {rhs.min()}: {sol.message}")
                solved=opt(bounds)
                x=solved.x
                if motion=="prefer-translation":
                    restricted=bounds.copy()
                    for b in range(nb):
                        start=3*ns+7*b+4
                        restricted[start:start+3]=[(0.,0.)]*3
                    no_turn=opt(restricted)
                    gain=float(costs@(x-no_turn.x))
                    assert gain>=-1e-8
                    call=result['calls']+1
                    if gain>1e-9 and call<=12*21:
                        dx=x-no_turn.x
                        dv=np.einsum('vij,vj->vi',local,dx[cols])
                        v=int(np.linalg.norm(dv[:ns],axis=1).argmax())
                        corrections=[]
                        for b,vs in enumerate(indices):
                            mid=(qa[b,3:]+qt[b,3:]).reshape(3,3).T*.5
                            start=3*ns+7*b
                            incremental=(x[start+4:start+7]@bases[b][4:,3:]).reshape(3,3).T
                            spin=np.linalg.solve(mid.T,incremental.T).T
                            corrections.append(dict(owner=b,angular_degrees=np.rad2deg(spin[[2,0,1],[1,2,0]]).tolist(),
                                com_difference_mm=(1000*(dx[start:start+7]@bases[b][:,:3])).tolist(),
                                max_surface_difference_mm=float(1000*np.linalg.norm(dv[vs],axis=1).max())))
                        # Rank mixed cloth/body rows by the change in projected relative displacement.
                        mixed=(owner[va]<0)!=(owner[vb]<0)
                        shadow=no_turn.ineqlin.marginals[-len(ix):]
                        relevant=np.flatnonzero(mixed & (abs(shadow)>1e-10))
                        difference=mat@dx
                        rows=[]
                        for row in relevant[np.argsort(abs(difference[relevant]))[-3:][::-1]]:
                            rows.append(dict(kind="EE" if edge[ix[row]] else "VT",pair=pairs[ix[row],1:].tolist(),
                                endpoint=[int(va[row]),int(vb[row])],normal=geometry[ix[row]].tolist(),
                                closing_difference_mm=float(1000*difference[row])))
                        witnesses.append(dict(frame=(call-1)//21+1,outer=(call-1)%21,call=call,
                            gain=gain,soft_gain=float(costs[:3*ns]@dx[:3*ns]),
                            body_gain=float(costs[3*ns:]@dx[3*ns:]),body=corrections,
                            cloth_vertex=v,cloth_delta_mm=(1000*dv[v]).tolist(), rows=rows))
                    enable=(angular_pulse is None or angular_pulse==call or
                            (angular_pulse<0 and -angular_pulse!=call))
                    if gain<=1e-9 or not enable:
                        x=no_turn.x
                        result['translation_optimal']+=1
                    else:
                        result['rotation_improves']+=1
                        result['max_gain']=max(result['max_gain'],gain)
                result['limited']+=1
            v=float((A@x-rhs).max())
            assert v<1e-8
            result['max_row_violation']=max(result['max_row_violation'],v)
            result['calls']+=1
            if native is not None and 11*21 < result['calls'] <= 12*21:
                native.solve()
                reference=native.alpha.numpy().astype(float)
                packed=np.zeros(n)
                packed[:3*ns]=reference[:3*ns]
                packed[3*ns::7]=reference[3*ns:]
                change=x-packed
                paired.append(dict(call=result['calls'], original_row_excess=float((A@packed-rhs).max()),
                                   objective_difference=float(costs@change),
                                   soft_max_step_mm=float(np.max(abs(change[:3*ns].reshape(ns,3)*delta[:ns]))*1000),
                                   body_ratio_delta=change[3*ns::7].tolist()))
            scales=x[:3*ns].reshape(-1,3)
            if frame_number==200:
                ref=g.scalars[0,reference_start:reference_start+3*ns].numpy().reshape(ns,3)
                point=int(ref[:,2].argmax())
                d=delta[:ns]; accepted=scales*d
                final_motion.append(dict(outer=(result["calls"]-1)%21,peak_vertex=point,
                    peak_z_mm=float(1000*ref[point,2]),trial_z_mm=float(1000*d[point,2]),
                    accept_z_mm=float(1000*accepted[point,2]),
                    max_trial_mm=float(1000*np.linalg.norm(d,axis=1).max()),
                    max_rejected_mm=float(1000*np.linalg.norm(d-accepted,axis=1).max())))
            g.displacement[0,:ns].copy_((scales*delta[:ns]).astype('f'))
            steps=np.einsum('ib,ibk->ik',x[3*ns:].reshape(nb,7),bases)
            rigid.motion[0].copy_(steps.astype('f'))
            dat.iteration.Next[0,:ns].fill_(1.)
            dat.iteration.Next[0,len(owner):len(owner)+nb].fill_(1.)
            nonlocal expected
            expected=qa+steps
            point_step=np.einsum('vij,vj->vi',local,x[cols])
            excess=max((point_step-np.maximum(delta,0.)).max(),(np.minimum(delta,0.)-point_step).max())
            result['max_vertex_box_excess']=max(result['max_vertex_box_excess'],float(excess))
            assert excess<2e-7
        expected=None
        solver.dat._refine=refine
        accept=solver.accept
        def check(reset):
            accept(reset)
            q=rigid.anchor.numpy()[0]
            np.testing.assert_allclose(q,expected,rtol=2e-7,atol=3e-8)
            result['max_published_pose_error']=max(result['max_published_pose_error'],float(abs(q-expected).max()))
            sv=np.linalg.svd(q[:,3:].reshape(-1,3,3),compute_uv=False)
            result['max_published_stretch']=max(result['max_published_stretch'],float(abs(sv-1).max()))
        solver.accept=check
        world=sim.worlds[0]; frames=[world.positions().copy()]
        for frame in range(200):
            sim.step(); frames.append(world.positions().copy())
            if frame in (11,29,199):
                print(frame+1, np.ptp(frames[-1][:ns,2])*1000, flush=True)
        assert result['calls']==4200 and np.isfinite(frames).all()
        result['cloth_height_mm']={i:float(1000*np.ptp(frames[i][:ns,2])) for i in (12,30,200)}
        np.savez_compressed(out/'trajectory.npz',q=frames)
        if witnesses: (out/'angular-witness.json').write_text(json.dumps(witnesses,indent=2))
        (out/'last-frame-motion.json').write_text(json.dumps(final_motion,indent=2))
        result['angular_pulse']=angular_pulse
        if paired: (out/'same-input.json').write_text(json.dumps(paired,indent=2))
        (out/'run.json').write_text(json.dumps(result,indent=2))
