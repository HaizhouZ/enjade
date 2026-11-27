"""Check native LP objectives on the candidate's own first-grasp trajectory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from run import Scalar, fr, ROOT, SharedSimplex
from check_maximal_scalar_dat import read, joint_rows, weights, errors, solve
from maximal_scalar_franka import pair_rows
from vertex_lab.common.fields import Field


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--ref1135',action='store_true')
    cli.add_argument('--frame',type=int,help='Sample one frame on the experimental trajectory')
    cli.add_argument('--endpoint',action='store_true')
    cli.add_argument('--uniform',action='store_true')
    cli.add_argument('--compare-spatial',action='store_true',help='Cross-evaluate the tied spatial LP on the same scalar trajectory')
    args=cli.parse_args()
    if args.compare_spatial and (not args.uniform or not args.frame or args.endpoint or args.ref1135):
        cli.error("--compare-spatial requires --uniform and --frame on the scalar anchor trajectory")
    args.output.mkdir(parents=True,exist_ok=False)
    m,_,_,sim,_,_,ctrl=fr.setup_joint_dat_workspace()
    s=sim.solvers[0]
    j=s.joint_acceptance
    ns=j.soft_count
    meta=json.loads(str(read(fr.SOURCE/'model.npz')['metadata']))
    own=m.data.vertex_body
    folder = 'maximal-scalar-endpoint-native' if args.endpoint else 'maximal-scalar-native'
    lib=ROOT/'build/checks'/folder/'libmaximal_scalar_dat.so'
    def install():
        candidate=Scalar(j,m,lib, historical_endpoint=args.endpoint)
        if args.uniform:
            candidate.solver=SharedSimplex(j,ROOT/'build/checks/franka-adaptive951/adaptive.so')
        return candidate
    if args.ref1135:
        ctrl.targets.copy_(read(ROOT/'build/checks/fixed-outer-replay-20261120/fold-simplex-1/motion.npz')['joint_targets'].astype(np.float32))
        base=SharedSimplex(j,ROOT/'build/checks/franka-adaptive951/adaptive.so')
        j.solve=base.solve
    else:
        candidate=install()
    run=sim.capture_run(controller=ctrl,record=1260)
    if args.compare_spatial:
        from spatial_live import FrankaSpatial
        original = (j._call_rows,j.call_path,j.solve,j.call_publish)
        shadow = FrankaSpatial(s,m,meta,lib,tie_cloth=True,tie_rigid=True)
        j._call_rows,j.call_path,j.solve,j.call_publish = original
    previous=0
    frames = [1135] if args.ref1135 else ([args.frame] if args.frame else [120,160,180,190])
    for frame in frames:
        run.launch(frame-1-previous)
        assert run.result()['error']==0
        previous=frame-1
        if args.ref1135:
            candidate=install()
        rows=[]
        def snap():
            qa,qt=(buf.numpy()[0].astype(float) for buf in (j.rigid.anchor,j.rigid.trial))
            cap=np.r_[0.,np.ones(9),j.iteration.Caps.numpy()[0,:ns]]
            chord=j.integration.displacement.numpy()[0].astype(float)
            w=np.r_[weights(meta,qt-qa),m.data.particle_mass[:ns]*(chord[:ns]**2).sum(1)]
            n=int(j.Rows.item())
            count=int(j.integration.status[0,0].item())
            c=j.candidates
            off=int(c.I[0,Field.dat_candidates].item())
            pairs=c.I[0,off:off+5*count].numpy().reshape(-1,5)
            active=c.Active[0,:int(c.ActiveCount.item())].numpy()
            coeff=c.Coefficients[0,:count].numpy()
            soft,b,_=pair_rows(pairs[active],coeff[active],None,chord,own,cap,candidate.solver.q.gamma,True)
            raw=j.Raw[0,:,:n].numpy().T
            ids=j.SoftId[0,:n].numpy()
            val=j.Soft[0,:n].numpy()
            ri,ci=np.nonzero(val)
            ss=coo_matrix((val[ri,ci],(ri,ids[ri,ci])),shape=(n,ns))
            mesh=hstack((csr_matrix((n,1)),raw,ss))
            J,h,polys=joint_rows(meta,qa,qt,.0001,.01,args.endpoint)
            A=vstack((hstack((J,csr_matrix((len(h),ns)))),mesh,soft)).tocsr()
            rhs=np.r_[h,j.Bound[0,:n].numpy(),b]
            candidate.solve()
            aa=np.r_[0.,j.JointPrevious.numpy()[0],j.integration.factors.numpy()[0,:ns]]
            objective=np.ones_like(w) if args.uniform else w
            oracle=solve(A,rhs,cap,objective)
            # Check GPU floats by both primal feasibility and weighted optimality.
            primal=float((A@aa-rhs).max(initial=0))
            error=abs(objective@(aa-oracle))/max(objective@oracle,1e-30)
            assert primal<2e-8 and error<1e-5,(frame,len(rows),primal,error)
            witnesses=[]
            if args.frame:
                old=joint_rows(meta,qa,qt,.0001,.01)[2]
                for row in old:
                    p,c,_,_,_,_,_,_,kind=row
                    accepted=errors([row],aa[:10])
                    if accepted['excess']>1e-8:
                        witnesses.append(dict(joint=meta['joints'][c-1]['name'],kind=kind,
                                              old_bound_excess=accepted['excess']))
            state=hashlib.sha256(qa.tobytes()+qt.tobytes()).hexdigest()
            rows.append(dict(input_sha256=state,old_bound_violations=witnesses,stage=len(rows),mesh_candidates=int(s.dat.search_data.control[0,1].item()),
                 prepared=count,mixed_mesh_rows=n,primal=primal,relative_objective_error=error,
                 a=aa[:10].tolist(),body_progress=float(w[:10]@aa[:10]/max(w[:10].sum(),1e-30)),accepted=errors(polys,aa[:10]),trial=errors(polys,np.ones(10))))
            if args.compare_spatial:
                # Only the scalar result advances the scene. The shadow reads the same native
                # candidate arrays, poses, displacement and plane caps prior to publication.
                for launch in shadow.stages[:-1]:
                    launch()
                if shadow.device.stats.numpy()[0] or j.integration.status.numpy()[0,2]:
                    raise RuntimeError('Tied spatial shadow failed')
                cnt,cols,vals,budget,nbox,njoint = shadow.packed_rows
                num = int(cnt.item())
                col=shadow.host_columns(num)
                val=vals[:14*num].numpy().reshape(14,num)
                spatial_rhs=budget[:num].numpy()
                y=shadow.unit.numpy().astype(float)
                physical=y*shadow.caps.numpy()
                alternative=np.r_[0.,physical[3*ns:].reshape(-1,7)[1:,0],physical[:3*ns].reshape(-1,3)[:,0]]
                y_native=np.ones_like(y)
                y_native[3*ns::7]=aa[:10]
                y_native[:3*ns:3]=np.divide(aa[10:],cap[10:],out=np.zeros(ns),where=cap[10:]>0.)
                y_shadow=y.copy()
                y_shadow[:3*ns:3]=y[2:3*ns:3]
                def worst(v):
                    row=int(np.argmax(v))
                    return dict(row=row,excess=float(v[row]))
                def check_shadow(v):
                    slack=(val*v[col]).sum(0)-spatial_rhs
                    return {name:worst(part) for name,part in (("box",slack[:nbox]),("joint",slack[nbox:nbox+njoint]),
                                 ("contact",slack[nbox+njoint:])) if len(part)}
                def check_original(v):
                    slack=A@v-rhs
                    return {name:worst(part) for name,part in (("joint",slack[:len(h)]),
                            ("mixed",slack[len(h):len(h)+n]),("soft",slack[len(h)+n:])) if len(part)}
                # Compare both transverse bounds in common physical coordinates,
                # leaving every other shadow row and all variable bounds intact.
                k,i=np.nonzero(val)
                cs=col[k,i]
                soft_col=cs<3*ns
                target=np.where(soft_col,10+cs//3,(cs-3*ns)//7)
                scale=np.ones(len(cs))
                scale[soft_col]=cap[target[soft_col]]
                terms=np.divide(val[k,i],scale,out=np.zeros(len(cs)),where=scale!=0)
                packed=coo_matrix((terms,(i,target)),shape=(num,len(cap))).tocsr()
                keep=np.ones(num,bool)
                old_transverse=[]
                native_start=0; spatial_start=nbox
                for descriptor in meta['joints']:
                    if descriptor['kind']=='prismatic':
                        keep[spatial_start:spatial_start+24]=False
                        old_transverse.extend(range(native_start,native_start+4))
                        spatial_start+=42; native_start+=22
                    else:
                        spatial_start+=12; native_start+=12
                assert spatial_start==nbox+njoint and native_start==len(h)
                hybrid=vstack((packed[keep],A[old_transverse])).tocsr()
                recovered=solve(hybrid,np.r_[spatial_rhs[keep],rhs[old_transverse]],cap,objective)
                rows[-1]["transverse_swap"] = dict(body=recovered[:10].tolist(),
                    max_body_difference_from_scalar=float(np.max(abs(recovered[:10]-aa[:10]))),
                    max_cloth_difference_from_scalar=float(np.max(abs(recovered[10:]-aa[10:]))))
                rows[-1]["tied_spatial"] = dict(body=alternative[:10].tolist(),original_body=aa[:10].tolist(),
                    largest_cloth_difference=float(np.max(abs(aa[10:]-alternative[10:]))),
                    scalar_in_spatial_normalized=check_shadow(y_native),
                    spatial_in_spatial_normalized=check_shadow(y_shadow),
                    scalar_in_original=check_original(aa),spatial_in_original=check_original(alternative))
        j.solve=snap
        # The graph's next real frame still starts from the recorded anchor.
        # Inspect a separate replay for each requested frame to avoid double-stepping.
        run._frame()
        assert len(rows)==6
        (args.output/f'f{frame}.json').write_text(json.dumps(rows,indent=2))
        if not args.ref1135 and frame!=frames[-1]:
            sim.reset()
            m,_,_,sim,_,_,ctrl=fr.setup_joint_dat_workspace()
            s=sim.solvers[0]
            j=s.joint_acceptance
            candidate=install()
            run=sim.capture_run(controller=ctrl,record=1260)
            previous=0


if __name__=='__main__':
    main()
