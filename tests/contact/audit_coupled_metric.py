"""Offline cone-constrained coupled normal metric; never a runtime solver."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.optimize import linprog, minimize
import osqp

ROOT = Path(__file__).resolve().parents[2]
SCALE = 100.0


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def response(j, gap, diagonal, history, *, tangent=True):
    """Whiten variables and normalize rows for offline QP conditioning only."""
    root = np.sqrt(diagonal)
    a = j/root
    lengths = np.linalg.norm(a, axis=1)
    b = gap+j@(history/diagonal/SCALE)
    fixed = lengths == 0
    if np.any(b[fixed] > 0):
        return dict(status='infeasible_fixed_row', max_fixed_gap=float(b[fixed].max()))
    live = ~fixed
    aa, bb = a[live]/lengths[live, None], b[live]/lengths[live]
    # Scale displacements to O(1), not the physical constraint or objective.
    unit = max(float(np.max(np.abs(bb), initial=0)), 1e-12)
    qp = osqp.OSQP()
    qp.setup(P=sparse.eye(j.shape[1], format='csc'), q=np.zeros(j.shape[1]),
             A=sparse.csc_matrix(aa), l=bb/unit, u=np.full(len(bb), np.inf),
             verbose=False, eps_abs=1e-9, eps_rel=1e-9,
             max_iter=100000, polishing=True, check_termination=25)
    result = qp.solve(raise_error=False)
    if result.info.status != 'solved':
        # An independent LP decides feasibility; it is never a fallback response.
        feasibility = linprog(np.zeros(j.shape[1]), A_ub=-aa, b_ub=-bb/unit,
                              bounds=[(None,None)]*j.shape[1], method='highs')
        return dict(status=result.info.status, iterations=int(result.info.iter),
                    feasibility_lp_status=int(feasibility.status),
                    feasibility_lp_message=feasibility.message)
    x = result.x*unit
    lam = np.zeros(len(j))
    lam[live] = -result.y*unit*SCALE/lengths[live]
    p = SCALE*root*x
    slack = j@(x/root)-b
    checks = dict(gap_violation_m=float(max(0,-slack.min(initial=0))),
                  negative_multiplier_N=float(max(0,-lam.min(initial=0))),
                  force_balance_max=float(abs(j.T@lam-p).max(initial=0)),
                  complementarity_Nm=float(abs(lam*slack).max(initial=0)))
    if checks['gap_violation_m'] > 1e-7 or checks['negative_multiplier_N'] > 1e-7 or checks['force_balance_max'] > 1e-6 or checks['complementarity_Nm'] > 1e-7:
        return dict(status='failed_kkt_gate', iterations=int(result.info.iter), **checks)
    answer = dict(status='solved', p=p, lam=lam, u=x/root, slack=slack,
                  iterations=int(result.info.iter), **checks)
    if tangent:
        # Multiplier support defines a differentiable branch; degeneracy is
        # reported and checked separately by directional finite differences.
        active = lam > max(1e-10, float(abs(lam).max(initial=0))*1e-8)
        if active.any():
            _, singular, vt = np.linalg.svd(a[active], full_matrices=False)
            rank = int(np.count_nonzero(singular > singular[0]*max(a.shape)*np.finfo(float).eps))
            z = vt[:rank]
            h = SCALE*root[:,None]*(z.T@z)*root[None,:]
        else:
            rank, h = 0, np.zeros((len(root),len(root)))
        answer.update(h=h, active=active, rank=rank)
    return answer


def require_solution(result):
    if result['status'] != 'solved':
        raise RuntimeError({k:v for k,v in result.items() if not isinstance(v,np.ndarray)})
    return result


def algebra():
    d = np.array([2.,5.,3.])
    j = np.array([[1.,0,0],[0,1.,0]])
    gap = np.array([.002,.003])
    old = np.array([.4,.7])
    p0 = j.T@old
    base = require_solution(response(j,gap,d,p0))
    t = np.array([[1.,0],[0,1.],[1.,0],[.25,.75]])
    expanded = require_solution(response(t@j,t@gap,d,p0))
    # History can be split among identical rows without changing physical load.
    split = np.array([.1,.7,.3,0])
    np.testing.assert_allclose((t@j).T@split,p0,rtol=0,atol=1e-15)
    invariance = {}
    for key in ('p','h','u'):
        error=float(abs(base[key]-expanded[key]).max())
        np.testing.assert_allclose(base[key],expanded[key],rtol=1e-7,atol=1e-9)
        invariance[key]=error
    delta = np.array([.0001,-.0002,.0003])
    after = require_solution(response(j,gap-j@delta,d,p0))
    after_expanded = require_solution(response(t@j,t@(gap-j@delta),d,p0))
    np.testing.assert_allclose(after['p'],after_expanded['p'],rtol=1e-7,atol=1e-9)
    np.testing.assert_allclose(after['p'],base['p']-base['h']@delta,rtol=1e-7,atol=1e-9)
    single_j = np.array([[.25,.75,0.]])
    single = require_solution(response(single_j,np.array([.002]),d,single_j.T[:,0]*.4))
    expected=.4+SCALE*.002/float(np.sum(single_j[0]**2/d))
    np.testing.assert_allclose(single['lam'],[expected],rtol=1e-7,atol=1e-9)
    new_j=np.vstack([j,[0,0,1.]])
    independent=require_solution(response(new_j,np.r_[gap,.001],d,p0))
    if independent['rank'] != base['rank']+1 or independent['p'][2] <= 0:
        raise RuntimeError('Independent contact direction was lost')
    incompatible=response(np.array([[1.],[-1.]]),np.array([.001,.001]),np.ones(1),np.zeros(1))
    if incompatible.get('feasibility_lp_status') != 2:
        raise RuntimeError('Contradictory contacts were silently regularized')
    # Native diagonal row metrics count the duplicate/interpolated support again.
    point_h=j.T@np.diag(SCALE/np.sum(j*j/d,axis=1))@j
    extra=t@j
    extra_h=extra.T@np.diag(SCALE/np.sum(extra*extra/d,axis=1))@extra
    near_parallel=[]
    for epsilon in (.1,.01,.001):
        # Opposing near-parallel normals leave only a weak escape direction.
        jj=np.array([[1.,0.],[-1.,epsilon]])
        uu=np.array([.001,.002/epsilon])
        dual=solve(jj.T,SCALE*uu)
        np.testing.assert_allclose(jj@uu,[.001,.001],rtol=0,atol=1e-15)
        if np.min(dual)<=0:
            raise RuntimeError('Near-parallel witness is not unilateral')
        row_k=SCALE/np.sum(jj*jj,axis=1)
        independent_h=jj.T@(row_k[:,None]*jj)
        near_parallel.append(dict(epsilon=epsilon,escape_m=float(uu[1]),
                                  multiplier_N=dual.tolist(),
                                  independent_min_stiffness=float(np.linalg.eigvalsh(independent_h)[0]),
                                  coupled_min_stiffness=SCALE))
    return dict(duplicate_and_convex_split_max_errors=invariance,
                next_response_max_N=float(abs(after['p']-after_expanded['p']).max()),
                single_row_force_N=float(single['lam'][0]),
                single_row_expected_N=float(expected),
                independent_direction_rank=[base['rank'],independent['rank']],
                independent_row_scaling_operator_change=float(np.linalg.norm(extra_h-point_h)),
                contradictory_rows=incompatible,near_parallel=near_parallel)


def verify_saved(run,output):
    """Independent SLSQP oracle and branch derivative on already saved states."""
    old=json.loads((run/'analysis.json').read_text())
    if old['status']!='complete':
        raise RuntimeError('Cannot verify an incomplete run')
    source=run/'source_snapshot.py'
    if checksum(source)!=old['inputs'][str(Path(__file__).resolve())]:
        raise RuntimeError('Original source snapshot differs')
    checked=0
    for path,digest in old['inputs'].items():
        if path==str(Path(__file__).resolve()):
            continue
        if checksum(Path(path))!=digest:
            raise RuntimeError(f'Input changed: {path}')
        checked+=1
    result=dict(status='running',input_hashes_verified=checked,algebra=algebra(),
                invalid_previous_field='projection_displacement_max_m mixed translations and rotations; do not use',
                states=[],inputs={str(run/'analysis.json'):checksum(run/'analysis.json'),
                                  str(source):checksum(source),
                                  str(Path(__file__).resolve()):checksum(Path(__file__).resolve())})
    fixture=Path(__file__).with_name('fixtures')/'curved-split.npz'
    soft=int(np.count_nonzero(np.load(fixture)['vertex_body']<0))
    def save():
        (output/'verification.json').write_text(json.dumps(result,indent=2))
    save()
    for name in ('f050-o3','f100-o3','f180-o3','f200-o3'):
        path=run/(name+'.npz'); z=np.load(path); result['inputs'][str(path)]=checksum(path)
        capture_path=next(Path(p) for p in old['inputs'] if Path(p).name==name+'.npz')
        capture=np.load(capture_path)
        free_ids=np.flatnonzero(capture['free'])
        soft_ids=np.flatnonzero(free_ids<3*soft)
        soft_z=np.flatnonzero((free_ids<3*soft)&(free_ids%3==2))
        translation_ids=np.flatnonzero((free_ids>=3*soft)&((free_ids-3*soft)%6<3))
        rotation_ids=np.flatnonzero((free_ids>=3*soft)&((free_ids-3*soft)%6>=3))
        original_a=capture['matrix'][np.ix_(capture['free'],capture['free'])]
        original_rhs=capture['rhs'][capture['free']].astype(float)
        def relative_range(dx):
            rz=dx[soft_z]-dx[soft_z].mean()
            return float(abs(rz).max())
        j,g,d,p0=(z[k] for k in ('normal_j','gap','bulk_diagonal','history'))
        root=np.sqrt(d); a=j/root; b=g+j@(p0/d/SCALE)
        length=np.linalg.norm(a,axis=1); live=length>0
        aa=a[live]/length[live,None]; bb=b[live]/length[live]
        unit=max(float(abs(bb).max()),1e-12)
        # Start from zero, not from OSQP's solution.
        independent=minimize(lambda x:.5*x@x,np.zeros(len(d)),jac=lambda x:x,
                             constraints=[dict(type='ineq',fun=lambda x:aa@x-bb/unit,
                                               jac=lambda x:aa)],method='SLSQP',
                             options=dict(ftol=1e-11,maxiter=1000))
        independent_u=independent.x*unit/root
        item=dict(snapshot=name,independent_status=independent.message,
                  independent_success=bool(independent.success),
                  independent_iterations=int(independent.nit),
                  projection_coordinate_difference=float(abs(independent_u-z['u']).max()),
                  independent_constraint_violation_m=float(max(0,-(j@independent_u-b).min())),
                  soft_projection_displacement_max_m=float(abs(z['u'][soft_ids]).max()),
                  rigid_translation_projection_max_m=float(abs(z['u'][translation_ids]).max()),
                  rigid_rotation_projection_max_rad=float(abs(z['u'][rotation_ids]).max()))
        if not independent.success or item['projection_coordinate_difference']>1e-6 or item['independent_constraint_violation_m']>1e-7:
            item['accepted']=False
        else:
            item['accepted']=True
        h=z['h']; active=z['active']; ja=j[active]/root
        _,singular,vt=np.linalg.svd(ja,full_matrices=False)
        rank=np.count_nonzero(singular>singular[0]*max(j.shape)*np.finfo(float).eps)
        basis=vt[:rank].T
        old_normalized=z['native_normal_h']/root[:,None]/root[None,:]
        eigen=np.linalg.eigvalsh(basis.T@old_normalized@basis)
        item['native_min_stiffness_in_candidate_active_span']=float(eigen[0])
        item['candidate_stiffness_in_same_span']=SCALE
        item['soft_response_force_max_N']=float(abs(z['p'][soft_ids]).max())
        item['incoming_history_soft_force_max_N']=float(abs(p0[soft_ids]).max())
        item['native_response_soft_force_max_N']=float(abs(z['native_normal_p'][soft_ids]).max())
        # Same candidate tangent, original RHS: isolate matrix from history/RHS
        # conversion. This is a frozen diagnostic, NOT a constitutive trajectory.
        matched_a=original_a-z['native_normal_h']+h
        matched_force=solve(matched_a,original_rhs,assume_a='pos')
        item['native_relative_max_abs_m']=relative_range(z['native_direct'])
        item['candidate_relative_max_abs_m']=relative_range(z['candidate_direct'])
        item['matched_force_relative_max_abs_m']=relative_range(matched_force)
        # A physical soft-vertex coordinate perturbation, not rigid radians.
        target=soft_z[np.argmax(abs(z['candidate_direct'][soft_z]))]
        direction=np.zeros(len(d)); direction[target]=1
        derivatives=[]
        for step in (1e-8,1e-9):
            r=response(j,g-j@direction*step,d,p0)
            detail=dict(step_m=step,status=r['status'])
            if r['status']=='solved':
                expected=-h@direction*step
                error=r['p']-z['p']-expected
                detail.update(max_force_error=float(abs(error).max()),
                              relative_force_error=float(np.linalg.norm(error)/max(np.linalg.norm(expected),1e-30)),
                              active_membership_changes=int(np.count_nonzero(r['active']!=active)))
            derivatives.append(detail)
        item['directional_derivative']=derivatives
        if any(v['status']!='solved' or v.get('relative_force_error',1)>1e-5 for v in derivatives):
            item['accepted']=False
        without_history=response(j,g,d,np.zeros_like(p0))
        item['zero_history_status']=without_history['status']
        if without_history['status']=='solved':
            item['zero_history_soft_projection_max_m']=float(abs(without_history['u'][soft_ids]).max())
            item['zero_history_soft_force_max_N']=float(abs(without_history['p'][soft_ids]).max())
            zero_a=original_a-z['native_normal_h']+without_history['h']
            zero_rhs=original_rhs-z['native_normal_p']+without_history['p']
            zero_dx=solve(zero_a,zero_rhs,assume_a='pos')
            item['zero_history_relative_max_abs_m']=relative_range(zero_dx)
            np.savez_compressed(output/(name+'.npz'),matched_force_direct=matched_force,
                                zero_history_direct=zero_dx,zero_history_h=without_history['h'],
                                zero_history_p=without_history['p'])
        result['states'].append(item); save()
        print(name,'independent',independent.success,'projection difference',item['projection_coordinate_difference'],flush=True)
    result['status']='complete'
    result['all_independent_oracles_accepted']=all(s['accepted'] for s in result['states'])
    for path,digest in result['inputs'].items():
        if checksum(Path(path))!=digest:
            raise RuntimeError('Verification input changed')
    result['outputs']={p.name:checksum(p) for p in output.glob('*.npz')}
    save()
    print(output/'verification.json')


def frozen(z, before, vertex_body, soft):
    free=z['free']; rows=z['inputs']; q=z['trial'].astype(float)
    ids=rows[:,:4].copy().view(np.int32); weights=rows[:,4:8].astype(float)
    j=np.zeros((len(rows),3,len(free)))
    for e in range(len(rows)):
        for vertex,w in zip(ids[e],weights[e]):
            if vertex<0 or w==0:
                continue
            if vertex<soft:
                j[e,:,3*vertex:3*vertex+3]+=w*np.eye(3)
            else:
                body=vertex_body[vertex]; x,y,zz=q[vertex]-z['centers'][body]
                c=3*soft+6*body
                j[e,:,c:c+3]+=w*np.eye(3)
                j[e,:,c+3:c+6]-=w*np.array([[0,-zz,y],[zz,0,-x],[-y,x,0]])
    j=j[:,:,free]
    lookup={tuple(key):i for i,key in enumerate(before['keys'])}
    order=[lookup[tuple(key)] for key in z['keys']]
    if before['inputs'][order].tobytes()!=rows.tobytes() or before['state'][order].tobytes()!=z['state'].tobytes():
        raise RuntimeError('Frozen response/history differs')
    data=before['data'][order].astype(float); state=z['state'].astype(float)
    n=state[:,4:7]; jn=np.einsum('eai,ea->ei',j,n)
    h=rows[:,11:17][:,np.array([[0,1,2],[1,3,4],[2,4,5]])].astype(float)
    gram=np.einsum('eai,eab,ebj->ij',j,h,j,optimize=True)
    a=z['matrix'][np.ix_(free,free)]; rhs=z['rhs'][free].astype(float)
    bulk=(a+a.T)*.5-gram; diagonal=np.diag(bulk).copy()
    if np.any(diagonal<=0):
        raise RuntimeError('Nonpositive bulk diagonal')
    fn=np.einsum('ea,ea->e',n,rows[:,8:11])
    normal_p=jn.T@fn
    # Native undamped isotropic/frictionless response has normal curvature e*k.
    kn=state[:,7]*state[:,3]*(fn>0)
    normal_h=jn.T@(kn[:,None]*jn)
    relative=np.einsum('ei,eij->ej',weights,q[np.maximum(ids,0)]*(ids>=0)[:,:,None])
    depth=data[:,15]-np.einsum('ei,ei->e',n,relative)
    gap=np.where(depth<0,depth,depth-data[:,14])
    history=jn.T@(state[:,7]*np.maximum(0,np.einsum('ei,ei->e',n,state[:,:3])))
    # Disabled substitution preserves the actual captured blocks and RHS.
    neutral_a=a-normal_h+normal_h; neutral_rhs=rhs-normal_p+normal_p
    np.testing.assert_allclose(neutral_a,a,rtol=0,atol=1e-9)
    np.testing.assert_allclose(neutral_rhs,rhs,rtol=0,atol=1e-12)
    return jn,gap,diagonal,history,a,rhs,normal_h,normal_p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path)
    parser.add_argument('--motion',type=Path)
    parser.add_argument('--verify-run',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT/'results/contact-checks'):
        parser.error('Require a fresh result directory')
    output.mkdir()
    if args.verify_run:
        if args.capture or args.motion:
            parser.error('Verification is independent of capture mode')
        verify_saved(args.verify_run.resolve(),output)
        return
    if not args.capture or not args.motion:
        parser.error('Require --capture and --motion')
    capture=args.capture.resolve(); motion=args.motion.resolve()
    inputs={}; records={}
    def verify(path,parent):
        digest=checksum(path)
        if records[parent]['outputs'][str(path.relative_to(parent))]!=digest:
            raise RuntimeError(f'Input hash changed: {path}')
        inputs[str(path)]=digest
    for parent in (capture,motion):
        records[parent]=json.loads((parent/'provenance.json').read_text())
        if records[parent]['status']!='complete' or records[parent]['changed_files']:
            raise RuntimeError('Incomplete or changed capture')
        inputs[str(parent/'provenance.json')]=checksum(parent/'provenance.json')
    for path,parent in [(capture/'trajectory.npz',capture),(motion/'neutral.npz',motion)]:
        verify(path,parent)
    if not np.array_equal(np.load(capture/'trajectory.npz')['q'],np.load(motion/'neutral.npz')['q']):
        raise RuntimeError('Native trajectories differ')
    fixture=Path(__file__).with_name('fixtures')/'curved-split.npz'
    model=np.load(fixture); soft=int(np.count_nonzero(model['vertex_body']<0))
    inputs[str(fixture)]=checksum(fixture)
    inputs[str(Path(__file__).resolve())]=checksum(Path(__file__).resolve())
    report=dict(status='running',runtime_changed=False,precision='offline FP64',
                algebra=algebra(),snapshots=[],inputs=inputs,
                scope='Normal metric oracle; no full friction law or runtime acceptance')
    def save():
        (output/'analysis.json').write_text(json.dumps(report,indent=2))
    save()
    for path in sorted(capture.glob('f*-o?.npz')):
        start=time.monotonic(); paired=motion/'neutral'/f'{path.stem}-before.npz'
        verify(path,capture); verify(paired,motion)
        z=np.load(path); before=np.load(paired)
        j,g,d,p0,a,rhs,h0,f0=frozen(z,before,model['vertex_body'],soft)
        result=response(j,g,d,p0)
        item=dict(snapshot=path.stem,rows=len(j),**{k:v for k,v in result.items() if not isinstance(v,np.ndarray)})
        if result['status']=='solved':
            direct=solve(a,rhs,assume_a='pos')
            changed_a=a-h0+result['h']; changed_rhs=rhs-f0+result['p']
            changed=solve(changed_a,changed_rhs,assume_a='pos')
            soft_z=np.flatnonzero((np.flatnonzero(z['free'])<3*soft)&(np.flatnonzero(z['free'])%3==2))
            native_relative=direct[soft_z]-direct[soft_z].mean()
            changed_relative=changed[soft_z]-changed[soft_z].mean()
            item.update(native_relative_max_abs_m=float(abs(native_relative).max()),
                        candidate_relative_max_abs_m=float(abs(changed_relative).max()),
                        normal_force_change_norm=float(np.linalg.norm(result['p']-f0)),
                        projection_generalized_coordinate_max_abs=float(abs(result['u']).max()))
            np.savez_compressed(output/(path.stem+'.npz'),
                                normal_j=j,gap=g,bulk_diagonal=d,history=p0,
                                native_normal_h=h0,native_normal_p=f0,
                                native_direct=direct,candidate_direct=changed,
                                **{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
        item['elapsed_s']=time.monotonic()-start
        report['snapshots'].append(item); save()
        print(path.stem,result['status'],f'{item["elapsed_s"]:.2f}s',flush=True)
    for path,digest in inputs.items():
        if checksum(Path(path))!=digest:
            raise RuntimeError('Input changed during analysis')
    report['status']='complete'; save(); print(output/'analysis.json')


if __name__=='__main__':
    main()
