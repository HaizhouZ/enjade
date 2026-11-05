"""Only move positive-part prior-depth evaluation before soft interpolation."""

from run_offset_continuity import ResponsePublication, main


def interpolate_offset(ids, weights, normal, prior, radius, alpha, soft, original):
    import numpy as np
    count = len(ids)
    is_soft = (ids >= 0) & (ids < soft) & (weights != 0)
    is_rigid = (ids >= soft) & (weights != 0)
    soft_sum = np.sum(np.where(is_soft, weights, np.float32(0)), axis=1, dtype=np.float32)
    mixed = is_soft.any(axis=1) & is_rigid.any(axis=1)
    if np.any(mixed & (np.abs(np.abs(soft_sum)-1) > np.float32(1e-6))):
        raise RuntimeError('Mixed row is not a unit soft interpolation')
    sign = np.sign(soft_sum).astype(np.float32)
    if np.any(mixed[:,None] & is_soft & (weights*sign[:,None] < 0)):
        raise RuntimeError('Mixed row has both soft signs')
    rigid = np.zeros((count,3),np.float32)
    for corner in range(4):
        valid = is_rigid[:,corner]
        rigid[valid] += weights[valid,corner,None]*prior[ids[valid,corner]]
    depths = np.zeros((count,4),np.float32)
    for corner in range(4):
        valid = is_soft[:,corner]
        relative = sign[valid,None]*prior[ids[valid,corner]]+rigid[valid]
        depths[valid,corner] = radius[valid]-np.sum(normal[valid]*relative,axis=1,dtype=np.float32)
    crossing = mixed & np.any(is_soft & (depths < 0),axis=1) & np.any(is_soft & (depths > 0),axis=1)
    result = original.copy()
    positive=np.sum(np.where(is_soft,abs(weights)*np.maximum(depths,np.float32(0)),np.float32(0)),axis=1,dtype=np.float32)
    negative=np.sum(np.where(is_soft,abs(weights)*np.maximum(-depths,np.float32(0)),np.float32(0)),axis=1,dtype=np.float32)
    # P-max(P-N,0)=min(P,N). Add the nonnegative Jensen difference to the
    # actual native offset, preserving native rounding of the common term.
    candidate=original+alpha*np.minimum(positive,negative)
    result[crossing] = candidate[crossing]
    return result, crossing, depths


class InterpolatedPriorPublication(ResponsePublication):
    def __call__(self):
        import numpy as np
        from vertex_lab.common.fields import Field
        self.outer += 1
        s,h = self.solver,self.solver.contact.history
        snapshot=self.state()
        slots,rows,state,data,q=(snapshot[k] for k in ('slots','inputs','state','data','trial'))
        if len(slots) != int(s.integration.status.numpy()[0,1]):
            raise RuntimeError('Response extent mismatch')
        self.save('before')
        ids=rows[:,:4].copy().view(np.int32)
        weights,normal=rows[:,4:8],state[:,4:7]
        integers=s.integration.integers.numpy()[0]
        floats=s.integration.scalars.numpy()[0]
        prior=floats[integers[Field.old_q]:integers[Field.old_q]+q.size].reshape(q.shape)
        alpha=s.integration.settings.numpy()[0,4]
        offset,crossing,depths=interpolate_offset(ids,weights,normal,prior,data[:,15],alpha,
                                                s.assembly.data.soft,data[:,14])
        original_offset=data[:,14].copy()
        x=np.zeros((len(rows),3),np.float32)
        for corner in range(4):
            valid=ids[:,corner]>=0
            x[valid]+=weights[valid,corner,None]*q[ids[valid,corner]]
        depth=data[:,15]-np.sum(normal*x,axis=1,dtype=np.float32)
        active=np.any(rows[:,8:11]!=0,axis=1)
        affected=crossing & (offset != original_offset) & (depth>=0) & active
        original_force=rows[:,8:11].copy()
        if self.enabled:
            data[:,14]=offset
            at=np.flatnonzero(affected)
            n,lam,k=normal[at],state[at,:3],state[at,3]
            ln=np.sum(lam*n,axis=1,dtype=np.float32)
            fn=np.maximum(np.float32(0),ln+k*(depth[at]-offset[at]))
            slip=x[at]-data[at,:3]
            ns=np.sum(slip*n,axis=1,dtype=np.float32)
            tangent=lam-n*ln[:,None]-k[:,None]*(slip-n*ns[:,None])
            length=np.sqrt(np.sum(tangent*tangent,axis=1,dtype=np.float32))
            scale=np.minimum(np.float32(1),data[at,12]*fn/np.maximum(length,np.float32(1e-30)))
            force=state[at,7,None]*(n*fn[:,None]+scale[:,None]*tangent)
            rows[at,8:11]=force
            alive=np.sum(force*n,axis=1,dtype=np.float32)>0
            ak=np.where(alive & (data[at,12]>0),state[at,7]*k,np.float32(0))
            bk=np.where(alive & (data[at,12]<=0),state[at,7]*k,np.float32(0))
            for component,(i,j) in enumerate(zip(*np.triu_indices(3))):
                rows[at,11+component]=bk*n[:,i]*n[:,j]
                if i==j:
                    rows[at,11+component]+=ak
        full=s.contact.inputs.numpy()
        full[0,slots]=rows
        s.contact.inputs.copy_(full)
        full_data=h.data.numpy()
        full_data[0,14,slots]=data[:,14]
        h.data.copy_(full_data)
        numeric=h.numeric_slots.numpy()
        cap=s.contact.inputs.shape[1]
        members=numeric[0,:int(numeric[0,cap])].copy()
        retained=members[np.any(full[0,members,8:11]!=0,axis=1)]
        numeric[0,:len(retained)]=retained
        numeric[0,cap]=len(retained)
        h.numeric_slots.copy_(numeric)
        if not self.enabled and not np.array_equal(members,retained):
            raise RuntimeError('Neutral membership changed')
        self.metrics.append(dict(outer=self.outer,rows=len(rows),crossing_rows=int(crossing.sum()),
            eligible_rows=int(affected.sum()),changed_rows=int(np.count_nonzero(np.any(
                original_force!=rows[:,8:11],axis=1))),
            max_offset_increase_m=float((offset-original_offset).max(initial=0)),
            force_change_norm_sum_N=float(np.linalg.norm(rows[:,8:11]-original_force,axis=1).sum())))
        self.save('published')


def algebra_checks():
    import numpy as np
    # One row, two soft vertices and a rigid witness. Native offset clips the
    # weighted depth; the candidate interpolates separately clipped depths.
    ids=np.array([[0,1,2,-1]],np.int32)
    w=np.array([[.25,.75,-1,0]],np.float32)
    n=np.array([[0,0,1]],np.float32)
    prior=np.array([[0,0,-.001],[0,0,.001],[0,0,0]],np.float32)
    rho=np.array([0],np.float32)
    old=np.array([0],np.float32)
    new,crossing,_=interpolate_offset(ids,w,n,prior,rho,np.float32(1),2,old)
    np.testing.assert_allclose(new,[.00025],rtol=1e-6)
    if not crossing.all():
        raise RuntimeError('Crossing witness not detected')
    for z in (-.001,.001):
        prior[:2,2]=z
        old=np.array([max(-z,0)],np.float32)
        new,crossing,_=interpolate_offset(ids,w,n,prior,rho,np.float32(1),2,old)
        if crossing.any() or new.tobytes()!=old.tobytes():
            raise RuntimeError('Constant-sign identity failed')
    # Positive interpolation is linear once nodal clipping is fixed.
    nodal=np.array([.001,0],np.float32)
    whole=np.array([.5,.5],np.float32)@nodal
    parts=np.float32(.5)*(np.array([.25,.75],np.float32)@nodal+np.array([.75,.25],np.float32)@nodal)
    np.testing.assert_allclose(whole,parts,rtol=1e-6)


def verify_saved(run, output):
    """Independent FP64 offset oracle; never writes simulation state."""
    import hashlib
    import json
    from pathlib import Path
    import numpy as np
    from run_offset_continuity import ROOT
    run,output=Path(run).resolve(),Path(output).resolve()
    if output.exists() or not output.is_relative_to(ROOT/'results/contact-checks'):
        raise ValueError('Require a new verification directory')
    p=json.loads((run/'provenance.json').read_text())
    if p['status']!='complete' or p['changed_files']:
        raise RuntimeError('Incomplete experiment')
    for name,checksum in p['outputs'].items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=checksum:
            raise RuntimeError('Output hash mismatch')
    report=[]
    for arm in ('neutral','interpolated-prior'):
        trajectory=np.load(run/f'{arm}.npz')['q'].astype(float)
        errors=[]
        count=changed=0
        for path in sorted((run/arm).glob('*-before.npz')):
            a=np.load(path);b=np.load(path.with_name(path.name.replace('before','published')))
            for key in ('slots','state','keys','seen','trial','anchor'):
                if a[key].tobytes()!=b[key].tobytes():
                    raise RuntimeError(f'Unexpected change to {key}')
            ia,ib=a['inputs'],b['inputs']
            if ia[:,:8].tobytes()!=ib[:,:8].tobytes() or ia[:,17:].tobytes()!=ib[:,17:].tobytes():
                raise RuntimeError('Geometry or recovery buffer changed')
            other=[i for i in range(a['data'].shape[1]) if i!=14]
            if a['data'][:,other].tobytes()!=b['data'][:,other].tobytes():
                raise RuntimeError('Changed non-offset contact data')
            if arm=='neutral' and (a['data'].tobytes()!=b['data'].tobytes() or ia.tobytes()!=ib.tobytes()):
                raise RuntimeError('Neutral bytes changed')
            prior=trajectory[int(path.name[1:4])-1]
            ids=ia[:,:4].copy().view(np.int32)
            for row in range(len(ids)):
                if a['data'][row,14]==b['data'][row,14]:
                    continue
                vertices=ids[row];w=ia[row,4:8].astype(float)
                soft=(vertices>=0)&(vertices<121)&(w!=0)
                rigid=(vertices>=121)&(w!=0)
                sign=np.sign(w[soft].sum())
                witness=(w[rigid,None]*prior[vertices[rigid]]).sum(axis=0)
                n=a['state'][row,4:7].astype(float)
                d=a['data'][row,15]-(sign*prior[vertices[soft]]+witness)@n
                beta=abs(w[soft]);alpha=.95
                # Independent direct formula, not the P/N implementation.
                correction=alpha*((beta*np.maximum(d,0)).sum()-max(float(beta@d),0))
                error=abs(float(b['data'][row,14]-a['data'][row,14])-correction)
                errors.append(error);changed+=1
            count+=1
        max_error=max(errors,default=0)
        if max_error>1e-7:
            raise RuntimeError(f'Offset identity error {max_error}')
        report.append(dict(arm=arm,snapshots=count,changed_offsets=changed,
                           max_offset_oracle_error_m=max_error,
                           geometry_history_trial_anchor_unchanged=True))
    # Exact two-row model: every positive scalar row weighting has the same
    # zero-residual solution. This is a mathematical witness, not a trajectory.
    epsilon=.04;d2=.0004;de=.0006
    vertex_step=d2+(de-d2)/epsilon
    output.mkdir()
    (output/'verification.json').write_text(json.dumps(dict(
        all_output_hashes_verified=len(p['outputs']),snapshots=report,
        two_row_witness=dict(epsilon=epsilon,vertex2_target_m=d2,edge_target_m=de,
                             vertex1_step_m=vertex_step,
                             interpretation='Exact affine two-row example, not a simulated displacement')),
        indent=2))
    print(output/'verification.json')


if __name__=='__main__':
    algebra_checks()
    import sys
    if '--verify-run' in sys.argv:
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument('--verify-run',required=True)
        parser.add_argument('--output',required=True)
        args=parser.parse_args()
        verify_saved(args.verify_run,args.output)
    else:
        main(InterpolatedPriorPublication,'interpolated-prior')
