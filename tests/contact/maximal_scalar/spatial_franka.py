"""Frozen mixed mesh, revolute and prismatic constraints for the spatial ABD LP."""
import ctypes as C
import json
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, coo_matrix, csr_matrix, hstack, vstack
from scipy.spatial.transform import Rotation

from check_maximal_scalar_dat import FR, FR_MODEL, read, joint_rows
from maximal_scalar.spatial_rotation import basis_and_bounds, motion_at, velocity_basis


def transverse_rows(frame, separation, parent_basis, parent_axes, attachment, radius):
    """Linear inner bound for transverse displacement in the changing parent frame."""
    inv=np.linalg.inv(frame)
    u=inv@separation
    # attachment is the three-vector change of child minus parent attachment.
    dframe=np.array([m.reshape(3,3).T@parent_axes for m in parent_basis[:,3:]])
    net=attachment.copy()
    net[:,:7]-=np.einsum('kij,j->ik',dframe,u)
    h=inv@net
    # radius bounds |A(new)-A(anchor)| componentwise over every admissible step.
    box=abs(inv)@radius@abs(parent_axes)
    rho=float(np.linalg.norm(box,np.inf))
    if rho>=1: raise ValueError(f'Parent inverse could become singular (bound {rho})')
    gain=np.linalg.solve(np.eye(3)-box,box).sum(axis=1)
    rows=[];rhs=[]
    tol=np.maximum(abs(u[:2]),.0001/np.sqrt(2))
    for i in range(2):
        for sign in (-1,1):
            for k in range(3):
                for other in (-1,1):
                    rows.append(sign*h[i]+other*gain[i]*h[k])
                    rhs.append(tol[i]-sign*u[i])
    return rows,rhs,rho


@dataclass
class DevicePreparation:
    """Keep the GPU allocations referenced by native launch arguments alive through replay."""
    launches: tuple
    buffers: tuple

    def __call__(self):
        for launch in self.launches:
            launch()


def device_geometry(qa, qt):
    import ctypes as C
    from shared_scenes import gpu, OWNER_BACKEND, P, kernel, pointers
    path = OWNER_BACKEND.with_name("libspatial_simplex.so")
    lib = C.CDLL(str(path))
    anchor, trial = (gpu.tensor(v.astype('f')) for v in (qa,qt))
    modes = gpu.empty((len(qa),4,3,3),dtype='float64')
    status = gpu.zeros((3,),dtype='int32')
    kernel(lib,"spatial_velocity_modes",[P,P,C.c_int,P,P],
           [*pointers(anchor,trial),len(qa),*pointers(modes,status)])()
    return lib, anchor, trial, modes, status


def joint_tables(meta):
    descriptors, frames, columns = [], [], []
    for joint in meta['joints']:
        parent, child = joint['parent'], joint['child']
        slide = joint['kind'] == 'prismatic'
        descriptors.append([parent, child, int(slide), len(columns)])
        cols = np.r_[7*parent+np.arange(7), 7*child+np.arange(7)]
        columns.extend([cols] * (42 if slide else 12))
        for side in ('parent', 'child'):
            axes = Rotation.from_quat(np.roll(joint[side+'_quaternion'], -1)).as_matrix()
            frames.extend([*joint[side+'_position'], *axes.T.ravel()])
    indices = np.asarray(columns)
    return descriptors, frames, indices


def device_joint_rows(meta, state, ns, reference, rhs):
    import ctypes as C
    import hashlib
    from shared_scenes import gpu, OWNER_BACKEND, P, kernel, pointers

    descriptors, frames, indices = joint_tables(meta)
    row_count = len(indices)
    lib, anchor, trial, modes, status = state
    desc, axes = gpu.tensor(np.asarray(descriptors,'i')), gpu.tensor(np.asarray(frames,'d'))
    values = gpu.empty(indices.shape,dtype='float64')
    bounds = gpu.empty((row_count,),dtype='float64')
    path = OWNER_BACKEND.with_name("libspatial_simplex.so")
    joint_launch = kernel(lib,"velocity_joint_rows",[P]*5+[C.c_int,P,P,P],
           [*pointers(anchor,trial,modes,desc,axes),len(descriptors),*pointers(status,values,bounds)])
    joint_launch()
    if status.numpy()[2]:
        raise ValueError("GPU joint assembly rejected the parent frame or its inverse bound")
    val, bound = values.numpy(), bounds.numpy()
    reference_values = reference.toarray()[np.arange(row_count)[:,None],indices]
    np.testing.assert_allclose(val,reference_values,rtol=1e-10,atol=2e-13)
    np.testing.assert_allclose(bound,rhs,rtol=1e-10,atol=2e-13)
    report = dict(rows=row_count, prismatic_rows=42*sum(d[2] for d in descriptors),
                  max_coefficient_difference=float(np.max(abs(val-reference_values))),
                  max_rhs_difference=float(np.max(abs(bound-rhs))),
                  library_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Static joint column numbers are model data, independent of the captured pose.
    joint_columns = gpu.tensor(np.asarray(indices + 3*ns, dtype='i'))
    return (joint_columns,values,bounds),report,DevicePreparation((joint_launch,),(desc,axes))


def device_mesh_rows(state, z, source, ns, gamma, expected_ids, reference, rhs):
    import ctypes as C
    from cuda.bindings import runtime as cuda
    from shared_scenes import gpu, P, kernel, pointers
    from prediction_time import checked

    lib, anchor, trial, modes, status = state
    owners, points, soft = (gpu.tensor(a) for a in (z['own'],z['points'].astype('d'),z['chord'][:ns]))
    pairs, geometry, coeff = (gpu.tensor(source[k]) for k in ('pairs','g','coeff'))
    nv, count, stride = len(z['own']), len(source['pairs']), source['g'].shape[1]
    live_count = gpu.tensor(np.array([count],dtype=np.int32))
    words = (count+7)//8
    chord = gpu.empty((nv,3),dtype='float64')
    masks = gpu.empty((words,),dtype='int32')
    prefix = gpu.empty((words+1,),dtype='int32')
    args = [*pointers(anchor,trial,modes,owners,points,soft),ns,nv,*pointers(pairs,geometry,coeff),
            live_count.data_ptr(),count,stride,gamma,*pointers(chord,masks,prefix)]
    types = [P,C.POINTER(C.c_size_t),*[P]*6,C.c_int,C.c_int,P,P,P,P,C.c_int,C.c_int,C.c_double,
             P,P,P,C.c_int,P,P]
    size = C.c_size_t()
    kernel(lib,"spatial_select_endpoints_live",types,[None,C.byref(size),*args,0,None,status.data_ptr()])()
    temp = gpu.empty((max(1,(size.value+3)//4),),dtype='int32')
    # Discover the frozen buffer capacity from the GPU counts once, before capture.
    count_only = kernel(lib,"spatial_select_endpoints_live",types,[temp.data_ptr(),C.byref(size),*args,0,None,status.data_ptr()])
    count_only()
    capacity = max(1,int(prefix[-1:].numpy()[0]))
    ids = gpu.empty((capacity,),dtype='int32')
    columns = gpu.empty((capacity,14),dtype='int32')
    values = gpu.empty((capacity,14),dtype='float64')
    bounds = gpu.empty((capacity,),dtype='float64')
    select = kernel(lib,"spatial_select_endpoints_live",types,[temp.data_ptr(),C.byref(size),*args,capacity,*pointers(ids,status)])
    pack = kernel(lib,"spatial_endpoint_rows",
                  [P,P,C.c_int,P,P,P,C.c_int,C.c_double,*[P]*6,C.c_int,P,P,P],
                  [ids.data_ptr(),prefix.data_ptr()+4*words,capacity,*pointers(pairs,geometry,coeff),
                   stride,gamma,*pointers(anchor,trial,modes,owners,points,soft),ns,*pointers(columns,values,bounds)])
    times = []
    events = [checked(cuda.cudaEventCreate()) for _ in range(3)]
    try:
        for repeat in range(6):
            for event, operation in zip(events,(select,pack,None)):
                checked(cuda.cudaEventRecord(event,gpu.current_stream().cuda_stream))
                if operation: operation()
            checked(cuda.cudaEventSynchronize(events[-1]))
            if repeat:
                times.append([checked(cuda.cudaEventElapsedTime(a,b)) for a,b in zip(events,events[1:])])
    finally:
        for event in events: checked(cuda.cudaEventDestroy(event))
    n = int(prefix[-1:].numpy()[0])
    if status.numpy()[2] or n>capacity:
        raise ValueError(f"GPU Franka mesh assembly overflow: {n} rows, capacity {capacity}")
    np.testing.assert_array_equal(ids[:n].numpy(),expected_ids)
    A = csr_matrix((values[:n].numpy().ravel(),columns[:n].numpy().ravel(),14*np.arange(n+1)),
                   shape=reference.shape)
    A.sum_duplicates()
    A.eliminate_zeros()
    diff=A-reference
    maxdiff=float(np.max(abs(diff.data),initial=0.))
    h=bounds[:n].numpy()
    np.testing.assert_allclose(h,rhs,rtol=0,atol=1e-14)
    if maxdiff>2e-13: raise ValueError(f"GPU endpoint coefficient difference {maxdiff}")
    # Replay the same captured selection against changing device counts, including
    # stale nonzero tails from the preceding full solve and partial ballot words.
    select_graph = gpu.Graph()
    with select_graph.capture():
        select()
    active_pair = int(expected_ids[0]//4) if n else 0
    counts = list(dict.fromkeys(min(count,i) for i in (0,1,7,8,9,active_pair,active_pair+1,count))) + [0,count]
    for live in counts:
        live_count.copy_(np.array([live],dtype=np.int32))
        select_graph.replay()
        size_now = int(prefix[-1:].item())
        expected = expected_ids[expected_ids < 4*live]
        if size_now != len(expected) or status.numpy()[2]:
            raise ValueError(f"Invalid compacted endpoint count at {live} pairs: {size_now}")
        if size_now:
            np.testing.assert_array_equal(ids[:size_now].numpy(),expected)
    # Invalid device counts must be reported before the solver can publish.
    for bad in (-1,count+1):
        live_count.copy_(np.array([bad],dtype=np.int32))
        select_graph.replay()
        assert int(status.numpy()[2]) & 32
        status.zero_()
    live_count.copy_(np.array([count],dtype=np.int32))
    select_graph.replay()
    device_rows = (ids,prefix[-1:],owners,points,soft,pairs,geometry,coeff,stride,gamma)
    stage=DevicePreparation((select,),(chord,masks,prefix,temp,live_count,size))
    return device_rows,dict(source_pairs=count,selected_endpoints=n,capacity=capacity,endpoint_ids_exact=True,
                    verified_device_pair_counts=counts, rejected_device_pair_counts=[-1,count+1],
                    max_coefficient_difference=maxdiff,max_rhs_difference=float(np.max(abs(h-rhs),initial=0.)),
                    select_and_pack_ms=times,selection_workspace_bytes=4*(words+words+1)+size.value),stage



class SourceRows(C.Structure):
    _fields_ = [(name,C.c_void_p) for name in ('box','owner','joint_cols','mesh_ids','mesh_count','pairs','points','modes',
                     'joint_values','joint_bounds','caps','anchor','trial','geometry','coeff','soft','xyz','thickness','plane_mask','status')]
    _fields_ += [(name,C.c_int) for name in ('boxes','joints','capacity','ns','stride')] + [('gamma',C.c_double),('allowance',C.c_float),('push',C.c_float)]


def bind_prepared_selection(library, source, plane, fixed, bodies, rigid_points, caps, packed,
                            cache, chords, live, capacity, masks, prefix, scan, ids):
    from shared_scenes import P, kernel, pointers
    inputs = [source,*pointers(plane,fixed),bodies,rigid_points,*pointers(caps,packed,cache)]
    types = [SourceRows,P,P,C.c_int,C.c_int,P,P,P]
    if hasattr(library,"spatial_prepare_chords"):
        name = "spatial_prepare_chords"
        chord_ptr = chords.data_ptr()
        inputs.append(chord_ptr)
        types.append(P)
    else:
        name = "spatial_prepare_geometry"
        chord_ptr = cache.data_ptr()+96*rigid_points
    prepare = kernel(library,name,types,inputs)
    select = kernel(library,"spatial_select_prepared",[SourceRows,P,P,C.c_int,P,P,P,P],
                    [source,chord_ptr,live,capacity,*pointers(masks,prefix,scan,ids)])
    return prepare,select


def host_columns(storage, rows, owner_columns):
    if not owner_columns:
        return storage[:14*rows].numpy().reshape(14, rows)
    bases = storage[:2*rows].numpy().reshape(rows, 2).T
    slots = np.arange(14, dtype=np.int32)
    return bases[slots // 7] + slots[:, None] % 7


def solve_device_rows(state, raw_owner, ns, caps, weights, joints, mesh, stages, plane_caps, fixed, ground, capture=None, compare_pack=()):
    import ctypes as C
    from cuda.bindings import runtime as cuda
    from prediction_time import checked
    from shared_scenes import gpu, OWNER_BACKEND, DeviceSimplex, Input, P, kernel, pointers

    lib, anchor, trial, modes, status = state
    jc,jv,jh = joints
    ids,mesh_count,owners,points,soft,pairs,geometry,coeff,stride,gamma = mesh
    # The reference orders each body's positive box faces before its negative faces.
    box = [(v,sign*axis) for b in range(anchor.shape[0]) for sign in (1,-1)
           for v in np.flatnonzero(raw_owner==b) for axis in (1,2,3)]
    faces = gpu.tensor(np.asarray(box,'i'))
    physical_caps = gpu.empty((len(caps),),dtype='float64')
    max_rows = len(box)+jh.shape[0]+ids.shape[0]
    columns = gpu.empty((2*max_rows,), dtype='int32')
    values = gpu.empty((14*max_rows,), dtype='float64')
    bounds = gpu.empty((max_rows,), dtype='float64')
    count = gpu.empty((1,),dtype='int32')

    xyz, thickness, mask = (gpu.tensor(buffer) for buffer in ground[:3])
    allowance, push = ground[3:]
    args = SourceRows(*pointers(faces,owners,jc,ids,mesh_count,pairs,points,modes,jv,jh,physical_caps,
                                anchor,trial,geometry,coeff,soft,xyz,thickness,mask,status),len(box),jh.shape[0],ids.shape[0],ns,stride,gamma,allowance,push)
    pack = kernel(lib,'spatial_pack_owner_velocity',[SourceRows,P,P,P,P],[args,*pointers(count,columns,values,bounds)])
    n=len(caps)
    packed=gpu.zeros((2*n+9,))
    packed[:n].fill_(1.)
    plane, fixed_bodies = gpu.tensor(plane_caps), gpu.tensor(np.asarray(fixed,'i'))
    setup_box = kernel(lib,"spatial_velocity_box_cost",[P,P,P,C.c_int,C.c_int,P,P],
                       [*pointers(soft,plane,fixed_bodies),ns,len(fixed),*pointers(physical_caps,packed)])
    setup_box()
    np.testing.assert_array_equal(physical_caps.numpy(),caps)
    costs = packed[n+9:].numpy()
    np.testing.assert_array_equal(costs,(weights*caps).astype('f'))
    zero=gpu.zeros((1,),dtype='int32')
    out=gpu.empty((n,)); dummy=gpu.empty((9,))
    q=Input(columns.data_ptr(),values.data_ptr(),bounds.data_ptr(),packed.data_ptr(),0,0,0,0,
            14,n,count.data_ptr(),zero.data_ptr(),0,0,1.)
    device=DeviceSimplex(OWNER_BACKEND.with_name('libspatial_simplex.so'),q,max_rows,dummy,out,status,8e-7)
    decompose = kernel(lib,"spatial_velocity_modes",[P,P,C.c_int,P,P],
                       [*pointers(anchor,trial),anchor.shape[0],*pointers(modes,status)])
    graph=gpu.Graph()
    with graph.capture():
        decompose()
        setup_box()
        for stage in stages: stage()
        pack()
        device.solve()
    times=[]
    full_graph_ms=[]
    events=[checked(cuda.cudaEventCreate()) for _ in range(3)]
    try:
        for repeat in range(6):
            for event,operation in zip(events,(pack,device.solve,None)):
                checked(cuda.cudaEventRecord(event,gpu.current_stream().cuda_stream))
                if operation: operation()
            checked(cuda.cudaEventSynchronize(events[-1]))
            if repeat:
                times.append([checked(cuda.cudaEventElapsedTime(a,b)) for a,b in zip(events,events[1:])])
        for repeat in range(6):
            checked(cuda.cudaEventRecord(events[0],gpu.current_stream().cuda_stream))
            graph.replay()
            checked(cuda.cudaEventRecord(events[-1],gpu.current_stream().cuda_stream))
            checked(cuda.cudaEventSynchronize(events[-1]))
            if repeat:full_graph_ms.append(checked(cuda.cudaEventElapsedTime(events[0],events[-1])))
    finally:
        for event in events:checked(cuda.cudaEventDestroy(event))
    import hashlib
    solution=out.numpy()
    if capture is not None:
        row_count=int(count.item())
        col = host_columns(columns,row_count,True)
        val = values[:14*row_count].numpy().reshape(14,-1)
        rhs = bounds[:row_count].numpy()
        # Reassemble identical inputs with explicit column IDs. Compare all
        # nonzero terms in source order, including duplicate-owner endpoints.
        explicit = gpu.empty((14*row_count,), dtype='int32')
        other = gpu.empty((14*row_count,), dtype='float64')
        other_rhs = gpu.empty((row_count,), dtype='float64')
        kernel(lib,'spatial_pack_selected_velocity',[SourceRows,P,P,P,P],
               [args,*pointers(count,explicit,other,other_rhs)])()
        dense_col = host_columns(explicit,row_count,False).T
        dense_val = other.numpy().reshape(14,-1).T
        np.testing.assert_array_equal(rhs, other_rhs.numpy())
        np.testing.assert_array_equal((val.T!=0).sum(1), (dense_val!=0).sum(1))
        np.testing.assert_array_equal(col.T[val.T!=0], dense_col[dense_val!=0])
        np.testing.assert_array_equal(val.T[val.T!=0], dense_val[dense_val!=0])
        np.savez_compressed(capture/'device-rows.npz',columns=col,values=val,bounds=rhs,
                            costs=costs,solution=solution)
    pack_times = {}
    if compare_pack:
        libraries = [lib, *(C.CDLL(str(path)) for path in compare_pack)]
        graphs = []
        names = [library._name for library in libraries]
        assembly_times={name:[] for name in names}
        reference = None
        chord,masks,prefix,scan,live_count,_=stages[1].buffers
        selection_buffers=[]
        preparation_source={}
        nv=len(raw_owner)
        cache=gpu.empty((max(1,15*(nv-ns)),),dtype="float64")
        for library in libraries:
            if hasattr(library,"spatial_select_prepared"):
                prepare, select = bind_prepared_selection(library,args,plane,fixed_bodies,len(fixed),nv-ns,
                        physical_caps,packed,cache,chord,live_count.data_ptr(),pairs.shape[0],masks,prefix,scan,ids)
                write=kernel(library,"spatial_pack_cached_velocity",[SourceRows,P,P,P,P,P],
                             [args,*pointers(count,columns,values,bounds,cache)])
            else:
                prepare,select=setup_box,stages[1]
                if hasattr(library,"spatial_select_endpoints_live") and hasattr(library,"spatial_velocity_box_cost"):
                    prepare=kernel(library,"spatial_velocity_box_cost",[P,P,P,C.c_int,C.c_int,P,P],
                                   [*pointers(soft,plane,fixed_bodies),ns,len(fixed),*pointers(physical_caps,packed)])
                    inputs=[*pointers(anchor,trial,modes,owners,points,soft),ns,nv,*pointers(pairs,geometry,coeff,live_count),
                            pairs.shape[0],stride,gamma,*pointers(chord,masks,prefix),ids.shape[0],*pointers(ids,status)]
                    types=[P,C.POINTER(C.c_size_t),*[P]*6,C.c_int,C.c_int,P,P,P,P,C.c_int,C.c_int,C.c_double,P,P,P,C.c_int,P,P]
                    size=C.c_size_t()
                    kernel(library,"spatial_select_endpoints_live",types,[None,C.byref(size),*inputs])()
                    temp=gpu.empty((max(1,(size.value+3)//4),),dtype="int32")
                    selection_buffers.append(temp)
                    select=kernel(library,"spatial_select_endpoints_live",types,[temp.data_ptr(),C.byref(size),*inputs])
                else:
                    preparation_source[library._name]=lib._name
                write=kernel(library,"spatial_pack_owner_velocity",[SourceRows,P,P,P,P],[args,*pointers(count,columns,values,bounds)])
            pair=[]
            for path in ((prepare,select,write),(write,)):
                group=gpu.Graph()
                with group.capture():
                    for _ in range(8):
                        for stage in path: stage()
                group.replay()
                pair.append(group)
            nrows = int(count.item())
            result = (nrows, *(hashlib.sha256(buf[:width*nrows].numpy().tobytes()).hexdigest()
                               for width,buf in ((2,columns),(14,values),(1,bounds))),
                      hashlib.sha256(ids[:int(mesh_count.item())].numpy().tobytes()).hexdigest())
            if status.numpy()[2] or (reference is not None and result!=reference):
                raise ValueError(f"Franka endpoint IDs or packed constraints differ for {library._name}")
            reference=result
            graphs.append(pair)
            pack_times[library._name] = []
        events = [checked(cuda.cudaEventCreate()) for _ in range(2)]
        try:
            for phase,times_by_library in enumerate((assembly_times,pack_times)):
                for repeat in range(12):
                    for i in np.roll(np.arange(len(graphs)),repeat):
                        checked(cuda.cudaEventRecord(events[0],gpu.current_stream().cuda_stream))
                        graphs[i][phase].replay()
                        checked(cuda.cudaEventRecord(events[1],gpu.current_stream().cuda_stream))
                        checked(cuda.cudaEventSynchronize(events[1]))
                        if repeat>=2:
                            times_by_library[names[i]].append(125*checked(cuda.cudaEventElapsedTime(*events)))
        finally:
            for event in events: checked(cuda.cudaEventDestroy(event))
    return solution.astype(float),dict(rows=int(count.item()),columns=n,stride=14,
                solution_sha256=hashlib.sha256(solution.tobytes()).hexdigest(),
                **({"paired_pack_us":pack_times,"paired_prepare_select_pack_us":assembly_times,"preparation_from_reference":preparation_source} if pack_times else {}),
                stats=device.stats.numpy().tolist(),device_status=status.numpy().tolist(),
                gpu_box_cost_exact=n,static_bodies=np.flatnonzero(fixed).tolist(),
                endpoint_intermediate_bytes_removed=ids.shape[0]*(14*(4+8)+8),
                workspace_bytes=sum(a.numel()*a.element_size() for a in device.buffers),
                pack_and_simplex_ms=times,geometry_through_simplex_graph_ms=full_graph_ms,native_geometry_to_solver=True)



def run(out, velocity=False, save_pivot_input=False, compare_pack=()):
    model=read(FR_MODEL); meta=json.loads(str(model['metadata']))
    z=read(FR/'pairs-1135.npz'); s=read(FR/'lp-1135-sources.npz'); old=read(FR/'lp-1135-0.npz')
    qa=z['anchor'].astype(float); qt=z['trial'].astype(float); delta=qt-qa
    owner=z['own']; ns=len(old['caps']); nb=len(qa); nv=len(owner)
    n=3*ns+7*nb
    weights=np.zeros(n); motion=np.zeros((nv,3,7)); cols=np.zeros((nv,7),dtype=int)
    chord=z['chord'].astype(float)
    for k in range(3): motion[:ns,k,k]=chord[:ns,k]
    cols[:ns,:3]=np.arange(3*ns).reshape(ns,3)
    energy=chord[:ns]**2
    weights[:3*ns]=np.divide(energy,energy.sum(1,keepdims=True),where=energy.sum(1,keepdims=True)>0,
                              out=np.zeros_like(energy)).ravel()
    soft_caps=np.ones((ns,3));soft_caps[:,2]=old['caps']
    bounds=[(0.,u) for u in soft_caps.ravel()]
    local_rows=[]; rhs=[]; bases=[]; radius=[]
    for i,body in enumerate(meta['bodies']):
        vs=np.flatnonzero(owner==i)
        points=z['points'][vs-ns].astype(float)
        start=3*ns+7*i
        if velocity:
            basis,rows,b=velocity_basis(qa[i],qt[i],points)
            # Each bounded matrix mode is accepted by at most one in magnitude.
            radius.append(abs(basis[:,3:].reshape(7,3,3)).sum(0).T)
            weights[start:start+7]=1/7
            bounds.extend([(0.,0.) if i==0 else (0.,1.)]*7)
        else:
            inertia=np.array(body['inertia']); moment=np.eye(3)*inertia.trace()/2-inertia
            ev,Q=np.linalg.eigh(moment/body['mass'])
            assert ev.min()>0
            R=Q*np.sqrt(3*ev)
            supports=np.vstack((points,R.T,-R.T))
            basis,rows,b= basis_and_bounds(qa[i],qt[i],supports)
            # Half the difference of the +/- mass-point motions cancels translation.
            d=delta[i,:3]+supports@delta[i,3:].reshape(3,3)
            lo=np.minimum(d,0.);hi=np.maximum(d,0.)
            a=(lo[-6:-3]-hi[-3:])*.5; b=(hi[-6:-3]-lo[-3:])*.5
            radius.append(np.maximum(abs(a),abs(b)).T@abs(np.linalg.inv(R)))
            momentum=np.r_[body['mass']*delta[i,:3],(moment@delta[i,3:].reshape(3,3)).ravel()]
            if delta[i]@momentum>0: weights[start:start+7]=basis@momentum/(delta[i]@momentum)
            else: weights[start]=1.
            bounds.extend([(0.,0.)]*7 if i==0 else [(0.,1.)]+[(None,None)]*6)
        bases.append(basis); local_rows.append(rows); rhs.append(b)
        motion[vs]=rows[:3*len(vs)].reshape(-1,3,7)
        cols[vs]=start+np.arange(7)
        chord[vs]=motion[vs].sum(axis=2) if velocity else motion[vs,:,0]
    bases=np.array(bases)
    pure=block_diag(local_rows,format='csr')
    matrices=[hstack((csr_matrix((pure.shape[0],3*ns)),pure))]
    joints=[]; joint_rhs=[]; ratios=[]
    for j in meta['joints']:
        p,c=j['parent'],j['child']
        U,V=[Rotation.from_quat(np.roll(j[side+'_quaternion'],-1)).as_matrix() for side in ('parent','child')]
        def pair(rp,rc,point):
            r=(qa[c,:3]-qa[p,:3] if point else 0)+rc@qa[c,3:].reshape(3,3)-rp@qa[p,3:].reshape(3,3)
            g=np.c_[-motion_at(bases[p],rp,point),motion_at(bases[c],rc,point)]
            return r,g
        sep,dp=pair(np.asarray(j['parent_position']),np.asarray(j['child_position']),True)
        small=[];budget=[]
        def box(r,g,tolerance):
            lim=np.maximum(abs(r),tolerance/np.sqrt(3))
            small.extend(np.r_[g,-g]);budget.extend(np.r_[lim-r,lim+r])
        if j['kind']=='prismatic':
            frame=qa[p,3:].reshape(3,3).T@U
            rows,b,rho=transverse_rows(frame,sep,bases[p],U,dp,radius[p])
            small.extend(rows);budget.extend(b);ratios.append(rho);axes=range(3)
        else:
            assert j['kind']=='revolute'
            box(sep,dp,.0001);axes=[2]
        for k in axes: box(*pair(U[:,k],V[:,k],False),.01)
        col=np.r_[3*ns+7*p+np.arange(7),3*ns+7*c+np.arange(7)]
        dense=np.zeros((len(small),7*nb)); dense[:,col-3*ns]=small
        joints.append(dense);joint_rhs.extend(budget)
    joint=csr_matrix(np.vstack(joints));matrices.append(hstack((csr_matrix((len(joint_rhs),3*ns)),joint)))
    rhs.append(joint_rhs)
    # On this capture every rigid mesh point clears the floor over its entire vertex box.
    np.testing.assert_array_equal(model['planes'],[[0.,0.,1.,0.]])
    rigid_floor=z['xyz'][ns:,2]+np.minimum(0.,chord[ns:,2])-model['collision_thickness'][ns:]
    assert np.all(rigid_floor>=-2e-7)
    total=kept=0
    selected_codes=[]
    for batch in np.array_split(np.arange(len(s['pairs'])),64):
        pairs=s['pairs'][batch]; edge=pairs[:,0]!=0
        e,h=np.where(edge[:,None] | (np.arange(4)<3))
        a=pairs[e,1+np.where(edge[e],h//2,0)]; b=pairs[e,1+np.where(edge[e],2+h%2,1+h)]
        normal=s['g'][batch[e],:3].astype(float)
        limit=float(old['gamma'])*s['coeff'][batch[e],h].astype(float)
        rigid=(a>=ns)|(b>=ns);limit[rigid]=np.maximum(0.,limit[rigid]-8e-7)
        # A vertex box bounds all seven modes, even the signed corrections.
        top=(np.maximum(0.,-normal*chord[a])+np.maximum(0.,normal*chord[b])).sum(1)
        select=top>limit-1e-14
        if velocity: selected_codes.append(4*batch[e[select]]+h[select])
        a,b,normal,limit=a[select],b[select],normal[select],limit[select]
        val=np.c_[-np.einsum('ij,ijk->ik',normal,motion[a]),np.einsum('ij,ijk->ik',normal,motion[b])]
        m=len(limit)
        mat=coo_matrix((val.ravel(),(np.repeat(np.arange(m),14),np.c_[cols[a],cols[b]].ravel())),shape=(m,n)).tocsr()
        matrices.append(mat);rhs.append(limit);total+=len(e);kept+=m
    A=vstack(matrices).tocsr();A.eliminate_zeros();rhs=np.concatenate(rhs)
    scale=np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(),abs(rhs));scale[scale==0]=1.
    args=dict(c=-weights,A_ub=A.multiply((1/scale)[:,None]),b_ub=rhs/scale,bounds=bounds,
              options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    ds=linprog(method='highs-ds',**args);ipm=linprog(method='highs-ipm',**args)
    assert ds.success and ipm.success,(ds.message,ipm.message)
    np.testing.assert_allclose(ds.fun,ipm.fun,rtol=0.,atol=2e-6)
    residual=float((A@ds.x-rhs).max()); assert residual<2e-9
    step=np.einsum('ib,ibj->ij',ds.x[3*ns:].reshape(nb,7),bases)
    _,_,anchor=joint_rows(meta,qa,qa,.0001,.01)
    excess=0.
    for t in np.linspace(0.,1.,21):
        q=qa+t*step
        _,_,actual=joint_rows(meta,q,q,.0001,.01)
        for ref,v in zip(anchor,actual):
            err=np.linalg.solve(v[5],v[2])[:2] if v[-1]=='slide' else v[2]
            excess=max(excess,float(np.max(abs(err)-ref[-2])))
    assert excess<2e-9
    report=dict(bounded_velocity=velocity,variables=n,source_pairs=len(s['pairs']),endpoint_rows=total,priced_mesh_rows=kept,
                joint_rows=joint.shape[0],parent_inverse_bounds=ratios,original_residual=residual,
                sampled_joint_excess=excess,objective=-ds.fun,objective_gap=abs(ds.fun-ipm.fun),
                min_rigid_floor_in_box_m=float(rigid_floor.min()))
    if velocity:
        caps=np.array([hi for _,hi in bounds])
        geometry=device_geometry(qa,qt)
        joint_data,report['gpu_joint_assembly'],joint_stage=device_joint_rows(meta,geometry,ns,joint,joint_rhs)
        mesh_start=pure.shape[0]+len(joint_rhs)
        mesh_data,report['gpu_mesh_assembly'],mesh_stage=device_mesh_rows(
            geometry,z,s,ns,float(old['gamma']),np.concatenate(selected_codes),A[mesh_start:],rhs[mesh_start:])
        fixed=[body["mode"] == "static" for body in meta["bodies"]]
        mask = np.zeros(nv,dtype='i')
        mask[z['tri'].ravel()]=1
        mask[z['edges'][:,:2].ravel()]=1
        ground=(z['xyz'],model['collision_thickness'],mask,8e-7*float(s['scale']),8e-7)
        closing=np.maximum(0.,-chord[ns:,2])
        budgets=np.maximum(0.,float(old['gamma'])*np.maximum(0.,z['xyz'][ns:,2]-model['collision_thickness'][ns:]-ground[3])-ground[4])
        assert np.all(closing[mask[ns:]!=0]<=budgets[mask[ns:]!=0])
        y,device=solve_device_rows(geometry,owner,ns,caps,weights,joint_data,mesh_data,(joint_stage,mesh_stage),
                                   old['caps'],fixed,ground,out if save_pivot_input else None,compare_pack)
        if save_pivot_input:
            unit=A.multiply(caps).tocsr()
            unit.eliminate_zeros()
            envelope=64*np.finfo(float).eps*(np.asarray(abs(unit).sum(1)).ravel()+abs(rhs))
            keep=np.asarray(unit.maximum(0).sum(1)).ravel()+envelope>rhs
            src=np.flatnonzero(keep)
            sub=unit[src]; budget=rhs[src]
            scale=np.maximum(np.asarray(abs(sub).max(1).toarray()).ravel(),abs(budget))
            scale[scale==0]=1.
            H=sub.multiply((1/scale)[:,None]).tocsr()
            cols=np.zeros((14,len(src)),np.int32)
            val=np.zeros((14,len(src)))
            for i in range(len(src)):
                a,b=H.indptr[i:i+2];cols[:b-a,i]=H.indices[a:b];val[:b-a,i]=H.data[a:b]
            np.savez_compressed(out/'reference-rows.npz',columns=cols,values=val,bounds=budget/scale,
                                source=src,costs=(weights*caps).astype('f'))
        device['input_rows']=A.shape[0]
        device['input_variables']=n
        if device['stats'][0]==0 and device['device_status'][2]==0:
            physical=caps*y
            device['original_excess']=float((A@physical-rhs).max())
            device['objective_difference']=float(weights@(ds.x-physical))
        device["reference_below_upper"]=int(np.sum((caps-ds.x>1e-6)&(weights>0)))
        report['device']=device
    (out/'spatial-franka.json').write_text(json.dumps(report,indent=2))
    if velocity:
        result=device
        assert not result['stats'][0] and not result['device_status'][2],result
        assert result.get("original_excess",float("inf")) < 2e-8, result
        assert abs(result["objective_difference"]) < 2e-6, result

