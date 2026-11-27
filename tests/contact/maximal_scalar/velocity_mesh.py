"""Bounded ABD velocity components in the existing sandwich shared-simplex frame graph."""
import ctypes as C

import numpy as np
from franka_shared_simplex import DeviceSimplex,Input,P
from shared_scenes import Field,gpu,kernel,pointers,programs
from spatial_rotation import velocity_basis
from scipy.sparse import block_diag, coo_matrix, vstack


class VelocityInput(Input):
    _fields_=[(name,P) for name in ("normal","delta","modes","owner")]+[("ns",C.c_int),("normal_stride",C.c_int),("unit_scale",P)]


class VelocityMesh:
    def __init__(self,solver,model,library):
        d=solver.dat
        g=solver.integration
        c=d.candidates
        header=c.I.numpy()[0]
        self.soft=ns=model.soft_vertex_count
        nb=len(model.bodies)
        nv=g.displacement.shape[1]
        assert not model.joints and not model.analytic_collision and not header[Field.dat_group]
        assert np.all(np.asarray(model.planes)[:,:2]==0)
        self.body=solver.body_transition.data
        self.owner=np.asarray(model.data.vertex_body)
        assert np.all(self.owner[:ns]==-1)
        self.rigid_points=self.body.points.numpy()[:,:,0].astype(float)
        assert len(self.rigid_points)==nv-ns
        full=[]
        for b in range(nb):
            points=self.rigid_points[self.owner[ns:]==b]
            if len(points)<4:
                full.append(0)
                continue
            singular=np.linalg.svd(points-points[0],compute_uv=False)
            full.append(int(singular[-1]>64*np.finfo(float).eps*len(points)*singular[0]))
        self.volume=gpu.tensor(np.array(full,dtype=np.int32))
        self.rest=gpu.tensor(self.rigid_points)
        self.owners=gpu.tensor(self.owner.astype('i'))
        self.modes=gpu.empty((nb,4,3,3),dtype="float64")
        self.point_modes=gpu.empty((nv-ns,8,3),dtype="float64")
        n=3*ns+7*nb
        self.alpha=gpu.empty((n,))
        self.unit_scale=gpu.empty((n,))
        self.caps=gpu.ones((2*n+9,))
        rows=6*(nv-ns)
        self.row_count=gpu.tensor(np.array([rows],np.int32))
        self.ids=gpu.empty((rows,7),dtype='int32')
        self.val=gpu.empty((rows,7),dtype="float64")
        self.bound=gpu.empty((rows,),dtype="float64")
        capacity=int(d.search_data.capacity)
        count=c.I.data_ptr()+4*Field.candidate_count
        pairs=c.I.data_ptr()+4*int(header[Field.dat_candidates])
        self.selected=gpu.empty((capacity,),dtype='int32')
        self.selected_count=gpu.empty((1,),dtype='int32')
        gamma=float(g.scalars.numpy()[0,header[Field.dat_gamma]])
        stride=c.Geometry.shape[-1]
        q=VelocityInput(0,self.val.data_ptr(),self.bound.data_ptr(),self.caps.data_ptr(),c.Coefficients.data_ptr(),
                        self.ids.data_ptr(),pairs,self.selected.data_ptr(),7,n,self.row_count.data_ptr(),
                        self.selected_count.data_ptr(),0,0,gamma,*pointers(c.Geometry,g.displacement,self.point_modes,self.owners),ns,stride,self.unit_scale.data_ptr())
        self.unused=gpu.empty((9,))
        self.simplex=DeviceSimplex(library,q,rows+4*capacity,self.unused,self.alpha,g.status,8e-7*float(g.scalars.numpy()[0,header[Field.length_scale]]))
        lib=self.simplex.lib
        self.header=gpu.BoundLaunch(programs().contact.dat_refine.header,c.I.as_cute(1),g.status.as_cute(1),capacity)
        self.prepare=kernel(lib,"prepare_velocity_mesh",
            [P,P,P,C.c_int,P,P,P,P,P,C.c_int,C.c_int,P,P,P,P,P,P],
            [*pointers(self.body.anchor,self.body.trial,self.modes),nb,*pointers(g.status,g.displacement,
             d.iteration.Caps,self.owners,self.rest),ns,nv,*pointers(self.volume,self.point_modes,self.ids,self.val,self.bound,self.caps)])
        types=[P,C.POINTER(C.c_size_t),C.c_int,P,P,P,P,P,P,C.c_int,C.c_int,C.c_double,P,P]
        args=[capacity,count,pairs,*pointers(c.Geometry,c.Coefficients,g.displacement,self.point_modes),ns,stride,gamma,
              *pointers(self.selected,self.selected_count)]
        size=C.c_size_t()
        query=kernel(lib,"select_velocity_pairs",types,[None,C.byref(size),*args])
        query()
        self.workspace=gpu.empty(((size.value+3)//4,),dtype='int32')
        if hasattr(lib,"solve_mesh_candidates"):
            self.select=None
            device=self.simplex
            self.frontend_blocks = C.c_int(device.frontend[0])
            self.simplex.solve=kernel(lib,"solve_mesh_candidates",
                [VelocityInput,*([P]*len(device.args)),C.c_double,C.c_int,P,C.c_int,P,P,P],
                [q,*device.args,device.tolerance,self.frontend_blocks,count,capacity,
                 *pointers(self.workspace,self.selected,self.selected_count)])
        else:
            self.select=kernel(lib,"select_velocity_pairs",types,[self.workspace.data_ptr(),C.byref(size),*args])
        self.publish=kernel(lib,"publish_velocity_mesh",[P]*7+[C.c_int]*3+[P],
            [*pointers(self.body.motion,g.displacement,d.iteration.Next,self.alpha,self.body.anchor,self.body.trial,self.modes),
             ns,nv,nb,g.status.data_ptr()])

    def solve(self):
        if self.select is not None:
            self.header()
        self.prepare()
        if self.select is not None:
            self.select()
        self.simplex.solve()

    def refine(self):
        self.solve()
        self.publish()

    def expected_pose(self,alpha):
        a,t=[q.numpy()[0].astype(float) for q in (self.body.anchor,self.body.trial)]
        return np.array([av+x@velocity_basis(av,tv,np.empty((0,3)))[0] for av,tv,x in zip(a,t,alpha.reshape(-1,7))])

    def audit(self,solver,directory,outer):
        from check_maximal_scalar_dat import solve
        ns=self.soft
        d=solver.dat
        c=d.candidates
        header=c.I.numpy()[0]
        count=int(header[Field.candidate_count]);offset=header[Field.dat_candidates]
        pair=header[offset:offset+5*count].reshape(-1,5)
        normal=c.Geometry.numpy()[0,:count,:3].astype(float)
        coeff=c.Coefficients.numpy()[0,:count].astype(float)
        delta=solver.integration.displacement.numpy()[0].astype(float)
        nv=len(delta); nb=len(self.modes.numpy())
        a,t=[q.numpy()[0].astype(float) for q in (self.body.anchor,self.body.trial)]
        limits=d.iteration.Caps.numpy()[0]
        box=self.caps.numpy()
        n=3*ns+7*nb
        alpha=self.alpha.numpy().astype(float)
        cols=np.zeros((nv,7),dtype=int)
        values=np.zeros((nv,3,7))
        cols[:ns,:3]=np.arange(3*ns).reshape(-1,3)
        for k in range(3): values[:ns,k,k]=delta[:ns,k]
        boxes=[]; bounds=[]
        for i in range(nb):
            vs=np.flatnonzero(self.owner==i)
            _,r,h=velocity_basis(a[i],t[i],self.rigid_points[vs-ns])
            values[vs]=r[:3*len(vs)].reshape(-1,3,7)
            cols[vs]=3*ns+7*i+np.arange(7)
            h.reshape(2,-1,3)[:,:,2]*=limits[nv+i]
            boxes.append(r);bounds.extend(h)
        edge=pair[:,0]!=0
        e,h=np.where(edge[:,None]|(np.arange(4)<3))
        u=pair[e,1+np.where(edge[e],h//2,0)]
        v=pair[e,1+np.where(edge[e],2+h%2,1+h)]
        val=np.c_[-np.einsum('ij,ijk->ik',normal[e],values[u]),np.einsum('ij,ijk->ik',normal[e],values[v])]
        mesh=coo_matrix((val.ravel(),(np.repeat(np.arange(len(e)),14),np.c_[cols[u],cols[v]].ravel())),shape=(len(e),n))
        from scipy.sparse import csr_matrix
        A=vstack((block_diag([csr_matrix((0,3*ns)),*boxes]),mesh)).tocsr()
        h=np.r_[bounds,self.simplex.q.gamma*coeff[e,h]]
        caps=np.r_[np.column_stack((np.ones((ns,2)),limits[:ns])).ravel(),np.ones(7*nb)]; weight=box[n+9:].astype(float)
        limited=bool(np.any(A@caps>h+1e-13))
        if limited:
            # Smaller velocity columns can be very strongly constrained. Keep the
            # original bounds and use a change of units for the independent LP.
            # A zero device scale is deliberately a unit scale here.
            units=self.unit_scale.numpy().astype(float)
            units[units==0.]=1.
            ref=units*solve(A.multiply(units).tocsr(),h,caps/units,weight*units)
        else:
            ref=caps
        excess=float(max(0.,np.max(A@alpha-h),np.max(alpha-caps),-alpha.min()))
        gap=float(abs(weight@(alpha-ref)))
        if limited and gap>1e-4:
            # A physical residual alone is inconclusive for nearly parallel rows.
            # Check an independently scaled LP and its dual bound before reporting a gap.
            from mesh_lp_reference import highs_reference
            ref, upper, _, _ = highs_reference(A,h,caps,weight)
            gap=max(abs(float(upper)-weight@alpha), abs(weight@(alpha-ref)))
        if excess>2e-7 or gap>1e-4 or self.simplex.stats.numpy()[0]:
            selected=self.selected.numpy()[:int(self.selected_count.item())]
            np.savez_compressed(self.output/"failed-step.npz",data=A.data,indices=A.indices,indptr=A.indptr,
                    shape=A.shape,rhs=h,caps=caps,cost=weight,selected=selected,endpoint_pair=e,
                    ns=ns,qa=a,qt=t,ref=ref,stats=self.simplex.stats.numpy(),alpha=alpha,unit=self.unit_scale.numpy(),
                    raw_caps=box[:n],gpu_ids=self.ids.numpy(),gpu_val=self.val.numpy(),gpu_bound=self.bound.numpy(),
                    gpu_modes=self.point_modes.numpy(),normal=normal,pairs=pair,soft_delta=delta[:ns],owner=self.owner)

            raise ValueError((outer,excess,gap,self.simplex.stats.numpy()))
        return limited,excess,gap
