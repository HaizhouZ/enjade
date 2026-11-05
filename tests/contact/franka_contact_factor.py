"""Coherent normal-K experiment; original native PCG, no additional solve.

Supersedes the inconsistent factorial76/77 transfer. Tangential stiffness stays
native, but its Coulomb cap and activation use the same normal force as assembly.
"""
import numpy as np
from scipy import sparse
from scipy.linalg.lapack import sgetrf, sgetri
from vertex_lab.solver.coupled_contact import CoupledContactSolve, primal_contact_coefficients

TRI = np.array([[0,1,2],[1,3,4],[2,4,5]])
UPPER = np.triu_indices(3)


class ContactFactor:
    def __init__(self, solver, model, dt, zero_birth, *, enabled=True, oracle=None):
        self.solver, self.model, self.dt = solver, model, np.float32(dt)
        self.zero_birth, self.enabled, self.oracle = zero_birth, enabled, oracle
        self.data = solver.assembly.data
        assert self.data.body_dofs in (6,12)
        self.vertex_body = np.repeat(np.arange(len(model.bodies)), [len(b.points) for b in model.bodies])
        self.original_pcg = solver.pcg.solve
        self.records, self.keys, self.internal = [], set(), {}
        self.outer = 0
        self.state = {}
        solver.pcg.solve = self.solve
        solver.dual_calls += (self.endpoint,)
        if enabled: solver.contact_recovery.calls=(self.recover,*solver.contact_recovery.calls)
        if enabled and solver.linesearch is not None:
            from contact_work import ContactWork
            self.line_work=ContactWork(self)

    def operator(self):
        data = self.data
        rows, metadata = data.rows.numpy(), data.metadata.numpy()
        coeff, inverse = data.coefficients.numpy(), data.inverse.numpy()
        nodes = len(inverse)//3
        counts = rows[1:4*nodes:4]-rows[:4*nodes:4]
        left = np.repeat(np.arange(nodes), counts)
        starts = np.repeat(rows[:4*nodes:4], counts)
        offsets = np.arange(len(left))-np.repeat(np.cumsum(counts)-counts, counts)
        entries = metadata[starts+offsets]
        right, ref = entries[:,0], entries[:,1]
        block = coeff[np.minimum((ref>>2)[:,None]+np.arange(9),len(coeff)-1)].reshape(-1,3,3).copy()
        sym = (ref&2)!=0
        block[sym] = coeff[(ref[sym]>>2)[:,None]+np.arange(6)][:,TRI]
        transpose = (ref&1)!=0
        block[transpose] = block[transpose].transpose(0,2,1)
        rr = (left[:,None,None]*3+np.arange(3)[None,:,None])+np.zeros((1,1,3),int)
        cc = (right[:,None,None]*3+np.arange(3)[None,None,:])+np.zeros((1,3,1),int)
        matrix = sparse.coo_matrix((block.ravel(),(rr.ravel(),cc.ravel())),shape=(nodes*3,nodes*3)).tocsr()
        soft = data.soft
        sr = np.arange(soft)[:,None,None]*3+np.arange(3)[None,:,None]+np.zeros((1,1,3),int)
        sc = np.arange(soft)[:,None,None]*3+np.arange(3)[None,None,:]+np.zeros((1,3,1),int)
        matrix += sparse.coo_matrix((inverse[:3*soft,3:6].ravel(),(sr.ravel(),sc.ravel())),shape=matrix.shape).tocsr()
        free = np.zeros(nodes*3,bool)
        free[:3*soft] = np.diagonal(inverse[:3*soft,:3].reshape(-1,3,3),axis1=1,axis2=2).ravel()>0
        for i in range(data.bodies):
            dofs=data.body_dofs;at=3*soft+dofs*i
            free[at:at+dofs]=np.diag(inverse[at:at+dofs,:dofs])>0
        self.layout = left,right,ref,coeff,inverse
        return matrix, free

    def capture(self):
        solver = self.solver
        history = solver.contact.history
        count = int(solver.integration.status.numpy()[0,1])
        slots = history.rows.numpy()[0,:count].astype(np.int32)
        rows = solver.contact.inputs.numpy()[0,slots]
        state = history.state.numpy()[0,slots]
        data = history.data.numpy()[0][:,slots].T
        q = solver.integration.trial.numpy()[0]
        pr,ps,pd = CoupledContactSolve.plane_rows(solver,q)
        pairs = solver.plane_pairs.copy()
        if len(pairs): pd[:,13]=solver.plane.data.table.numpy()[0,pairs[:,0],9]
        rows,state,data = [np.concatenate(parts) for parts in ((rows,pr),(state,ps),(data,pd))]
        ids,weights=rows[:,:4].copy().view(np.int32),rows[:,4:8]
        matrix,free=self.operator()
        rhs=self.data.rhs.numpy().reshape(-1).copy()
        body=solver.body_transition.data
        centers=body.trial.numpy()[0,:,:3]
        basis=body.basis.numpy()[0] if self.data.body_dofs==12 else None
        points=body.points.numpy()[:,:,0] if basis is not None else None
        r,c,v=[],[],[]
        eye=np.eye(3,dtype=np.float32)
        for corner in range(4):
            valid=np.flatnonzero((ids[:,corner]>=0)&(weights[:,corner]!=0))
            vi=ids[valid,corner];w=weights[valid,corner]
            for is_body in (False,True):
                mask=(vi>=self.data.soft)==is_body
                vertices=vi[mask];contacts=valid[mask]
                if is_body:
                    bi=self.vertex_body[vertices-self.data.soft]
                    node=3*self.data.soft+self.data.body_dofs*bi
                    if basis is not None:
                        material=points[vertices-self.data.soft]
                        block=basis[bi,:3,:].copy()
                        for part in range(3): block+=material[:,part,None,None]*basis[bi,3+3*part:6+3*part,:]
                    else:
                        xyz=q[vertices]-centers[bi]
                        block=np.zeros((len(bi),3,6),np.float32);block[:,:,:3]=eye
                        block[:,0,4]=xyz[:,2];block[:,0,5]=-xyz[:,1]
                        block[:,1,3]=-xyz[:,2];block[:,1,5]=xyz[:,0]
                        block[:,2,3]=xyz[:,1];block[:,2,4]=-xyz[:,0]
                else:
                    node=3*vertices;block=np.broadcast_to(eye,(len(vertices),3,3)).copy()
                block*=w[mask,None,None]
                rr=np.broadcast_to(3*contacts[:,None,None]+np.arange(3)[None,:,None],block.shape)
                cc=np.broadcast_to(node[:,None,None]+np.arange(block.shape[2])[None,None,:],block.shape)
                r.append(rr.ravel());c.append(cc.ravel());v.append(block.ravel())
        J=sparse.coo_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(3*len(rows),len(rhs))).tocsr()
        J=J.multiply(free).tocsr();J.eliminate_zeros()
        H=rows[:,11:17][:,TRI]
        def blocks(values):
            return sparse.bsr_matrix((values,np.arange(len(values)),np.arange(len(values)+1)),shape=(3*len(values),3*len(values))).tocsr()
        HJ=blocks(H)@J
        bulk_diag=matrix.diagonal()-np.asarray(J.multiply(HJ).sum(axis=0)).ravel()
        assert np.all(bulk_diag[free]>0), 'Nonpositive bulk diagonal'
        inv=np.zeros_like(bulk_diag);inv[free]=1/bulk_diag[free]
        normal=state[:,4:7]
        Jn=J[0::3].multiply(normal[:,0,None])+J[1::3].multiply(normal[:,1,None])+J[2::3].multiply(normal[:,2,None])
        s=np.asarray(Jn.multiply(Jn).multiply(inv).sum(axis=1)).ravel()
        keys=[(0,int(a),int(b)) for a,b in history.keys.numpy()[0][:,slots].T]
        keys += [(1,int(a),int(b)) for a,b in pairs]
        self.before_keys=self.keys.copy()
        native_prior=state.copy()
        prior=self.keys if self.outer%5 else set()
        born=np.array([key not in prior for key in keys],bool)
        self.keys=set(keys)
        if self.zero_birth: state[born,:3]=0
        relative=np.sum(q[np.maximum(ids,0)]*weights[:,:,None]*(ids>=0)[:,:,None],axis=1)
        slip=relative-data[:,:3]
        ns=np.sum(normal*slip,axis=1)
        depth=data[:,15]-np.sum(normal*relative,axis=1)
        gap=-np.where(depth<0,depth,depth-data[:,14])
        kt=state[:,3]
        oldn=np.sum(normal*state[:,:3],axis=1)
        assert np.all(data[:,13]==0), 'Candidate does not change contact damping'
        lam=np.zeros((len(rows),3),np.float32);lam[:,0]=oldn/(self.dt*self.dt)
        previous=self.internal if self.outer%5 else {}
        for i,key in enumerate(keys):
            if key in previous: lam[i,0]=previous[key]
        g=np.zeros_like(lam);g[:,0]=gap
        scale=np.repeat(np.maximum(s,np.float32(1e-12))[:,None],3,axis=1)
        omega,D,t=primal_contact_coefficients(g,scale,lam,data[:,12],self.dt)
        K=(omega.ravel()**2/D).reshape(-1,3)[:,0]
        fn=np.maximum(np.float32(0),oldn-K*gap)
        ft=state[:,:3]-normal*oldn[:,None]-kt[:,None]*(slip-normal*ns[:,None])
        ft*=np.minimum(np.float32(1),data[:,12]*fn/np.maximum(np.linalg.norm(ft,axis=1),np.float32(1e-30)))[:,None]
        force=(normal*fn[:,None]+ft)*state[:,7,None]
        tang=np.where((fn>0)&(data[:,12]>0),kt,np.float32(0))
        h=(tang[:,None,None]*eye+(np.where(fn>0,K,np.float32(0))-tang)[:,None,None]*normal[:,:,None]*normal[:,None,:])*state[:,7,None,None]
        cone=np.linalg.norm(ft,axis=1)-data[:,12]*fn
        assert np.all(cone<=32*np.finfo(np.float32).eps*np.maximum(1,fn)), 'Inconsistent Coulomb intercept'
        delta=(J.T@blocks(h-H)@J).tocsr()
        out_rhs=rhs+np.asarray(J.T@(force-rows[:,8:11]).ravel()).ravel()
        self.friction=data[:,12].copy()
        self.state=dict(slots=slots,pairs=pairs,prior=state,J=J,f=force,h=h,omega=omega[:,0],keys=keys,
                        parameters=data,slip=slip,depth=depth,kn=K,kt=kt)
        self.state.update(native_prior=native_prior,native_force=rows[:,8:11].copy(),native_H=H)
        rec=dict(outer=self.outer,rows=len(rows),born=int(born.sum()),candidate_K_max=float(K.max(initial=0)),
                 cone_excess_N=float(np.maximum(cone,0).max(initial=0)))
        if self.oracle is not None:
            self.oracle(self,matrix+delta,out_rhs,force,h)
        self.pending=rec
        return matrix,delta,out_rhs

    def publish(self,matrix,delta,rhs):
        data=self.data
        left,right,ref,coeff,inverse=self.layout
        delta=(delta+delta.T)*np.float32(.5)
        target=matrix+delta
        nodes=matrix.shape[0]//3
        pair=np.minimum(left,right).astype(np.int64)*nodes+np.maximum(left,right)
        unique=np.unique(np.stack((ref>>2,pair),axis=1),axis=0)
        offsets,uses=np.unique(unique[:,0],return_counts=True)
        eligible=(uses[np.searchsorted(offsets,ref>>2)]==1)&~((left==right)&(left<data.soft))
        candidates=np.flatnonzero(eligible)
        order=np.lexsort(((ref[candidates]&2)!=0,pair[candidates]))
        candidates=candidates[order]
        sorted_pair=pair[candidates]
        chosen=candidates[np.r_[sorted_pair[1:]!=sorted_pair[:-1],True]] if len(candidates) else candidates
        rr=left[chosen,None,None]*3+np.arange(3)[None,:,None]+np.zeros((1,1,3),int)
        cc=right[chosen,None,None]*3+np.arange(3)[None,None,:]+np.zeros((1,3,1),int)
        value=np.asarray(delta[rr.ravel(),cc.ravel()]).reshape(-1,3,3)
        trans=(ref[chosen]&1)!=0;value[trans]=value[trans].transpose(0,2,1)
        sym=(ref[chosen]&2)!=0
        for mask,vals in ((sym,value[:,UPPER[0],UPPER[1]]),(~sym,value.reshape(-1,9))):
            idx=(ref[chosen[mask]]>>2)[:,None]+np.arange(vals.shape[1])
            coeff[idx]+=vals[mask]
        soft=data.soft
        rr=np.arange(soft)[:,None,None]*3+np.arange(3)[None,:,None]+np.zeros((1,1,3),int)
        cc=np.arange(soft)[:,None,None]*3+np.arange(3)[None,None,:]+np.zeros((1,3,1),int)
        inverse[:3*soft,3:6]+=np.asarray(delta[rr.ravel(),cc.ravel()]).reshape(-1,3)
        diag=np.asarray(target[rr.ravel(),cc.ravel()]).reshape(-1,3,3)
        for i,block in enumerate(diag):
            if np.any(inverse[3*i:3*i+3,:3]): inverse[3*i:3*i+3,:3]=self.inverse(block)
        for i in range(data.bodies):
            dofs=data.body_dofs;at=3*soft+dofs*i
            if np.any(inverse[at:at+dofs,:dofs]):
                inverse[at:at+dofs,:dofs]=self.inverse(target[at:at+dofs,at:at+dofs].toarray())
        data.coefficients.copy_(coeff);data.inverse.copy_(inverse);data.rhs.copy_(rhs)
        # Audit actual BSR publication each outer, never silently discard missing blocks.
        actual,_=self.operator()
        error=float(abs((actual-target).data).max(initial=0))
        magnitude=float(abs(target.data).max(initial=1))
        assert error<=32*np.finfo(np.float32).eps*magnitude, ('BSR transfer',error,magnitude)
        self.pending['bsr_error']=error
        self.pending['bsr_relative_error']=error/magnitude

    @staticmethod
    def inverse(matrix):
        assert matrix.dtype==np.float32 and matrix.shape in ((3,3),(6,6),(12,12))
        lu,piv,info=sgetrf(np.array(matrix,order='F',copy=True),overwrite_a=True)
        assert info==0,info
        result,info=sgetri(lu,piv,overwrite_lu=True)
        assert info==0 and np.isfinite(result).all(),info
        return result

    def solve(self):
        if self.enabled:
            matrix,delta,rhs=self.capture()
            self.publish(matrix,delta,rhs)
        self.original_pcg()
        self.outer+=1

    def recover(self):
        if self.enabled:
            st=self.state;dx=self.data.displacement.numpy().reshape(-1)
            point_step=np.asarray(st['J']@dx).reshape(-1,3)
            f=st['f']-np.einsum('mab,mb->ma',st['h'],point_step)
            normal=st['prior'][:,4:7]
            fn=np.einsum('mi,mi->m',f,normal)
            ft=f-normal*fn[:,None];fn=np.maximum(fn,np.float32(0))
            ft*=np.minimum(np.float32(1),self.friction*fn/np.maximum(np.linalg.norm(ft,axis=1),np.float32(1e-30)))[:,None]
            self.force=normal*fn[:,None]+ft
            self.fn=fn

    def endpoint(self):
        if not self.enabled:return
        st=self.state;slots,pairs=st['slots'],st['pairs'];size=len(slots)
        history=self.solver.contact.history.state.numpy()
        history[0,slots,:3]=self.force[:size]
        history[0,slots,7]=np.where(self.fn[:size]>0,1,st['prior'][:size,7]*np.float32(.9))
        plane=self.solver.plane.data.state.numpy()
        plane[pairs[:,0],pairs[:,1],:3,0]=self.force[size:]
        self.solver.contact.history.state.copy_(history)
        self.solver.plane.data.state.copy_(plane)
        internal=np.zeros_like(self.fn)
        np.divide(self.fn,self.dt*self.dt*st['omega'],out=internal,where=st['omega']!=0)
        assert np.isfinite(internal).all() and np.isfinite(self.force).all()
        self.internal=dict(zip(st['keys'],internal))
        self.pending['force_max']=float(abs(self.force).max(initial=0))
        if self.solver.linesearch is not None:
            self.pending['line_search_alpha']=float(self.solver.linesearch.stats.numpy()[0,0])
        self.records.append(self.pending)
