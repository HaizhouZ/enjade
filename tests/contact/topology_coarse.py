"""Fixed cloth topology subspace; current full-system Galerkin correction."""
import json,time,csv,hashlib
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import eigsh
from scipy.linalg import cho_factor,cho_solve,qr
from threadpoolctl import threadpool_limits
from run_bulk_inverse import matrix

class TopologyBasis:
    def __init__(self,model,out):
        t=time.perf_counter();n=model.soft_vertex_count
        tri=np.asarray(model.surface_triangles);tri=tri[np.all(tri<n,axis=1)]
        edges=np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
        adj=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n)).tocsr()
        L=diags(np.asarray(adj.sum(1)).ravel())-adj
        with threadpool_limits(limits=1):
            values,vectors=eigsh(L,k=64,which='SM',v0=np.sin(np.arange(n)+.3),tol=1e-10)
        order=np.argsort(values);self.values=values[order];self.vectors=vectors[:,order]
        err=float(np.linalg.norm(L@self.vectors-self.vectors*self.values));orth=float(np.linalg.norm(self.vectors.T@self.vectors-np.eye(64)))
        assert err<1e-7 and orth<1e-8,(err,orth)
        self.n=n;self.report=dict(scalar_modes=64,construction='unique triangle-edge combinatorial Laplacian; no geometry or mechanics',topology_sha256=hashlib.sha256(edges.tobytes()).hexdigest(),eigen_residual=err,orthogonality_error=orth,setup_seconds=time.perf_counter()-t,eigenvalues=self.values.tolist())
        np.savez_compressed(out/'topology-basis.npz',edges=edges,eigenvalues=self.values,vectors=self.vectors)
        (out/'topology-basis.json').write_text(json.dumps(self.report,indent=2))

class CoarseCorrection:
    def __init__(self,s,basis,k,out,include_body=True):
        self.s=s;self.basis=basis;self.k=k;self.out=out;self.include_body=include_body;self.native=s.pcg.solve;self.Z=None;self.rows=[];s.pcg.solve=self.solve
    def solve(self):
        self.native()
        t=time.perf_counter();d=self.s.assembly.data
        if np.any(d.diagnostic.numpy()):raise ValueError('Native diagnostic before coarse correction')
        with threadpool_limits(limits=1):
            A,M,free=matrix(d);Af=A[free][:,free].tocsr();b=d.rhs.numpy().astype(float);bf=b[free];xx=d.solution.numpy().reshape(-1).copy();x=xx[free].astype(float)
            r=bf-Af@x;nr=d.residual.numpy().reshape(-1)[free].astype(float)
            identity=float(np.linalg.norm(r-nr)/max(np.linalg.norm(bf),1e-30))
            if not self.rows and identity>1e-4:raise ValueError(('Native operator decode',identity))
            if self.Z is None:
                cloth=np.kron(self.basis.vectors[:,:self.k],np.eye(3))
                body=np.flatnonzero(free & (np.arange(len(free))>=3*d.soft)) if self.include_body else np.empty(0,dtype=int)
                Z=np.zeros((len(free),3*self.k+len(body)));Z[:3*d.soft,:3*self.k]=cloth
                Z[body,3*self.k+np.arange(len(body))]=1
                Z=Z[free];self.Z,_=qr(Z,mode='economic');self.free=free.copy()
                if not self.include_body:assert np.count_nonzero(self.Z[np.flatnonzero(free)>=3*d.soft])==0
                assert np.linalg.matrix_rank(Z)==Z.shape[1]
                np.savez_compressed(self.out/'mapping.npz',Z=self.Z,free=free)
            assert np.array_equal(self.free,free)
            Z=self.Z;AZ=Af@Z;E=Z.T@AZ;asym=float(np.linalg.norm(E-E.T)/max(np.linalg.norm(E),1e-30))
            if asym>1e-6:raise ValueError(('Coarse asymmetry',asym))
            # Exact symmetric quadratic uses symmetric part; measured assembly
            # roundoff asymmetry is reported, never a changed eigenvalue/shift.
            E=(E+E.T)*.5;fac=cho_factor(E,lower=True,check_finite=False)
            cr=Z.T@r;y=cho_solve(fac,cr,check_finite=False);dx=Z@y;new=x+dx
            energy=float(cr@y);projected=float(np.linalg.norm(Z.T@(bf-Af@new))/max(np.linalg.norm(cr),1e-30))
            if energy < -1e-14 or projected>1e-5:raise ValueError(('Coarse identity',energy,projected))
            xx[free]=new.astype(np.float32);rr=np.zeros_like(b,dtype=np.float32);rr[free]=bf-Af@xx[free].astype(float)
            d.solution.copy_(xx.reshape(d.solution.shape));d.residual.copy_(rr.reshape(d.residual.shape))
            self.s.pcg.soft_result[:d.soft].copy_(xx[:3*d.soft].reshape(d.soft,3))
            if d.bodies:d.body_direction.copy_(np.einsum('bij,bj->bi',d.body_basis.numpy()[0],xx[3*d.soft:].reshape(d.bodies,d.body_dofs))[None].astype(np.float32))
        self.rows.append(dict(outer=len(self.rows)+1,scalar_modes=self.k,coarse_dimension=Z.shape[1],native_residual_identity=identity,coarse_asymmetry=asym,projected_residual_ratio=projected,correction_energy=energy,correction_norm=float(np.linalg.norm(dx)),native_residual_norm=float(np.linalg.norm(r)),published_residual_norm=float(np.linalg.norm(rr)),rhs_norm=float(np.linalg.norm(bf)),seconds=time.perf_counter()-t))
    def export(self):
        if self.rows:
            with (self.out/'coarse-solves.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)

class PreCoarseCorrection(CoarseCorrection):
    """Fixed-space initial guess, followed by unchanged native residual solve."""
    def solve(self):
        t=time.perf_counter();d=self.s.assembly.data
        if np.any(d.diagnostic.numpy()):raise ValueError('Native diagnostic before coarse correction')
        b_saved=d.rhs.numpy().copy()
        with threadpool_limits(limits=1):
            A,M,free=matrix(d);Af=A[free][:,free].tocsr();bf=b_saved[free].astype(float)
            if self.Z is None:
                cloth=np.kron(self.basis.vectors[:,:self.k],np.eye(3))
                body=np.flatnonzero(free & (np.arange(len(free))>=3*d.soft)) if self.include_body else np.empty(0,dtype=int)
                Z=np.zeros((len(free),3*self.k+len(body)));Z[:3*d.soft,:3*self.k]=cloth
                Z[body,3*self.k+np.arange(len(body))]=1;Z=Z[free]
                self.Z,_=qr(Z,mode='economic');self.free=free.copy()
                assert np.linalg.matrix_rank(Z)==Z.shape[1]
                if not self.include_body:assert np.count_nonzero(self.Z[np.flatnonzero(free)>=3*d.soft])==0
                np.savez_compressed(self.out/'mapping.npz',Z=self.Z,free=free)
            assert np.array_equal(self.free,free)
            Z=self.Z;AZ=Af@Z;E=Z.T@AZ;asym=float(np.linalg.norm(E-E.T)/max(np.linalg.norm(E),1e-30))
            if asym>1e-6:raise ValueError(('Coarse asymmetry',asym))
            E=(E+E.T)*.5;fac=cho_factor(E,lower=True,check_finite=False)
            cr=Z.T@bf;y=cho_solve(fac,cr,check_finite=False);x0=Z@y
            remain=bf-Af@x0;energy=float(cr@y);projected=float(np.linalg.norm(Z.T@remain)/max(np.linalg.norm(cr),1e-30))
            if energy < -1e-14 or projected>1e-5:raise ValueError(('Coarse identity',energy,projected))
            modified=b_saved.copy();modified[free]=remain.astype(np.float32)
            try:
                d.rhs.copy_(modified);self.native()
                delta=d.solution.numpy().reshape(-1).copy()
                native_r=d.residual.numpy().reshape(-1)[free].astype(float)
                true_r=modified[free].astype(float)-Af@delta[free].astype(float)
                identity=float(np.linalg.norm(true_r-native_r)/max(np.linalg.norm(modified[free]),1e-30))
                if not self.rows and identity>1e-4:raise ValueError(('Native operator decode',identity))
            finally:d.rhs.copy_(b_saved)
            assert np.array_equal(d.rhs.numpy(),b_saved)
            xx=delta.copy();xx[free]=(delta[free].astype(float)+x0).astype(np.float32)
            rr=np.zeros_like(b_saved,dtype=np.float32);rr[free]=bf-Af@xx[free].astype(float)
            d.solution.copy_(xx.reshape(d.solution.shape));d.residual.copy_(rr.reshape(d.residual.shape))
            self.s.pcg.soft_result[:d.soft].copy_(xx[:3*d.soft].reshape(d.soft,3))
            if d.bodies:d.body_direction.copy_(np.einsum('bij,bj->bi',d.body_basis.numpy()[0],xx[3*d.soft:].reshape(d.bodies,d.body_dofs))[None].astype(np.float32))
        self.rows.append(dict(outer=len(self.rows)+1,scalar_modes=self.k,coarse_dimension=Z.shape[1],native_residual_identity=identity,coarse_asymmetry=asym,projected_residual_ratio=projected,final_projected_residual_norm=float(np.linalg.norm(Z.T@rr[free])),correction_energy=energy,correction_norm=float(np.linalg.norm(x0)),native_residual_norm=float(np.linalg.norm(native_r)),published_residual_norm=float(np.linalg.norm(rr)),rhs_norm=float(np.linalg.norm(bf)),seconds=time.perf_counter()-t))
