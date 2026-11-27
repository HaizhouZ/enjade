"""Read the assembled BSR matrix for frozen-system analysis."""
import numpy as np
from scipy.sparse import bsr_matrix,block_diag

def matrix(d):
    n=d.residual.shape[0];rp=d.rows.numpy();meta=d.metadata.numpy();vals=d.coefficients.numpy();inv=d.inverse.numpy().astype(float)
    lens=rp[1:4*n:4]-rp[:4*n:4];ends=np.cumsum(lens);starts=ends-lens
    pos=np.repeat(rp[:4*n:4],lens)+np.arange(int(ends[-1]))-np.repeat(starts,lens)
    cols=meta[pos,0];refs=meta[pos,1];off=refs>>2
    blocks=vals[off[:,None]+np.arange(9)].reshape(-1,3,3).astype(float)
    sym=(refs&2)!=0;blocks[sym]=vals[off[sym,None]+np.array([0,1,2,1,3,4,2,4,5])].reshape(-1,3,3)
    tr=(refs&1)!=0;blocks[tr]=blocks[tr].transpose(0,2,1)
    A=bsr_matrix((blocks,cols,np.r_[0,ends]),shape=(n*3,n*3)).tocsr();soft=d.soft
    diag=np.zeros((n,3,3));diag[:soft]=inv[:soft*3,3:6].reshape(soft,3,3)
    A+=bsr_matrix((diag,np.arange(n),np.arange(n+1)),shape=A.shape).tocsr()
    mb=list(inv[:soft*3,:3].reshape(soft,3,3))
    for b in range(d.bodies):
        k=soft*3+b*d.body_dofs;mb.append(inv[k:k+d.body_dofs,:d.body_dofs])
    M=block_diag(mb,format='csr');return A,M,M.diagonal()>0
