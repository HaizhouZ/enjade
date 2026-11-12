"""Native saturated friction: force preservation, matrix and recovery oracles."""
from pathlib import Path
import sys
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'src')]
import numpy as np
import tilelang.language.common as T
from vertex_lab.aot.backend import jit
from vertex_lab.common import runtime as gpu
from vertex_lab.contact.contact_area import ContactAlgo
from vertex_lab.contact.response import projected_force, project_recovered_force
from vertex_lab.assembly.bsr.runtime import AssemblyAlgo
from vertex_lab.assembly.data import PlaneStateData
from vertex_lab.solver.data import IntegrationData
from vertex_lab.common.fields import Field


@jit
def probe(count):
    contact = ContactAlgo.__new__(ContactAlgo)
    @T.prim_func
    def main(X: T.Tensor((count, 3), 'float32'),
             Data: T.Tensor((count, 16), 'float32'),
             State: T.Tensor((count, 4), 'float32'),
             Step: T.Tensor((count, 3), 'float32'),
             Out: T.Tensor((count, 11), 'float32')):
        with T.Kernel(T.ceildiv(count, 32), threads=32) as bx:
            for lane in T.Parallel(32):
                row = bx * 32 + lane
                if row < count:
                    x = T.alloc_local((3,), 'float32')
                    data = T.alloc_local((16,), 'float32')
                    state = T.alloc_local((4,), 'float32')
                    response = T.alloc_local((5,), 'float32')
                    slip = T.alloc_local((3,), 'float32')
                    normal = T.alloc_local((3,), 'float32')
                    force = T.alloc_local((3,), 'float32')
                    recovered = T.alloc_local((3,), 'float32')
                    for k in T.unroll(16): data[k] = Data[row, k]
                    for k in T.unroll(4): state[k] = State[row, k]
                    for k in T.unroll(3):
                        x[k] = X[row, k]
                        slip[k] = x[k] - data[k]
                        normal[k] = data[3+k]
                    contact.evaluate_response_values(x, data, state, 0.7, response)
                    for k in T.unroll(5): Out[row, k] = response[k]
                    nd = T.alloc_var('float32', init=0.0)
                    for k in T.unroll(3): nd += normal[k] * Step[row, k]
                    for k in T.unroll(3):
                        recovered[k] = response[k] - response[3]*Step[row,k] - response[4]*nd*normal[k]
                    project_recovered_force(normal, data[12], recovered)
                    for k in T.unroll(3): Out[row, 5+k] = recovered[k]
                    depth = T.alloc_var('float32', init=data[15])
                    for k in T.unroll(3): depth -= normal[k]*x[k]
                    fn, ns, kt, _ = projected_force(normal, slip, state, depth, data[14], state[3], data[12], force)
                    Out[row, 8] = fn
                    Out[row, 9] = ns
                    Out[row, 10] = kt
    return main


def plane_owner(I,F,Q,State,Active,Depth,Table):
    owner = AssemblyAlgo.__new__(AssemblyAlgo)
    owner.integration = IntegrationData(integers=I, scalars=F, positions=Q)
    owner.plane = PlaneStateData(state=State, active=Active, depth=Depth, table=Table)
    owner.initial_dt = 0.01
    return owner


@jit
def soft_plane_probe(count):
    @T.prim_func
    def main(I: T.Tensor((1, 65), 'int32'), F: T.Tensor((1, 4*count), 'float32'),
             Q: T.Tensor((1, count, 3), 'float32'),
             State: T.Tensor((1, count, 4, 1), 'float32'),
             Active: T.Tensor((1, count, 1), 'int32'),
             Depth: T.Tensor((1, count, 1), 'float32'),
             Table: T.Tensor((1, 1, 22), 'float32'),
             Out: T.Tensor((count, 12), 'float32')):
        owner = plane_owner(I,F,Q,State,Active,Depth,Table)
        with T.Kernel(T.ceildiv(count,32), threads=32) as block:
            for lane in T.Parallel(32):
                v=block*32+lane
                if v<count:
                    h=T.alloc_local((3,3),'float32')
                    f=T.alloc_local((1,),'float32')
                    for i in T.unroll(3):
                        for j in T.unroll(3): h[i,j]=0
                    for i in T.unroll(3):
                        owner.plane_diagonal(v,i,h,f)
                        Out[v,i]=f[0]
                        for j in T.unroll(3): Out[v,3+3*i+j]=h[i,j]
    return main


def check_planes(state):
    from check_contact_area import plane_probe
    n=8
    q=np.zeros((n,3),'float32'); q[7]=[.002,0,-.001]
    st=state[:n][None,:,:,None].copy()
    table=np.zeros((1,1,22),'float32');table[0,0,2]=1;table[0,0,21]=1
    table[0,0,8:10]=[.5,3]
    layout=np.zeros(65,'int32');layout[Field.particle_mass]=3*n
    f=gpu.zeros((4*n,));x=gpu.tensor(q);values=gpu.tensor(st)
    active=gpu.ones((1,n,1),dtype=gpu.int32);depth=gpu.zeros((1,n,1));tab=gpu.tensor(table)
    rigid=gpu.zeros((n,12));soft=gpu.zeros((n,12))
    plane_probe(n,tuple(layout),f,x,values,active,depth,tab,rigid)
    soft_plane_probe(n)(gpu.tensor(layout[None]),f.view(1,4*n),x.view(1,n,3),values,active,depth,tab,soft)
    np.testing.assert_allclose(soft.numpy(),rigid.numpy(),atol=1e-5)
    np.testing.assert_allclose(soft.numpy()[3], [1,0,2,250,0,0,0,250,0,0,0,1000],atol=1e-5)
    np.testing.assert_allclose(soft.numpy()[7], [1.5,0,3.003,750,0,0,0,750,0,0,0,1003],atol=3e-4)
    print('PASS actual soft/rigid plane assembly agrees: saturation, normal stiffness and damping')


def main():
    rng = np.random.default_rng(120)
    count = 128
    normal = rng.normal(size=(count,3)); normal /= np.linalg.norm(normal,axis=1)[:,None]
    # Axis-aligned rows include exact zero, sticking, transition and saturation.
    normal[:8] = [0,0,1]
    state = np.c_[rng.normal(size=(count,3)), np.full(count,1000.)].astype('float32')
    state[:8,:3] = [[0,0,2],[.5,0,2],[1,0,2],[4,0,2],[0,0,0],[4,0,0],[4,0,2],[4,0,2]]
    data = np.zeros((count,16), 'float32');data[:,3:6]=normal
    data[:,12]=.5; data[6,12]=0; data[:,13]=3
    x=rng.normal(size=(count,3)).astype('float32')*.001;x[:8]=0
    step=rng.normal(size=(count,3)).astype('float32')*.0001
    out=gpu.zeros((count,11));probe(count)(*[gpu.tensor(a) for a in (x,data,state,step)],out)
    actual=out.numpy()
    for i in range(count):
        n=data[i,3:6].astype(float);s=x[i].astype(float);lam=state[i,:3].astype(float)
        ns=n@s;fn=max(0.,n@lam-1000*(n@s));z=lam-n*(n@lam)-1000*(s-n*ns)
        radius=data[i,12]*fn;length=np.linalg.norm(z)
        a=min(1.,radius/max(length,1e-30)) if radius>0 else 0.
        force=fn*n+z*min(1.,radius/max(length,1e-30))
        eta=3. if fn>0 and ns<0 else 0.
        force=(force-eta*ns*n)*.7
        kt=1000*a;kn=1000. if fn>0 else 0.
        h=.7*(kt*np.eye(3)+(kn+eta-kt)*np.outer(n,n))
        np.testing.assert_allclose(actual[i,:3],force,atol=2e-6,rtol=3e-6)
        np.testing.assert_allclose(actual[i,3:5],[.7*kt,.7*(kn+eta-kt)],atol=3e-4,rtol=3e-6)
        assert np.linalg.eigvalsh(h).min()>-1e-8
        recovered=force-h@step[i];rn=max(0.,n@recovered);t=recovered-n*(n@recovered)
        recovered=rn*n+t*min(1.,data[i,12]*rn/max(np.linalg.norm(t),1e-30))
        np.testing.assert_allclose(actual[i,5:8],recovered,atol=3e-6,rtol=3e-6)
    np.testing.assert_allclose(actual[3,[3,4,10]],[175,525,250],atol=1e-5)
    check_planes(state)
    print('PASS 128 native rows: unchanged projected force/normal stiffness; saturated tangent, zero/frictionless, PSD, matching projected linear recovery')

if __name__=='__main__': main()
