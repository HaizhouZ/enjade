import sys, ctypes, json
from pathlib import Path
sys.path[:0]=['src','examples','tests/grasp','tests/performance']
import torch
import numpy as np
from franka_cloth import build, targets, gravity_efforts
from vertex_lab.runtime import Simulation
from vertex_lab.dual_state_local_pcg import install_dual_state_local_pcg
from vertex_lab.aot.library import NativeKernel
from vertex_lab.aot.dispatch import runtime_library
root=Path(__file__).resolve().parent
model,_=build(45)
sim=Simulation([model],dt=1/120,sweeps=20,gravity=(0,0,-9.81*model.units_per_meter),cache_capacity=262144)
install_dual_state_local_pcg(sim,5,residual_forwarding=True)
rf=sim.runtime_batches[0].compact_local.pcg;base=rf.base
sim.enable_graph()
for frame in range(1,145):
 now,prev=targets(frame/120),targets((frame-1)/120)
 for w in sim.worlds:
  efforts=gravity_efforts(model,w.body_pose.cpu().numpy())
  for j in range(len(model.joints)):w.set_joint_control(j,target=now[j],velocity=(now[j]-prev[j])*120,effort=float(efforts[j]))
 if frame<144:sim.step()
print('frame ready',flush=True)
meta={e['input_sha256']:(name,e) for name,e in runtime_library().manifest['kernels'].items() if 'operation' in e}
original=NativeKernel.__call__;queries={}
def record(k,*args):
 name,m=meta[k.source_hash]
 if m['operation']=='retained_dat.tile_search_cache.group_query_program':
  queries[m['choices'][0]]=(name,k.argument_names,[x.clone() if isinstance(x,torch.Tensor) else x for x in args])
 return original(k,*args)
class Ready(Exception):pass
initialize=rf.initialize;calls=0
args_saved=None
def stop(*args):
 global calls,args_saved
 calls+=1
 if calls==5:args_saved=args;raise Ready()
 initialize(*args)
rf.initialize=stop;NativeKernel.__call__=record;sim.graph=None
try:sim.step()
except Ready:pass
finally:rf.initialize=initialize;NativeKernel.__call__=original
assert calls==5
initialize(*args_saved);torch.cuda.synchronize()
n=base.direction.numel()
rhs=base.residual.clone();hist=rf.history.clone();inv=base.inverse.clone();binv=base.body_inverse.clone()
rf.solve();torch.cuda.synchronize();expected=base.displacement.clone();expected_history=rf.history.clone()
# Re-initialize before all probes; the frozen operator is unchanged by solve.
rf.history.copy_(hist);initialize(*args_saved)
lib=ctypes.CDLL(str(root/'probe.so'))
for name,types in [('probe_begin',[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]),('probe_end',[ctypes.c_void_p]*4+[ctypes.c_void_p])]:pass
lib.probe_begin.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
lib.probe_end.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]
h=torch.empty((n,n),device='cuda');it=torch.zeros(1,dtype=torch.int32,device='cuda')
s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
g=torch.cuda.CUDAGraph()
with torch.cuda.graph(g,stream=s):
 assert lib.probe_begin(base.direction.data_ptr(),it.data_ptr(),n,s.cuda_stream)==0
 base.matrix_action(reduce=False)
 assert lib.probe_end(base.action.data_ptr(),h.data_ptr(),it.data_ptr(),n,s.cuda_stream)==0
for _ in range(n):g.replay()
torch.cuda.synchronize();assert it.item()==n
H=h.cpu().numpy().T.copy()
print('operator extracted',n,'nnz',np.count_nonzero(H),flush=True)
gen=torch.Generator(device='cuda');gen.manual_seed(37)
p=torch.randn(base.direction.shape,device='cuda',generator=gen);base.direction.copy_(p);base.matrix_action(reduce=False);torch.cuda.synchronize()
ref=base.action.flatten().cpu().numpy();pred=H@p.flatten().cpu().numpy()
err=np.linalg.norm(pred-ref)/np.linalg.norm(ref)
assert err<2e-5,err
# Exact-zero compression; no coefficient pruning.
r,c=np.nonzero(H);vals=H[r,c];rp=np.r_[0,np.cumsum(np.bincount(r,minlength=n))].astype(np.int32)
np.savez(root/'frozen.npz',rowptr=rp,col=c.astype(np.uint16),val=vals,rhs=rhs.cpu().numpy().ravel(),history=hist.cpu().numpy().ravel(),inverse=inv.cpu().numpy()[...,0],body_inverse=binv.cpu().numpy()[...,0],expected=expected.cpu().numpy().ravel(),expected_history=expected_history.cpu().numpy().ravel(),soft_n=model.soft_vertex_count)
torch.save(queries,root/'queries.pt')

import pickle
selected={k:v.cpu() for k,v in base.values.items() if isinstance(v,torch.Tensor)}
torch.save(selected,root/'extension/state.pt')
with (root/'extension/plan.pkl').open('wb') as f:pickle.dump(base.local.plan,f)
print('RECOVERY SNAPSHOT SAVED',flush=True)
