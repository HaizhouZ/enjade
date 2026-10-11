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
if __import__('os').environ.get('BURST_FRAME')=='1':
 exec(compile((root.parent/'csr-live/trace_frame.py').read_text(),str(root.parent/'csr-live/trace_frame.py'),'exec'))
class Ready(Exception):pass
initialize=rf.initialize;calls=0
args_saved=None
def stop(*args):
 global calls,args_saved
 calls+=1
 if calls==5:args_saved=args;raise Ready()
 initialize(*args)
rf.initialize=stop;sim.graph=None
try:sim.step()
except Ready:pass
finally:rf.initialize=initialize
assert calls==5

initialize(*args_saved);torch.cuda.synchronize()
exec(compile((root/'benchmark.py').read_text(),str(root/'benchmark.py'),'exec'))
