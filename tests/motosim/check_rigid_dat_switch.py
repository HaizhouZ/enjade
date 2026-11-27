"""The rigid DAT switch releases mixed pairs, never only one endpoint."""

import numpy as np
from cutlass import cute
from cuda.bindings import driver as cuda
from vertex_lab.common import runtime as gpu
from vertex_lab.common.fields import Field
from vertex_lab.aot.dispatch import programs
q=np.array([[.2,.2,.2],[0,0,0],[1,0,0],[0,1,0]],np.float32)
d=np.array([[0,0,-1],[0,0,1],[0,0,1],[0,0,1]],np.float32)
for disabled in (0,1):
 for rigid in (False,True):
  I=np.zeros((1,512),np.int32);I[0,Field.reference]=0;I[0,Field.dat_gamma]=12;I[0,Field.length_scale]=13;I[0,Field.collision_thickness]=14;I[0,Field.vertex_count]=4;I[0,Field.soft_vertex_count]=3 if rigid else 4;I[0,Field.body_count]=int(rigid);I[0,Field.vertex_body]=128;I[0,128:132]=[-1,-1,-1,0 if rigid else -1];I[0,Field.surface_tri_indices]=160;I[0,160:163]=[1,2,3];I[0,Field.dat_candidates]=256;I[0,Field.rigid_dat_disabled]=disabled;I[0,Field.dat_eps]=18
  F=np.zeros((1,19),np.float32);F[0,:12]=q.reshape(-1);F[0,12:14]=1;F[0,18]=1e-6
  integers=gpu.tensor(I);scalars=gpu.tensor(F);positions=gpu.tensor(q[None]);displacement=gpu.tensor(d[None]);curve=gpu.zeros((1,4,5));curve[0,:,:3]=d;anchor=gpu.zeros((1,1,12));motion=gpu.zeros((1,1,12));active=gpu.zeros((1,4),dtype=gpu.int32);count=gpu.zeros(1,dtype=gpu.int32);coeff=gpu.zeros((1,4,8));geometry=gpu.zeros((1,4,10));factors=gpu.ones((1,4));keys=gpu.zeros((1,4,2),dtype=gpu.int32);settings=gpu.tensor([[0.,1000.]],dtype=gpu.float32);status=gpu.zeros((1,3),dtype=gpu.int32);next_=gpu.ones((1,5));previous=gpu.zeros((1,5));queue=gpu.tensor([[[0,0]]],dtype=gpu.int32);sizes=gpu.tensor([[1,0]],dtype=gpu.int32);search_motion=gpu.zeros((1,4))
  args=(anchor,curve,motion,active,count,coeff,geometry,integers,displacement,factors,keys,positions,scalars,settings,status,next_,previous,queue,sizes,search_motion)
  programs().contact.dat_refine.scan_geometry(0,False)(*(cute.runtime.from_dlpack(x).mark_layout_dynamic(leading_dim=x.ndim-1) for x in args),0,cuda.CUstream(gpu.current_stream().cuda_stream))
  actual = next_.numpy()[0]
  selected = [0, 1, 2, 4 if rigid else 3]
  if disabled and rigid:
   np.testing.assert_array_equal(actual, 1)
   assert count.item() == 0
  else:
   # The exact collision bound is .2 / (1 + 1) = .1. Directed
   # float32 geometry may only round the published bound downward.
   assert np.all(actual[selected] <= .1)
   assert np.all(actual[selected] >= .1 - 6e-7)
   assert count.item() == 1
  assert status.numpy()[0, 2] == 0
print("Mixed-pair and soft-only DAT switch oracles passed")
