"""Live numerical CSR: static support for this checkpoint, no oracle values."""
import os
live_root=root.parent/'csr-live'
a=assembly_ns
publication_lib=ctypes.CDLL(str(live_root/'publish.so'))
publication_lib.publish.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
publication_lib.prepare_body.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
publication_lib.pack.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]+[ctypes.c_void_p]*2+[ctypes.c_int]*3+[ctypes.c_void_p]
a['publish_lib']=publication_lib
a['validation'][-96:].zero_()
a['arrays'].extend(a['inputs']+a['outputs'])
a['publish_inputs']=a['inputs'][:]
a['publish_args']=a['args'][:]
a['publish_args'][-1]=ctypes.c_int(2)
a['publish_shared']=a['shared']
n=a['n'];soft=a['soft'];full_rp=a['rp'];full_cols=a['columns']
keep=np.ones(len(full_cols),bool);diag_indices=np.empty((soft*3,3),np.int32)
for row in range(soft*3):
 ids=np.arange(full_rp[row],full_rp[row+1]);ss=ids[(full_cols[ids]//3)==row//3]
 assert len(ss)==3
 diag_indices[row]=ss;keep[ss]=False
rp=np.r_[0,np.cumsum([keep[full_rp[r]:full_rp[r+1]].sum() for r in range(n)])].astype(np.int32)
columns=full_cols[keep];mi=np.zeros((n,6),np.float32)
cuda=lambda x:torch.from_numpy(np.ascontiguousarray(x)).cuda()
a['pack_map']=cuda(np.nonzero(keep)[0].astype(np.int32));a['diag_map']=cuda(diag_indices)
a['inputs']=[cuda(rp),cuda(columns),torch.empty(len(columns),device='cuda'),None,cuda(mi),a['inputs'][5],a['inputs'][6],a['validation'][len(full_cols):len(full_cols)+n],native_rf.history]
threads=288;blocks=24;a['launch_blocks']=blocks
units=np.r_[np.arange(0,soft*3+1,3),np.arange(soft*3+6,n+1,6)]
def cost(lo,hi):return ((6*int(rp[hi]-rp[lo])+3)&~3)+4*(hi-lo)+4*(5*(threads//32)+5)
def partition(limit):
 out=[0];ix=0
 while ix<len(units)-1:
  end=ix
  while end+1<len(units) and units[end+1]-units[ix]<=threads and cost(int(units[ix]),int(units[end+1]))<=limit:end+=1
  if end==ix:return None
  out.append(int(units[end]));ix=end
 return out
low,high=1,100000
while low<high:
 mid=(low+high)//2;b=partition(mid)
 if b is not None and len(b)<=blocks+1:high=mid
 else:low=mid+1
bounds=np.array(partition(low),np.int32);assert len(bounds)==blocks+1
assert low+1024<=102400
inputs=a['inputs'];inputs[3]=cuda(bounds)
a['shared']=max(cost(int(lo),int(hi)) for lo,hi in zip(bounds[:-1],bounds[1:]))
a['lib']=ctypes.CDLL(str(live_root/'burst_difference.so') if os.environ.get('BURST_DIFFERENCE')=='1' else str(root.parent/'csr-native/burst.so'));a['lib'].launch.argtypes=publication_lib.publish.argtypes
a['outputs'][1]=torch.zeros(blocks*5*2,device='cuda')
a['args']=[ctypes.c_void_p(x.data_ptr()) for x in a['inputs']+a['outputs']]+[ctypes.c_int(n),ctypes.c_int(4)]
a['arrays'].extend(a['inputs']+a['outputs']+[a['pack_map'],a['diag_map']])
if os.environ.get('BURST_DIRECT')=='1':
 exec(compile((live_root/'direct_setup.py').read_text(),str(live_root/'direct_setup.py'),'exec'))
outputs=a['outputs'];root=live_root
print('LIVE CSR',len(full_cols),'packed',len(columns),'shared',a['shared'],'CSR publication INCLUDED',flush=True)

if os.environ.get('BURST_SYM')=='1':
 exec(compile((live_root.parent/'bsr-live/setup.py').read_text(),str(live_root.parent/'bsr-live/setup.py'),'exec'))
