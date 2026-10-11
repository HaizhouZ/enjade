"""Independent-storage multiworld replay of the complete frozen assembly/solve."""
import os
from scipy.sparse import csr_matrix
from vertex_lab.aot.library import NativeKernel
old_lib=ctypes.CDLL(str(root.parent/'csr-native/burst.so'))
old_lib.launch.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
warp_lib=ctypes.CDLL(str(root.parent/'csr-native'/os.environ.get('BURST_COMPARE_LIB','burst.so')))
warp_lib.launch.argtypes=old_lib.launch.argtypes
original_call=NativeKernel.__call__
def record(fn):
 calls=[]
 def intercepted(kernel,*args):
  begin=len(calls);result=original_call(kernel,*args)
  if begin==len(calls):calls.append((kernel,args))
  return result
 reset_all();NativeKernel.__call__=intercepted
 try:fn()
 finally:NativeKernel.__call__=original_call
 torch.cuda.synchronize()
 return calls
native_calls=record(native_complete)
contact_prepare_calls=record(contact_prepare)
body_prepare_calls=record(lambda:native_base.body_owner.local('init',rf=True))
prepare_calls=contact_prepare_calls+body_prepare_calls
solve_calls=record(native_rf.solve)
reset_all()
# Raw-storage cloning preserves aliasing of every view and pointer in an instance.
all_tensors=[]
for kernel,args in native_calls+prepare_calls:
 all_tensors.extend(x for x in args if isinstance(x,torch.Tensor))
all_tensors+=list(native_base.values.values())+assembly_ns['arrays']+assembly_ns['inputs']+assembly_ns['outputs']+assembly_ns['recs']+list(assembly_ns['prod_values'].values())
all_tensors += [assembly_ns['validation'],native_rf.history,native_base.residual,native_base.displacement,native_base.diagnostic]
all_tensors+=globals().get("frame_tensors",[])
sources={}
for t in all_tensors:
 if isinstance(t,torch.Tensor) and t.is_cuda:
  st=t.untyped_storage()
  if st.nbytes():sources[st.data_ptr()]=st
class World:
 def __init__(self):
  self.raws={};self.views={}
  self.native=[(k,tuple(self.tensor(v) if isinstance(v,torch.Tensor) else v for v in a)) for k,a in native_calls]
  self.prepare=[(k,tuple(self.tensor(v) if isinstance(v,torch.Tensor) else v for v in a)) for k,a in prepare_calls]
  self.solve=[(k,tuple(self.tensor(v) if isinstance(v,torch.Tensor) else v for v in a)) for k,a in solve_calls]
  self.spec=assembly_ns['Assembly'].from_buffer_copy(bytes(spec))
  for key in assembly_ns['ptrs']:setattr(self.spec,key,self.pointer(getattr(spec,key)))
  # Device pointer table is data too: rewrite every address to this instance.
  self.tensor(assembly_ns['native_args']).copy_(torch.tensor([self.pointer(p) for p in pointers],dtype=torch.uint64,device='cuda'))
  self.args=[]
  for a in assembly_ns['args']:
   if isinstance(a,assembly_ns['Assembly']):self.args.append(self.spec)
   elif isinstance(a,ctypes.c_void_p):self.args.append(ctypes.c_void_p(self.pointer(a.value)))
   else:self.args.append(type(a)(a.value))
  self.publish_args=[]
  for a in assembly_ns['publish_args']:
   if isinstance(a,assembly_ns['Assembly']):self.publish_args.append(self.spec)
   elif isinstance(a,ctypes.c_void_p):self.publish_args.append(ctypes.c_void_p(self.pointer(a.value)))
   else:self.publish_args.append(type(a)(a.value))
  self.publish_argv=(ctypes.c_void_p*len(self.publish_args))(*[ctypes.addressof(a) for a in self.publish_args])
  self.argv=(ctypes.c_void_p*len(self.args))(*[ctypes.addressof(a) for a in self.args])
  self.history=self.tensor(native_rf.history);self.response=self.tensor(native_base.values['ContactResponse']);self.rhs=self.tensor(native_base.residual)
  self.native_out=self.tensor(native_base.displacement);self.burst_out=self.tensor(outputs[3]);self.burst_history=self.tensor(outputs[4]);self.diag=self.tensor(native_base.diagnostic)
  self.tensor(assembly_ns['pack_map']);self.tensor(assembly_ns['diag_map'])
  if os.environ.get('BURST_DIRECT')=='1':
   self.direct_spec=assembly_ns['Assembly'].from_buffer_copy(bytes(self.spec))
   self.direct_spec.element_block_count=int(np.diff(assembly_ns['inputs'][0].cpu().numpy())[:assembly_ns['soft']*3].max())+1
   for field,name in (('resident_elements','factors'),('resident_inc','forces')):setattr(self.direct_spec,field,self.tensor(assembly_ns['direct_'+name]).data_ptr())
   for name in ('dst','offsets','sources','rows'):self.tensor(assembly_ns['direct_'+name])
   self.direct_spec.resident_offsets=self.tensor(assembly_ns["direct_active"]).data_ptr()
   if "direct_blocks" in assembly_ns:self.direct_spec.element_blocks=self.tensor(assembly_ns["direct_blocks"]).data_ptr()
  if 'sym_inputs' in assembly_ns:
   self.sym_spec=assembly_ns['Assembly'].from_buffer_copy(bytes(self.direct_spec))
   self.sym_spec.block_targets=self.tensor(assembly_ns['sym_inputs'][0]).data_ptr()
   self.sym_spec.block_sources=self.tensor(assembly_ns['sym_inputs'][4]).data_ptr()
   self.sym_args=[]
   for arg in assembly_ns['sym_args']:
    if isinstance(arg,ctypes.c_void_p):self.sym_args.append(ctypes.c_void_p(self.pointer(arg.value) if arg.value else 0))
    else:self.sym_args.append(type(arg)(arg.value))
   self.sym_argv=(ctypes.c_void_p*len(self.sym_args))(*[ctypes.addressof(arg) for arg in self.sym_args])
  self.stream=torch.cuda.Stream()
  self.body_stream=torch.cuda.Stream()
 def raw(self,ptr):
  if ptr not in self.raws:
   st=sources[ptr];free,_=torch.cuda.mem_get_info()
   if free<st.nbytes()+768*1024**2:raise RuntimeError('multiworld allocation stopped below 768 MiB GPU free')
   self.raws[ptr]=torch.empty(0,dtype=torch.uint8,device='cuda').set_(st,0,(st.nbytes(),),(1,)).clone()
  return self.raws[ptr]
 def tensor(self,t):
  if not t.is_cuda:return t
  key=(t.data_ptr(),t.dtype,tuple(t.shape),tuple(t.stride()))
  if key not in self.views:
   if t.untyped_storage().nbytes()==0:return t.clone()
   raw=self.raw(t.untyped_storage().data_ptr())
   self.views[key]=torch.empty(0,dtype=t.dtype,device=t.device).set_(raw.untyped_storage(),t.storage_offset(),t.size(),t.stride())
  return self.views[key]
 def pointer(self,p):
  if not p:return 0
  for start,st in sources.items():
   if start<=p<start+st.nbytes():return self.raw(start).data_ptr()+p-start
  raise RuntimeError(f'unregistered device pointer {p}')
 def reset(self):
  self.history.copy_(nhistory);self.response.copy_(native_response);self.rhs.copy_(prepared_rhs)
 def call(self,mode):
  if mode=='native':
   self.diag.zero_()
   for k,a in self.native:k(*a)
  else:
   self.diag.zero_()
   overlap=os.environ.get('BURST_OVERLAP')=='1' and mode!='burst_before'
   if overlap:
    for k,a in self.prepare[:len(contact_prepare_calls)]:k(*a)
    main=torch.cuda.current_stream();self.body_stream.wait_stream(main)
    with torch.cuda.stream(self.body_stream):
     for k,a in self.prepare[len(contact_prepare_calls):]:k(*a)
   else:
    for k,a in self.prepare:k(*a)
   if mode=='burst_sym':
    arr=assembly_ns;inp=arr['inputs'];si=arr['sym_inputs'];ptr=lambda t:self.pointer(t.data_ptr())
    assert arr['sym_pub'].direct(ctypes.addressof(self.sym_spec),arr['direct_nt'],arr['direct_tasks'],ptr(arr['sym_dst']),ptr(arr['direct_offsets']),ptr(arr['direct_sources']),ptr(inp[0]),ptr(inp[1]),ptr(si[2]),ptr(inp[4]),ptr(inp[7]),arr['n'],ptr(arr['direct_rows']),self.rhs.data_ptr(),ptr(arr['validation'])+(len(arr['columns'])+arr['n']*7)*4,torch.cuda.current_stream().cuda_stream)==0
    assert arr['sym_lib'].launch(self.sym_argv,arr.get('launch_blocks',24),arr['sym_shared'],torch.cuda.current_stream().cuda_stream)==0
    return
   lib=old_lib if mode=='burst_old' else warp_lib if mode=='burst_warp' else assembly_ns['lib'];inp=assembly_ns['inputs']

   pub=assembly_ns['publish_lib'];pin=assembly_ns['publish_inputs'];stream=torch.cuda.current_stream().cuda_stream
   if os.environ.get('BURST_DIRECT')=='1':
    arr=assembly_ns;ptr=lambda name:self.pointer(arr['direct_'+name].data_ptr())
    direct_lib=arr['direct_before_lib'] if mode=='burst_before' else arr['direct_lib']
    assert direct_lib.direct(ctypes.addressof(self.direct_spec),arr['direct_nt'],arr['direct_tasks'],ptr('dst'),ptr('offsets'),ptr('sources'),*[self.pointer(t.data_ptr()) for t in inp[:3]],self.pointer(inp[4].data_ptr()),self.pointer(inp[7].data_ptr()),arr['n'],ptr('rows'),self.rhs.data_ptr(),self.pointer(arr['validation'].data_ptr())+(len(arr['columns'])+arr['n']*7)*4,stream)==0
    if overlap:
     main.wait_stream(self.body_stream)
     assert arr['direct_lib'].direct_body(ctypes.addressof(self.direct_spec),*[self.pointer(t.data_ptr()) for t in inp[:3]],self.pointer(inp[4].data_ptr()),self.pointer(inp[7].data_ptr()),arr['n'],ptr('rows'),self.rhs.data_ptr(),stream)==0
   else:
    assert pub.prepare_body(*[self.pointer(t.data_ptr()) for t in pin[:3]],ctypes.addressof(self.spec),assembly_ns['n'],(assembly_ns['n']-assembly_ns['soft']*3)//6,stream)==0
    assert pub.publish(self.publish_argv,24,assembly_ns['publish_shared'],stream)==0
    assert pub.pack(self.pointer(assembly_ns['validation'].data_ptr()),self.pointer(assembly_ns['pack_map'].data_ptr()),self.pointer(inp[2].data_ptr()),inp[2].numel(),self.pointer(assembly_ns['diag_map'].data_ptr()),self.pointer(inp[4].data_ptr()),assembly_ns['n'],assembly_ns['soft'],len(assembly_ns['columns']),stream)==0
   assert lib.launch(self.argv,assembly_ns.get('launch_blocks',24),assembly_ns['shared'],torch.cuda.current_stream().cuda_stream)==0
worlds=[]
for i in range(int(os.environ.get("BURST_RECOVERY_WORLDS","16"))):
 worlds.append(World())
print('multiworld storage MiB/world',sum(t.numel() for t in worlds[0].raws.values())/2**20,'GPU MiB',torch.cuda.memory_allocated()/2**20,flush=True)
# A world must never share a writable/read-only data allocation with another world.
sets=[{t.data_ptr() for t in w.raws.values()} for w in worlds]
assert sum(map(len,sets))==len(set.union(*sets))
def restore(count):
 for w in worlds[:count]:w.reset()
 torch.cuda.synchronize()
exec(compile((assembly_ns['sym_root']/'checkpoint.py').read_text(),str(assembly_ns['sym_root']/'checkpoint.py'),'exec'))
exec(compile((root/'frame_multi.py').read_text(),str(root/'frame_multi.py'),'exec'))
