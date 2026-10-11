"""Record one complete native frame, including tensor mutations, before checkpoint capture."""
from contextlib import nullcontext
_disable_current_modes=nullcontext
from torch.utils._pytree import tree_flatten
frame_default_stream=torch.cuda.current_stream().cuda_stream
frame_events=[];frame_snapshots={};frame_tensors=[];symbolic_neighbors={};inside_kernel=False

def remember(values):
 with _disable_current_modes():
  for t in tree_flatten(values)[0]:
   if not isinstance(t,torch.Tensor) or not t.is_cuda:continue
   frame_tensors.append(t);st=t.untyped_storage();p=st.data_ptr()
   if p and p not in frame_snapshots:
    raw=torch.empty(0,dtype=torch.uint8,device=t.device).set_(st,0,(st.nbytes(),),(1,))
    frame_snapshots[p]=(raw,raw.clone())

class FrameRecorder:
 def __enter__(self):
  self.saved={name:getattr(torch.Tensor,name) for name in ('zero_','copy_','fill_','add_','mul_')}
  for name,method in self.saved.items():
   def record_op(*args,_method=method,**kwargs):
    if not inside_kernel:
     remember((args,kwargs));frame_events.append(('aten',_method,args,kwargs,torch.cuda.current_stream().cuda_stream))
    return _method(*args,**kwargs)
   setattr(torch.Tensor,name,record_op)
  self.event_record=torch.cuda.Event.record;self.stream_wait=torch.cuda.Stream.wait_event;self.stream_wait_stream=torch.cuda.Stream.wait_stream
  def record_event(event,stream=None):
   stream=stream or torch.cuda.current_stream();frame_events.append(('event_record',event,stream.cuda_stream))
   return self.event_record(event,stream)
  def wait_event(stream,event):
   frame_events.append(('event_wait',event,stream.cuda_stream));return self.stream_wait(stream,event)
  def wait_stream(stream,other):
   frame_events.append(('stream_wait',stream.cuda_stream,other.cuda_stream));return self.stream_wait_stream(stream,other)
  torch.cuda.Event.record=record_event;torch.cuda.Stream.wait_event=wait_event;torch.cuda.Stream.wait_stream=wait_stream
  return self
 def __exit__(self,*exc):
  for name,method in self.saved.items():setattr(torch.Tensor,name,method)
  torch.cuda.Event.record=self.event_record;torch.cuda.Stream.wait_event=self.stream_wait;torch.cuda.Stream.wait_stream=self.stream_wait_stream

original_frame_call=NativeKernel.__call__
def frame_kernel(kernel,*args):
 global inside_kernel
 if inside_kernel:return original_frame_call(kernel,*args)
 remember(args);frame_events.append(('kernel',kernel,args,torch.cuda.current_stream().cuda_stream))
 inside_kernel=True
 try:return original_frame_call(kernel,*args)
 finally:inside_kernel=False
original_frame_init=rf.initialize;original_frame_solve=rf.solve

def frame_initialize(*args):
 frame_events.append(('local_begin',))
 original_frame_init(*args)
 with _disable_current_modes():
  from vertex_lab.fields import Field
  ii=base.values['AllI'].flatten().cpu().numpy();owners=ii[ii[Field.vertex_body]:ii[Field.vertex_body]+base.geometry_n]
  ids=base.values['SlotIds'][0].cpu().numpy()
  offs=ii[ii[Field.contact_offsets]:ii[Field.contact_offsets]+base.geometry_n+1]
  inc=ii[ii[Field.contact_inc]:ii[Field.contact_inc]+int(offs[-1])]
  soft=sum(owners<0)
  for v in range(soft):
   ns=symbolic_neighbors.setdefault(v,set())
   for code in inc[offs[v]:offs[v+1]]:
    for u in ids[:,int(code)//4]:
     if u>=0:
      body=owners[u]
      ns.update(range(int(u)*3,int(u)*3+3) if body<0 else range(soft*3+int(body)*6,soft*3+int(body)*6+6))
 frame_events.append(('local_initialized',))

def frame_solve():
 original_frame_solve();frame_events.append(('local_end',))

NativeKernel.__call__=frame_kernel;rf.initialize=frame_initialize;rf.solve=frame_solve
try:
 with FrameRecorder():sim._advance()
finally:
 NativeKernel.__call__=original_frame_call;rf.initialize=original_frame_init;rf.solve=original_frame_solve
frame_reference={k:base.values[k].clone() for k in ('AllQ','BodyPose')}
for t,saved in frame_snapshots.values():t.copy_(saved)
torch.cuda.synchronize()
print('Full frame recorded',len(frame_events),'events',sum(e[0]=='local_begin' for e in frame_events),'outers',len(frame_snapshots),'storages',flush=True)
