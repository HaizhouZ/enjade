"""Complete captured frame, independent worlds, native nonlocal stages retained."""
from torch.utils._pytree import tree_map

def remap(w,x):return tree_map(lambda t:w.tensor(t) if isinstance(t,torch.Tensor) else t,x)
query_ab=os.environ.get('BURST_QUERY_AB')=='1'
manifest_entries=runtime_library().manifest['kernels']
operation_names={e['input_sha256']:e.get('operation',name) for name,e in manifest_entries.items()}
def operation(kernel):return operation_names.get(kernel.source_hash,kernel.source_hash)
skip_query_operations={
 'retained_dat.tile_search_cache.'+name for name in (
  'group_query_program','group_pair_filter_program','query_grow_program',
  'query_grow_warp_program','query_grow_small_program','query_refit_program')
}|{'retained_dat.tile_spatial.refit_program'}|{
 'retained_dat.tile_grouped_cache.'+name for name in (
  'group_commit_program','group_prefix_program','group_prefix_tiles_program',
  'group_prefix_offsets_program','group_scatter_program')}

for w in worlds:
 w.frame=[];w.events={};w.frame_streams={}
 for event in frame_events:
  kind=event[0]
  if kind=='kernel':w.frame.append((kind,event[1],remap(w,event[2]),event[3]))
  elif kind=='aten':w.frame.append((kind,event[1],remap(w,event[2]),remap(w,event[3]),event[4]))
  else:w.frame.append(event)
  if kind in ('event_record','event_wait'):w.events.setdefault(event[1],torch.cuda.Event())
  streams=(event[1],event[2]) if kind=='stream_wait' else (event[-1],) if kind in ('kernel','aten','event_record','event_wait') else ()
  for stream in streams:
   if stream!=frame_default_stream and stream not in w.frame_streams:w.frame_streams[stream]=torch.cuda.Stream()
 # Force all initial state and result views to exist before graph capture.
 w.frame_reset=[(w.raw(p),saved) for p,(raw,saved) in frame_snapshots.items()]
 w.final_values={k:w.tensor(native_base.values[k]) for k in frame_reference}
 w.residual_target=w.tensor(native_base.residual)
 w.soft_output=w.tensor(native_base.vector_args[1])[:, :assembly_ns['soft'], :]
 w.coverage=w.tensor(assembly_ns['validation'])[-96:].view(torch.int32)
 if 'sym_inputs' in assembly_ns:
  assert w.soft_output.is_contiguous()
  for arg,tensor in zip(w.sym_args[-5:-1],(w.native_out,w.soft_output,w.history,w.residual_target)):arg.value=tensor.data_ptr()

 if query_ab:
  w.zero_dirty={};w.cache_checks={};w.query_control=None
  for original,event in zip(frame_events,w.frame):
   if event[0]!='kernel':continue
   name=operation(event[1])
   if name=='tile_search_guard.coverage_publish_program':
    part=event[2][3];key=(tuple(part.shape),part.dtype)
    if key not in w.zero_dirty:w.zero_dirty[key]=torch.zeros_like(part)
    w.query_control=(event[2][2],original[2][2])
   if name=='retained_dat.tile_grouped_cache.group_filter_program':
    for at in (4,5,6):
     source=original[2][at];ptr=source.untyped_storage().data_ptr()
     w.cache_checks[ptr]=(w.raw(ptr),frame_snapshots[ptr][1])
  assert w.query_control is not None and len(w.cache_checks)==3


if os.environ.get('BURST_STATE_FUSION')=='1':
 exec(compile((assembly_ns['sym_root']/'fuse_body_frames.py').read_text(),str(assembly_ns['sym_root']/'fuse_body_frames.py'),'exec'))

def restore_frame(count):
 for w in worlds[:count]:
  for raw,saved in w.frame_reset:raw.copy_(saved)
  w.coverage.zero_()
 torch.cuda.synchronize()

def call_frame(w,mode):
 local=False
 query_off=mode.endswith('_noquery')
 base_mode=mode.removesuffix('_noquery')
 main=torch.cuda.current_stream()
 def stream(i):return main if i==frame_default_stream else w.frame_streams[i]
 for e in (w.frame_fused if base_mode=='burst_sym_fused' else w.frame):
  if e[0]=='local_begin':
   local=True
   if base_mode.startswith('burst'):
    if os.environ.get('BURST_COMPARE_OUTER')=='1':old_history=w.history.clone()
    w.call('burst_sym' if base_mode=='burst_sym_fused' else base_mode)
    if os.environ.get('BURST_COMPARE_OUTER')=='1':
     bx=w.burst_out.clone();bh=w.burst_history.clone();br=w.tensor(outputs[5]).clone();rr=w.tensor(assembly_ns['inputs'][7]).clone()
     w.history.copy_(old_history);w.call('native');torch.cuda.synchronize()
     err=(bx-w.native_out.flatten());print('outer comparison',len(outer_comparisons),float(err.norm()/w.native_out.norm()),float(err.abs().max()),int(err.abs().argmax()),flush=True);outer_comparisons.append(float(err.abs().max()))
     if os.environ.get('BURST_USE_NATIVE_REFERENCE')=='1':bx=w.native_out.flatten().clone();bh=w.history.flatten().clone();br=w.residual_target.flatten().clone()
     w.burst_out.copy_(bx);w.burst_history.copy_(bh);w.tensor(outputs[5]).copy_(br)
    if not base_mode.startswith('burst_sym'):
     w.native_out.copy_(w.burst_out.view_as(w.native_out))
     w.soft_output.copy_(w.burst_out[:assembly_ns['soft']*3].view_as(w.soft_output))
     w.history.copy_(w.burst_history.view_as(w.history))
     w.residual_target.copy_(w.tensor(outputs[5]).view_as(w.residual_target))
  elif e[0]=='local_end':local=False
  elif e[0]=='local_initialized':pass
  elif base_mode=='native' or not local:
   if e[0]=='kernel':
    name=operation(e[1]);args=e[2]
    if query_off and name in skip_query_operations:continue
    if query_off and name=='tile_search_guard.coverage_publish_program':
     args=list(args);part=args[3];args[3]=w.zero_dirty[(tuple(part.shape),part.dtype)]
    with torch.cuda.stream(stream(e[3])):e[1](*args)
   elif e[0]=='aten':
    with torch.cuda.stream(stream(e[4])):e[1](*e[2],**e[3])
   elif e[0]=='event_record':w.events[e[1]].record(stream(e[2]))
   elif e[0]=='event_wait':stream(e[2]).wait_event(w.events[e[1]])
   elif e[0]=='stream_wait':stream(e[1]).wait_stream(stream(e[2]))

# Recovery acceptance: use the selected indexed128 owner, not rejected variants.
from types import SimpleNamespace
from vertex_lab.burst.plan_neighborhood import plan_neighborhood
from vertex_lab.burst.plan_pairs import plan_pairs
from vertex_lab.burst.index_plan import expand_indices
from vertex_lab.burst import artifact_directory
no=assembly_ns['direct_offsets'].cpu().numpy()
ns=assembly_ns['direct_sources'].cpu().numpy()
dst=assembly_ns['sym_dst'].cpu().numpy()
nmem=worlds[0].sym_spec.membrane_elements
patches=plan_neighborhood(no,ns,128,128,nmem)
order=[]
for tasks,_ in patches:
 order.extend(sorted(tasks,key=lambda t:(dst[t,0]>=0,-int(no[t+1]-no[t]),t)))
plan=plan_pairs(no,ns,dst,assembly_ns['elems'],nmem,order)
expanded=expand_indices(plan,[r.cpu().numpy() for r in assembly_ns['recs'][:2]],nmem)
owner_lib=ctypes.CDLL(str(artifact_directory()/'indexed.so'))
owner_lib.direct_owner.argtypes=assembly_ns['sym_pub'].direct.argtypes+[ctypes.c_int]+[ctypes.c_void_p]*5
owner_arrays={ctypes.addressof(w.sym_spec):[torch.tensor(x,dtype=torch.int32,device='cuda') for x in expanded] for w in worlds}
owner_args={key:[len(expanded[1])]+[x.data_ptr() for x in vals] for key,vals in owner_arrays.items()}
def owner_call(*args):return owner_lib.direct_owner(*args,*owner_args[args[0]])
control_pub=assembly_ns['sym_pub']
indexed_pub=SimpleNamespace(direct=owner_call)
restore_frame(1);call_frame(worlds[0],'native');torch.cuda.synchronize()
tape_errors={k:float((worlds[0].final_values[k]-x).abs().max()) for k,x in frame_reference.items()}
assert max(tape_errors.values())<2e-4,tape_errors
print('Native full frame tape verified',tape_errors,flush=True)
counts=[int(v) for v in os.environ.get('BURST_RECOVERY_COUNTS','1').split(',')]
graphs={};checks={};frame_ms={}
for count in counts:
 assert 0<count<=len(worlds)
 for mode in ('native','bsr','indexed'):
  assembly_ns['sym_pub']=indexed_pub if mode=='indexed' else control_pub
  actual='native' if mode=='native' else 'burst_sym_fused'
  restore_frame(count)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):
   main=torch.cuda.current_stream()
   for w in worlds[:count]:
    w.stream.wait_stream(main)
    with torch.cuda.stream(w.stream):call_frame(w,actual)
   for w in worlds[:count]:main.wait_stream(w.stream)
  graphs[count,mode]=graph
  restore_frame(count);graph.replay();torch.cuda.synchronize()
  result=[{k:x.clone() for k,x in w.final_values.items()} for w in worlds[:count]]
  assert all(bool(torch.isfinite(x).all()) for d in result for x in d.values())
  coverage=[int(w.coverage[0]) for w in worlds[:count]]
  assert not any(coverage),coverage
  if mode=='bsr':bsr_reference=result
  if mode=='indexed':
   # The selected direct assembly must retain the BSR path accepted by the user.
   assert all(torch.equal(x,ref[k]) for cur,ref in zip(result,bsr_reference) for k,x in cur.items())
  restore_frame(count);graph.replay();torch.cuda.synchronize()
  assert all(torch.equal(w.final_values[k],v) for w,d in zip(worlds,result) for k,v in d.items())
  errors={k:max(float((d[k]-ref).abs().max()) for d in result) for k,ref in frame_reference.items()}
  checks[f'{count}/{mode}']={'native_max_absolute':errors,'uncovered_pairs':coverage,'repeatable':True}
  samples=[]
  for rep in range(5):
   restore_frame(count)
   start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
   torch.cuda.cudart().cudaProfilerStart()
   with torch.cuda.nvtx.range(f'recovery/{count}/{mode}/{rep}'):
    start.record();graph.replay();end.record();end.synchronize()
   torch.cuda.cudart().cudaProfilerStop()
   samples.append(start.elapsed_time(end))
  frame_ms[f'{count}/{mode}']=samples
  print('RECOVERED',count,mode,'ms',samples,'checks',checks[f'{count}/{mode}'],flush=True)
report={'scope':'complete frame144 replay, Franka45x45, dt1/120,20x5,RF, native search/DAT/AL',
        'numerical_acceptance':'BSR+burst accepted explicitly by user 2026-10-11; native differences reported, not used to reject BSR',
        'native_tape':tape_errors,'checks':checks,'cuda_event_ms':frame_ms}
(root.parent/'recovery.json').write_text(json.dumps(report,indent=2)+'\n')
print('PASS: indexed128 retains BSR results; all complete frame replays repeatable',flush=True)
